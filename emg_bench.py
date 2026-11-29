"""Timestamp-aware, subject-separated surface EMG benchmark."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import tempfile
from time import perf_counter_ns
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = "https://archive.ics.uci.edu/static/public/481/emg+data+for+gestures.zip"
SHA256 = "e82247b6478e5a1c5ad621c1f2cc1bb878547c51f01f4e6226abb2a4819ce4ee"
LABELS = (1, 2, 3, 4, 5, 6)
NAMES = ("rest", "fist", "wrist flexion", "wrist extension", "radial deviation", "ulnar deviation")
KNOWN_UNLABELED_MEMBER = "EMG_data_for_gestures-master/34/1_raw_data_10-51_07.04.16.txt"
ZIP_MEMBER = re.compile(r"(?:^|/)([0-9]{2})/([12])_raw_data_.*\.txt$")


@dataclass(frozen=True)
class Record:
    participant: str
    session: int
    time: np.ndarray
    samples: np.ndarray
    labels: np.ndarray
    skipped_rows: int = 0

    @property
    def key(self):
        return (self.participant, self.session)


@dataclass(frozen=True)
class Window:
    record: Record
    start: int
    stop: int
    start_ms: int
    end_ms: int
    truth: int

    @property
    def samples(self):
        return self.record.samples[self.start:self.stop]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(path: Path) -> None:
    if path.exists():
        if digest(path) != SHA256:
            raise ValueError(f"Unexpected archive checksum: {path}. Move it aside first.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
        temporary = Path(target.name)
        try:
            with urlopen(URL, timeout=45) as response:
                while block := response.read(1024 * 1024):
                    if target.tell() + len(block) > 32 * 1024 * 1024:
                        raise ValueError("Unexpected download size")
                    target.write(block)
            target.close()
            if digest(temporary) != SHA256:
                raise ValueError("Unexpected checksum; consult the official UCI source")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_records(path: Path) -> list[Record]:
    records = []
    with ZipFile(path) as source:
        # Read archive members in place; never extract untrusted member paths.
        for name in sorted(source.namelist()):
            match = ZIP_MEMBER.search(name)
            if match is None:
                continue
            with source.open(name) as raw:
                next(raw)
                excluded = 0

                def lines():
                    nonlocal excluded
                    for line in raw:
                        if name == KNOWN_UNLABELED_MEMBER and line.startswith(b"97144\t") and len(line.split()) == 9:
                            # The published archive has one timestamped, unlabeled sample.
                            # Preserve its place with label 0 so no eligible window bridges it.
                            excluded += 1
                            yield line.rstrip() + b" 0\n"
                        else:
                            yield line

                table = np.loadtxt(lines(), dtype=np.float64, ndmin=2)
            if table.shape[1] != 10 or not np.isfinite(table).all():
                raise ValueError(f"Invalid UCI recording shape or values: {name}")
            times = table[:, 0]
            if len(times) < 2 or (np.diff(times) < 0).any() or (times != np.floor(times)).any():
                raise ValueError(f"Invalid timestamp sequence: {name}")
            labels = table[:, 9]
            if not np.isin(labels, list(range(8))).all():
                raise ValueError(f"Unexpected label in {name}")
            records.append(Record(match[1], int(match[2]), times.astype(np.int64),
                                  table[:, 1:9], labels.astype(np.int8), excluded))
    keys = [r.key for r in records]
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("Archive contains no matching recordings or has duplicate recording IDs")
    return records


def folds(records):
    """Yield whole-record folds before any windows or normalization are built."""
    subjects = sorted({r.participant for r in records})
    if len(subjects) < 2:
        raise ValueError("At least two individuals are required")
    for person in subjects:
        own = [r for r in records if r.participant == person]
        others = [r for r in records if r.participant != person]
        # Same test recording in both protocols; only training cohort differs.
        for test in own:
            same_person = [r for r in own if r.key != test.key]
            if not same_person:
                raise ValueError(f"Need two distinct recordings for participant {person}")
            yield "within_person", same_person, test
            yield "unseen_person", others, test


def coverage_windows(t: np.ndarray, window_ms: int):
    """Yield index and timestamp bounds for sufficiently sampled windows, without labels."""
    if window_ms < 20:
        raise ValueError("window length must be at least 20 ms")
    if not len(t):
        return
    starts = np.arange(t[0], t[-1] - window_ms + 2, window_ms)
    ends = starts + window_ms
    left, right = np.searchsorted(t, starts), np.searchsorted(t, ends)
    for a, b, start, end in zip(left, right, starts, ends, strict=True):
        if b - a < 4 or t[a] > start + 10 or t[b - 1] < end - 11:
            continue
        if np.diff(t[a:b]).max() > 20:
            continue
        yield int(a), int(b), int(start), int(end)


def windows(record: Record, window_ms: int) -> list[Window]:
    """Nonoverlapping causal-by-construction timestamp windows, with pure labels."""
    result = []
    for a, b, start, end in coverage_windows(record.time, window_ms):
        y = record.labels[a:b]
        if int(y[0]) in LABELS and np.all(y == y[0]):
            result.append(Window(record, a, b, start, end, int(y[0])))
    return result


def features(x):
    """Eight mean absolute values + eight sample-normalized waveform lengths."""
    return np.concatenate((np.abs(x).mean(axis=0), np.abs(np.diff(x, axis=0)).mean(axis=0)))


def batch(windows_):
    if not windows_:
        raise ValueError("Recording has no eligible labeled windows")
    return np.vstack([features(w.samples) for w in windows_]), np.array([w.truth for w in windows_])


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=0))


def measure(model, samples, n=100):
    """Warm local single-window feature extraction + scaler + prediction."""
    samples = [w.samples for w in samples[:50]]
    for sample in samples[:10]:
        model.predict(features(sample).reshape(1, -1))
    times = []
    for k in range(n):
        sample = samples[k % len(samples)]
        start = perf_counter_ns()
        model.predict(features(sample).reshape(1, -1))
        times.append((perf_counter_ns() - start) / 1_000_000)
    return times


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def evaluate(path: Path, output: Path, durations: list[int], limit: int | None) -> None:
    output.mkdir(parents=True, exist_ok=True)
    records = read_records(path)
    if limit is not None:
        subjects = sorted({r.participant for r in records})[:limit]
        records = [r for r in records if r.participant in subjects]
    planned = list(folds(records))
    rows, summary, replay = [], [], None
    replay_duration = 200 if 200 in durations else durations[0]
    for duration in durations:
        cache, fitted = {}, {}
        pools = {p: {"truth": [], "pred": [], "times": [], "people": {}} for p in ("within_person", "unseen_person")}
        for protocol, train, test in planned:
            # Membership is already fixed on whole recordings; cache only within-record features.
            for r in [*train, test]:
                if r.key not in cache:
                    w = windows(r, duration)
                    cache[r.key] = (*batch(w), w)
            cohort = tuple(r.key for r in train)
            if cohort not in fitted:
                x = np.concatenate([cache[r.key][0] for r in train])
                y = np.concatenate([cache[r.key][1] for r in train])
                fitted[cohort] = make_model().fit(x, y)
            model = fitted[cohort]
            x_test, truth, w_test = cache[test.key]
            pred = model.predict(x_test)
            pool = pools[protocol]
            pool["truth"].extend(truth.tolist())
            pool["pred"].extend(pred.tolist())
            pair = pool["people"].setdefault(test.participant, ([], []))
            pair[0].extend(truth.tolist())
            pair[1].extend(pred.tolist())
            # One timed fold per protocol and window length, on identical test recording.
            times = measure(model, w_test) if not pool["times"] else []
            pool["times"].extend(times)
            rows.append({"protocol": protocol, "window_ms": duration, "participant": test.participant,
                         "test_recording": test.session, "train_recordings": len(train),
                         "train_participants": len({r.participant for r in train}),
                         "test_windows": len(truth), "accuracy": round(accuracy_score(truth, pred), 6),
                         "macro_f1": round(f1_score(truth, pred, labels=LABELS, average="macro", zero_division=0), 6)})
            if replay is None and protocol == "unseen_person" and duration == replay_duration and (truth != pred).any():
                replay = (test, w_test, pred, int(np.flatnonzero(truth != pred)[0]))
        for protocol, pool in pools.items():
            truth, pred = pool["truth"], pool["pred"]
            summary.append({"protocol": protocol, "collection_window_ms": duration, "n_windows": len(truth),
                            "pooled_accuracy": round(accuracy_score(truth, pred), 6),
                            "participant_macro_f1_mean": round(float(np.mean([
                                 f1_score(a, b, labels=LABELS, average="macro", zero_division=0)
                                 for a, b in pool["people"].values()])), 6),
                            "feature_plus_predict_p50_ms": round(float(np.median(pool["times"])), 6),
                            "feature_plus_predict_p95_ms": round(float(np.percentile(pool["times"], 95)), 6),
                            "timed_calls": len(pool["times"])})
            np.savetxt(output / f"confusion_{protocol}_{duration}ms.csv",
                       confusion_matrix(truth, pred, labels=LABELS), fmt="%d", delimiter=",",
                       header=",".join(NAMES), comments="")
    people_rows = []
    for protocol in ("within_person", "unseen_person"):
        for duration in durations:
            for person in sorted({r.participant for r in records}):
                group = [r for r in rows if (r["protocol"], r["window_ms"], r["participant"]) ==
                         (protocol, duration, person)]
                total = sum(r["test_windows"] for r in group)
                people_rows.append({"protocol": protocol, "window_ms": duration, "participant": person,
                                    "n_test_windows": total,
                                    "mean_recording_macro_f1": round(float(np.mean([r["macro_f1"] for r in group])), 6),
                                    "weighted_accuracy": round(float(np.average([r["accuracy"] for r in group],
                                                                               weights=[r["test_windows"] for r in group])), 6)})
    write_csv(output / "folds.csv", rows)
    write_csv(output / "participants.csv", people_rows)
    write_csv(output / "summary.csv", summary)
    metadata = {"archive_sha256": digest(path), "participants": len({r.participant for r in records}),
                "recordings": len(records),
                "missing_label_samples_mapped_to_unmarked": sum(r.skipped_rows for r in records), "python": platform.python_version(), "numpy": np.__version__,
                "scikit_learn": sklearn_version, "machine": platform.machine(), "system": platform.system(),
                "thread_limits": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                "windows_ms": durations, "label_order": list(NAMES),
                "timing_scope": "warm feature extraction + standardization + predict; first fold per protocol/duration, 100 calls",
                "timing_fold": list(planned[0][2].key),
                "real_dataset_checksum_matches": digest(path) == SHA256}
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text()
        metadata["cpu"] = next(line.split(":", 1)[1].strip() for line in cpuinfo.splitlines() if line.startswith("model name"))
    except (OSError, StopIteration):
        metadata["cpu"] = platform.processor() or "unavailable"
    if replay:
        metadata["replay"] = render_replay(output, *replay, real_data=metadata["real_dataset_checksum_matches"])
    else:
        metadata["replay"] = "No incorrect unseen-person prediction found; no error replay generated."
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def render_replay(output, record, eligible, pred, error_idx, *, real_data):
    """Render a held-out misclassification with samplewise labels and nearby predictions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    error = eligible[error_idx]
    t0 = max(int(record.time[0]), error.end_ms - 1000)
    t1 = min(int(record.time[-1]), error.end_ms + 1100)
    ix = np.flatnonzero((record.time >= t0) & (record.time <= t1))
    t = (record.time[ix] - t0) / 1000
    signal = record.samples[ix]
    scale = max(float(np.percentile(np.abs(signal), 99)), 1e-12)
    offsets = np.arange(8)[::-1] * 2.5
    fig, (ax, labels) = plt.subplots(2, 1, sharex=True, figsize=(8, 4.4),
                                      gridspec_kw={"height_ratios": [3, 2]})
    fig.suptitle(f"Held-out participant {record.participant}, recording {record.session} "
                 f"({'UCI 481' if real_data else 'unverified archive / fixture'})")
    for c in range(8):
        ax.plot(t, np.clip(signal[:, c] / scale, -2.2, 2.2) + offsets[c], lw=0.68)
    ax.set(yticks=offsets, yticklabels=[f"CH {i+1}" for i in range(8)],
           ylabel="Scaled EMG", xlim=(0, (t1 - t0) / 1000))
    labels.plot(t, np.where(np.isin(record.labels[ix], LABELS), record.labels[ix], np.nan),
                label="Ground truth", drawstyle="steps-post", lw=2)
    in_view = [(w, p) for w, p in zip(eligible, pred, strict=True) if t0 <= w.end_ms <= t1]
    labels.scatter([(w.end_ms - t0) / 1000 for w, _ in in_view], [p for _, p in in_view],
                   marker="x", color="darkorange", label="Predicted (window end)")
    labels.set(yticks=LABELS, yticklabels=NAMES, ylabel="Gesture", xlabel="Replay time (s)", ylim=(0.5, 6.5))
    labels.legend(loc="upper left", prop={"size": 7})
    for panel in (ax, labels):
        panel.axvspan((error.start_ms-t0) / 1000, (error.end_ms-t0) / 1000, color="red", alpha=0.13)
    labels.annotate("Incorrect classification", xy=((error.end_ms-t0)/1000, pred[error_idx]),
                    xycoords="data", xytext=(0.98, 0.98), textcoords="axes fraction", ha="right", va="top",
                    fontsize=8, arrowprops={"arrowstyle": "->", "color": "#972020"})
    fig.tight_layout()
    fig.savefig(output / "replay_error.png", dpi=130)
    cursors = [p.axvline(0, color="#343858", alpha=0.55) for p in (ax, labels)]

    def frame(at):
        for cursor in cursors:
            cursor.set_xdata([at, at])
        return cursors

    animation = FuncAnimation(fig, frame, frames=np.linspace(t[0], t[-1], 80), repeat=True, blit=True)
    animation.save(output / "replay_error.gif", writer=PillowWriter(fps=10), dpi=85)
    plt.close(fig)
    return {"participant": record.participant, "recording": record.session, "window_start_ms": error.start_ms,
            "window_end_ms": error.end_ms, "actual": NAMES[error.truth-1], "predicted": NAMES[int(pred[error_idx])-1],
            "note": "First error in ordered folds; a selected qualitative example, not prevalence."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/uci-481.zip"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--windows-ms", nargs="+", type=int, default=[100, 200, 300])
    parser.add_argument("--limit-participants", type=int)
    args = parser.parse_args()
    if len(set(args.windows_ms)) != len(args.windows_ms):
        parser.error("window durations must be unique")
    if args.download:
        download(args.archive)
    evaluate(args.archive, args.output, args.windows_ms, args.limit_participants)


if __name__ == "__main__":
    main()
