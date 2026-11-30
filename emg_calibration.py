"""Paired, cross-record test of a simple label-free feature calibration baseline."""
from __future__ import annotations

import argparse
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.metrics import accuracy_score, f1_score

from emg_bench import LABELS, SHA256, batch, coverage_windows, digest, features, make_model, read_records, windows, write_csv

WINDOW_MS = 200
CALIBRATION_MS = 30_000
MIN_CALIBRATION_WINDOWS = 30
BOOTSTRAP_DRAWS = 10_000
SEED = 0


def unlabeled_prefix(time: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Extract the first 30 seconds by timestamp; this function cannot receive labels."""
    if not len(time):
        return np.empty((0, samples.shape[1] * 2))
    stop = np.searchsorted(time, time[0] + CALIBRATION_MS)
    rows = [features(samples[a:b]) for a, b, _, _ in coverage_windows(time[:stop], WINDOW_MS)]
    return np.vstack(rows) if rows else np.empty((0, samples.shape[1] * 2))


def robust_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q1, median, q3 = np.quantile(x, [0.25, 0.5, 0.75], axis=0)
    return median, q3 - q1


@dataclass(frozen=True)
class Alignment:
    offset: np.ndarray
    gain: np.ndarray

    @classmethod
    def fit(cls, target: np.ndarray, source: np.ndarray) -> Alignment:
        """Half-strength median shift and bounded geometric half-strength scaling."""
        return cls.fit_reference(target, robust_stats(source))

    @classmethod
    def fit_reference(cls, target: np.ndarray, reference: tuple[np.ndarray, np.ndarray]) -> Alignment:
        """Fit against precomputed source median and IQR."""
        if len(target) < MIN_CALIBRATION_WINDOWS:
            raise ValueError("Too few unlabeled calibration windows")
        target_center, target_iqr = robust_stats(target)
        source_center, source_iqr = reference
        ratio = np.ones_like(target_iqr)
        stable = (target_iqr > 1e-8) & (source_iqr > 1e-8)
        np.divide(source_iqr, target_iqr, out=ratio, where=stable)
        gain = np.sqrt(np.clip(ratio, 0.25, 4.0))
        offset = target_center + 0.5 * (source_center - target_center) - gain * target_center
        return cls(offset=offset, gain=gain)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return x * self.gain + self.offset


def split_recordings(records):
    by_person = {}
    for record in records:
        by_person.setdefault(record.participant, []).append(record)
    if len(by_person) < 2:
        raise ValueError("Need at least two distinct participants")
    for person, own in sorted(by_person.items()):
        if len(own) != 2 or len({r.key for r in own}) != 2:
            raise ValueError(f"Need two distinct recordings for {person}")
        source = [r for r in records if r.participant != person]
        yield person, source, [(own[0], own[1]), (own[1], own[0])]


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0))


def bootstrap_mean_interval(values: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    selections = rng.integers(len(values), size=(BOOTSTRAP_DRAWS, len(values)))
    return np.percentile(values[selections].mean(axis=1), [2.5, 97.5]).tolist()


def run(archive: Path, output: Path, limit: int | None = None) -> dict:
    if digest(archive) != SHA256:
        raise ValueError("Expected the verified official UCI EMG archive")
    records = read_records(archive)
    if limit is not None:
        keep = sorted({r.participant for r in records})[:limit]
        records = [r for r in records if r.participant in keep]
    split = list(split_recordings(records))
    labeled = {r.key: batch(windows(r, WINDOW_MS)) for r in records}
    unlabeled = {r.key: unlabeled_prefix(r.time, r.samples) for r in records}
    people, fold_rows, all_truth, all_base, all_adapted = [], [], [], [], []

    for person, source, pairs in split:
        source_prefix = np.vstack([unlabeled[r.key] for r in source])
        train_x = np.vstack([labeled[r.key][0] for r in source])
        train_y = np.concatenate([labeled[r.key][1] for r in source])
        model = make_model().fit(train_x, train_y)
        person_y, person_base, person_adapted = [], [], []

        for calibration, test in pairs:
            calibration_x = unlabeled[calibration.key]
            alignment = Alignment.fit(calibration_x, source_prefix)
            test_x, test_y = labeled[test.key]
            base = model.predict(test_x)
            adapted = model.predict(alignment.transform(test_x))
            fold_rows.append({
                "participant": person, "calibration_recording": calibration.session, "test_recording": test.session,
                "calibration_windows": len(calibration_x), "test_windows": len(test_y),
                "baseline_macro_f1": macro_f1(test_y, base), "calibrated_macro_f1": macro_f1(test_y, adapted),
            })
            person_y.extend(test_y)
            person_base.extend(base)
            person_adapted.extend(adapted)

        pre, post = macro_f1(person_y, person_base), macro_f1(person_y, person_adapted)
        people.append({
            "participant": person, "test_windows": len(person_y),
            "baseline_macro_f1": pre, "calibrated_macro_f1": post, "macro_f1_delta": post - pre,
            "baseline_accuracy": float(accuracy_score(person_y, person_base)),
            "calibrated_accuracy": float(accuracy_score(person_y, person_adapted)),
        })
        all_truth.extend(person_y)
        all_base.extend(person_base)
        all_adapted.extend(person_adapted)

    delta = np.array([p["macro_f1_delta"] for p in people])
    calibration_counts = [f["calibration_windows"] for f in fold_rows]
    summary = {
        "archive_sha256": SHA256, "participants": len(people), "recording_folds": len(fold_rows),
        "test_windows": len(all_truth), "window_ms": WINDOW_MS, "calibration_prefix_ms": CALIBRATION_MS,
        "usable_calibration_windows_range": [min(calibration_counts), max(calibration_counts)],
        "participant_mean_macro_f1": {
            "baseline": float(np.mean([p["baseline_macro_f1"] for p in people])),
            "calibrated": float(np.mean([p["calibrated_macro_f1"] for p in people])),
            "paired_delta": float(delta.mean()),
            "descriptive_paired_bootstrap_95_interval": bootstrap_mean_interval(delta),
            "improved": int((delta > 1e-12).sum()), "worsened": int((delta < -1e-12).sum()),
            "worsened_by_at_least_5pp": int((delta <= -0.05).sum()),
        },
        "pooled_accuracy": {
            "baseline": float(accuracy_score(all_truth, all_base)),
            "calibrated": float(accuracy_score(all_truth, all_adapted)),
        },
        "python": platform.python_version(), "numpy": np.__version__, "scikit_learn": sklearn_version,
        "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": SEED,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "folds.csv", fold_rows)
    write_csv(output / "participants.csv", people)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/uci-481.zip"))
    parser.add_argument("--output", type=Path, default=Path("outputs/calibration"))
    parser.add_argument("--limit-participants", type=int)
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.output, args.limit_participants), indent=2))


if __name__ == "__main__":
    main()
