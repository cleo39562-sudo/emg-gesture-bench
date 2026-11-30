"""Compare guarded EMG calibration with source-only nested policy selection."""
from __future__ import annotations

import argparse
import json
import platform
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version

from emg_bench import SHA256, batch, digest, make_model, read_records, windows, write_csv
from emg_calibration import WINDOW_MS, Alignment, macro_f1, robust_stats, split_recordings, unlabeled_prefix

POLICIES = ("none", "bounded", "fixed")
REPORT = (*POLICIES, "nested")
TOL = 1e-12
MAX_MEAN_GAP = 0.005
SEVERE_LOSS = 0.05
GAIN_RANGE = (0.8, 1.25)


def bounded_fit(alignment: Alignment, prefix: np.ndarray) -> Alignment:
    """Clip gain while keeping the mapped calibration median unchanged."""
    center = np.median(prefix, axis=0)
    gain = np.clip(alignment.gain, *GAIN_RANGE)
    return Alignment(alignment.transform(center) - gain * center, gain)


def choose_policy(means: dict[str, float], severe: dict[str, int]) -> str:
    """Select from source-only scores with a fixed mean-performance guard."""
    ceiling = max(means.values())
    eligible = [p for p in POLICIES if ceiling - means[p] <= MAX_MEAN_GAP + TOL]
    best_risk = min(severe[p] for p in eligible)
    candidates = [p for p in eligible if severe[p] == best_risk]
    best_mean = max(means[p] for p in candidates)
    return next(p for p in candidates if best_mean - means[p] <= TOL)


def is_severe(delta: float) -> bool:
    return delta <= -SEVERE_LOSS + TOL


def run(archive: Path, output: Path, limit: int | None = None) -> dict:
    if digest(archive) != SHA256:
        raise ValueError("Expected the verified official UCI EMG archive")
    records = read_records(archive)
    ids = sorted({r.participant for r in records})
    if limit is not None:
        ids = ids[:limit]
        records = [r for r in records if r.participant in ids]
    if len(ids) < 3:
        raise ValueError("Nested validation needs at least three participants")

    pairs = {person: own for person, _, own in split_recordings(records)}
    labeled = {r.key: batch(windows(r, WINDOW_MS)) for r in records}
    unlabeled = {r.key: unlabeled_prefix(r.time, r.samples) for r in records}

    @lru_cache(maxsize=None)
    def fit(excluded: tuple) -> tuple:
        source = [r for r in records if r.participant not in excluded]
        source_x = np.vstack([labeled[r.key][0] for r in source])
        source_y = np.concatenate([labeled[r.key][1] for r in source])
        reference = np.vstack([unlabeled[r.key] for r in source])
        return make_model().fit(source_x, source_y), robust_stats(reference)

    def predict(person, model, reference) -> list[tuple]:
        result = []
        for calibration, test in pairs[person]:
            prefix = unlabeled[calibration.key]
            align = Alignment.fit_reference(prefix, reference)
            x, y = labeled[test.key]
            result.append((calibration, test, y, {
                "none": model.predict(x),
                "bounded": model.predict(bounded_fit(align, prefix).transform(x)),
                "fixed": model.predict(align.transform(x)),
            }))
        return result

    def inner_scores(rows: list[tuple]) -> tuple[dict[str, float], dict[str, int]]:
        truth = np.concatenate([r[2] for r in rows])
        pooled = {p: macro_f1(truth, np.concatenate([r[3][p] for r in rows])) for p in POLICIES}
        fold_scores = [{p: macro_f1(y, pred[p]) for p in POLICIES} for _, _, y, pred in rows]
        losses = {p: sum(is_severe(s[p] - s["none"]) for s in fold_scores) for p in POLICIES}
        return pooled, losses

    fold_rows, person_rows, selection_rows = [], [], []
    counts = Counter()
    for person in ids:
        source_scores = [
            inner_scores(predict(other, *fit(tuple(sorted((person, other))))))
            for other in ids if other != person
        ]
        means = {p: float(np.mean([s[0][p] for s in source_scores])) for p in POLICIES}
        severe = {p: sum(s[1][p] for s in source_scores) for p in POLICIES}
        selected = choose_policy(means, severe)
        selection_rows.append({
            "participant": person, "selected": selected,
            **{f"{p}_inner_macro_f1": means[p] for p in POLICIES},
            **{f"{p}_inner_severe_folds": severe[p] for p in POLICIES},
        })
        rows = predict(person, *fit((person,)))
        truth = np.concatenate([r[2] for r in rows])
        scores = {}
        for p in REPORT:
            key = selected if p == "nested" else p
            pred = np.concatenate([r[3][key] for r in rows])
            scores[p] = macro_f1(truth, pred)
            counts[p] += int(np.count_nonzero(truth == pred))
        person_rows.append({"participant": person, "test_windows": len(truth),
                            **{f"{p}_macro_f1": scores[p] for p in REPORT}})
        for calibration, test, y, pred in rows:
            fold_scores = {p: macro_f1(y, pred[selected if p == "nested" else p]) for p in REPORT}
            fold_rows.append({
                "participant": person, "calibration_recording": calibration.session,
                "test_recording": test.session, "test_windows": len(y), "selected": selected,
                **{f"{p}_macro_f1": fold_scores[p] for p in REPORT},
            })

    n_windows = sum(r["test_windows"] for r in person_rows)
    summary = {
        "archive_sha256": SHA256, "participants": len(ids), "recording_folds": len(fold_rows),
        "test_windows": n_windows, "window_ms": WINDOW_MS,
        "selection_histogram": dict(sorted(Counter(r["selected"] for r in selection_rows).items())),
        "bounded_gain_range": list(GAIN_RANGE), "inner_max_mean_gap": MAX_MEAN_GAP,
        "severe_loss_threshold": SEVERE_LOSS, "policies": {},
        "python": platform.python_version(), "numpy": np.__version__, "scikit_learn": sklearn_version,
    }
    for p in REPORT:
        deltas = [r[f"{p}_macro_f1"] - r["none_macro_f1"] for r in person_rows]
        fold_deltas = [r[f"{p}_macro_f1"] - r["none_macro_f1"] for r in fold_rows]
        summary["policies"][p] = {
            "mean_participant_macro_f1": float(np.mean([r[f"{p}_macro_f1"] for r in person_rows])),
            "pooled_accuracy": counts[p] / n_windows,
            "mean_delta": float(np.mean(deltas)),
            "participants_worse": sum(d < -TOL for d in deltas),
            "participants_severe": sum(is_severe(d) for d in deltas),
            "folds_worse": sum(d < -TOL for d in fold_deltas),
            "folds_severe": sum(is_severe(d) for d in fold_deltas),
            "worst_fold_delta": min(fold_deltas),
        }
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "folds.csv", fold_rows)
    write_csv(output / "participants.csv", person_rows)
    write_csv(output / "selection.csv", selection_rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/uci-481.zip"))
    parser.add_argument("--output", type=Path, default=Path("outputs/guardrail"))
    parser.add_argument("--limit-participants", type=int)
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.output, args.limit_participants), indent=2))


if __name__ == "__main__":
    main()
