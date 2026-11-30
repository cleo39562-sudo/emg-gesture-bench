# Surface EMG Gesture Benchmark

**Can a lightweight gesture classifier generalize to a person it was never trained on, and how much observation time does it need?** This CPU-only benchmark compares recording-level within-person validation with participant-held-out evaluation on eight-channel forearm surface EMG. It reports data collection time separately from local model computation.

## Reproduce

Python 3.11+ (tested with Python 3.12). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python emg_bench.py --download --output outputs
```

Set the equivalent environment variables separately if your shell does not support the last command. `--download` fetches the official ZIP into `data/`, verifies the expected SHA-256, and leaves the data out of Git. To use a previously downloaded ZIP, pass `--archive /path/to/uci-481.zip` without `--download`. The full run uses 36 participants and three window lengths. For a quick integration check, add `--limit-participants 4 --windows-ms 200` and a separate output directory; this is not a comparable full benchmark.

## Experimental design

- **Split recordings before extracting features.** For each participant, evaluate both recordings separately. In the within-person protocol, train on the other recording only. In the unseen-person protocol, train on both recordings of the other 35 people and never on any recording of the held-out person. Both protocols use identical test windows. Their training-set sizes differ, so this is a comparison of two deployment settings, not an isolated estimate of the effect of cohort shift.
- **Respect time and labels.** Make non-overlapping 100, 200, and 300 ms windows by recorded timestamps; keep only windows containing one of the six common classes throughout, with sufficient temporal coverage. Skip mixed, unmarked, rare class 7, and gappy windows. One source row at participant 34, recording 1, 97,144 ms has no class token; explicitly preserve that timestamp as unmarked instead of interpolating the class or treating it as rest.
- **Use a small baseline.** On each channel, compute mean absolute value and average absolute difference between consecutive samples (sample-normalized waveform length), giving 16 features. Fit standardization and multinomial logistic regression on training windows only. Fixed choices are not tuned against the held-out scores.
- **Report latency honestly.** Nominal acquisition window is 100–300 ms; warm per-window feature extraction, standardization, and prediction are timed separately on the first test recording (100 calls per protocol and window). This is not device or end-to-end latency. It excludes Bluetooth, buffering beyond the window, GUI rendering, actuator movement, and off-device overhead.
- **Do not overread the scores.** Gesture transitions and unlabeled intervals are intentionally outside the scoring set. The dataset has static gestures and two recordings per person, not continuous real-world usage or cross-day validation. A replay of one selected error is an example for debugging, not evidence of its frequency.

## Measured baseline

A full run on the verified UCI archive (36 participants, 72 recordings) produced:

| Window to collect | Within-person accuracy | Unseen-person accuracy | Unseen-person local compute p50 |
| ---: | ---: | ---: | ---: |
| 100 ms | 92.06% | 78.67% | 0.112 ms |
| 200 ms | 93.76% | 79.78% | 0.233 ms |
| 300 ms | 93.89% | 79.99% | 0.254 ms |

Accuracy is pooled across the eligible windows. At 200 ms, unseen-person accuracy was **13.99 percentage points lower** on the same 6,893 test windows. Going from 200 to 300 ms added 100 ms of nominal observation time for a 0.21-point difference on a *different* subset of windows; this comparison does not prove a causal benefit. Timing is a small, illustrative first-fold sample from one host; consult [metadata](results/metadata.json), [summary](results/summary.csv), and [participant metrics](results/participants.csv).

![Eight-channel replay of a held-out fist window predicted as wrist flexion](results/replay_error.gif)

This replay shows one held-out **fist → wrist flexion** error (participant 01, recording 1, source timestamp 7,401–7,601 ms). The following windows recover the correct label in this clip. Do not infer which channel caused the error from the plot alone; channel ablation on the training protocol would be a next experiment.

## Outputs

| File | What it shows |
| --- | --- |
| `summary.csv` | Pooled accuracy, mean participant macro-F1, and local compute timing by protocol/window |
| `participants.csv`, `folds.csv` | Individual and recording-level outcomes, without raw data |
| `confusion_*.csv` | Count matrices with identical true-row / predicted-column label order; see `metadata.json` |
| `metadata.json` | Archive checksum, software/CPU details, labels, cleaned-row count, and replay provenance |
| `replay_error.png`, `replay_error.gif` | Eight-channel trace plus ground truth and held-out prediction; a real incorrect window highlighted when a run finds one |

## Follow-up: 30 seconds of unlabeled calibration

Can a small sample of a new user's signal help without asking them to label gestures? This experiment holds the classifier and the 200 ms test windows fixed, then compares predictions with and without an unlabeled feature adjustment.

For each participant, fit the original classifier on the other 35 people. For each direction of the two-recording split, calibrate on only the first 30 seconds of the **other** recording from the target person. The calibration stage receives raw timestamps and EMG values, not gesture labels, and never reads any test-recording windows. Same-person recordings may be paired in either direction; this is a cross-record simulation, not a prospective or cross-day deployment.

The fixed adjustment moves each target feature median halfway toward the median of the matching unlabeled source prefixes, and scales dispersion halfway in log space toward the source interquartile range. The IQR ratio is capped to 0.25–4 before taking its square root; zero-spread dimensions use unit gain. This is a lightweight baseline, not a reproduction of [EMGSense](https://ieeexplore.ieee.org/document/10099164). The calibration prefix includes unmarked and mixed-gesture windows if timestamp coverage is adequate.

| Metric, identical 6,893 test windows | No calibration | 30 s unlabeled calibration | Change |
| --- | ---: | ---: | ---: |
| Mean participant macro-F1 | 77.99% | 82.99% | +5.00 pp |
| Pooled window accuracy | 79.78% | 83.80% | +4.02 pp |

Across 36 participants, macro-F1 improved for **26**, worsened for **9**, and was unchanged for **1**. One participant lost 5.20 points. The descriptive participant-resampling interval for the mean paired improvement was +3.14 to +6.92 points (10,000 draws). The leave-one-participant-out models share training data; this interval is not an independent external-validation interval. These results are specific to an offline run on one dataset and do not establish real-world benefit, device latency, or robustness to a different calibration activity mix.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python emg_calibration.py --archive data/uci-481.zip --output outputs/calibration
```

See the [summary](results/calibration/summary.json), [participant-level outcomes](results/calibration/participants.csv), and [recording-level outcomes](results/calibration/folds.csv). The published output contains derived metrics only, no raw EMG. The follow-up implementation and analysis also used AI assistance.

## Dataset attribution

N. Krilova, I. Kastalskiy, V. Kazantsev, V. Makarov, and S. Lobov (2018), **EMG Data for Gestures**, UCI Machine Learning Repository, [DOI 10.24432/C5ZP5C](https://doi.org/10.24432/C5ZP5C). The [official dataset](https://archive.ics.uci.edu/dataset/481/emg%2Bdata%2Bfor%2Bgestures) is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Replay excerpts are derived from that dataset; channel values are scaled for visualization and predictions were added by this benchmark. No nonpublic recordings are used.

## Project provenance

The initial implementation, tests, and analysis were prepared with AI assistance. The published results are reproducible local benchmark measurements; they are not claims about personal authorship or hardware deployment.

## Follow-up: does bounding calibration reduce large losses?

The same 36 people, 72 recording folds and 6,893 windows were evaluated offline. The bounded variant clips feature gains to 0.8–1.25 while keeping the original median shift. The nested selector used only the other participants to choose a policy for each test person. See [protocol and thresholds](GUARDRAIL_PROTOCOL.md).

| Policy | Mean participant macro-F1 | Gain vs none | Recording folds losing ≥5 pp | Worst recording delta |
| --- | ---: | ---: | ---: | ---: |
| No calibration | 77.99% | 0.00 pp | 0 / 72 | 0.00 pp |
| Original fixed calibration | 82.99% | +5.00 pp | 3 / 72 | −10.94 pp |
| Bounded calibration | 81.94% | +3.95 pp | 2 / 72 | −6.13 pp |
| Nested selector | 82.99% | +5.00 pp | 3 / 72 | −10.94 pp |

Bounding traded 1.05 points of mean macro-F1 for a smaller worst loss and one fewer recording fold losing ≥5 pp. It did **not** reduce declines overall: 10 people declined with bounded versus 9 with the original, and 12 recording folds declined versus 11. The nested selector chose the original calibration for all 36 people, so it provided **no** extra protection under these criteria: on the inner source folds, the original led the bounded version by 0.64–1.30 points, above the allowed 0.50-point gap every time. This is a retrospective result on the same dataset, not independent evidence, a safety guarantee, or a recommendation for device settings.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python emg_guardrail.py \
  --archive data/uci-481.zip --output outputs/guardrail
```

See [summary](results/guardrail/summary.json), [participants](results/guardrail/participants.csv), [recording folds](results/guardrail/folds.csv), and [inner selections](results/guardrail/selection.csv). The extension used AI assistance; the checked-in results contain derived metrics, no raw EMG.
