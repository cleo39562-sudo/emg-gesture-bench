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

## Dataset attribution

N. Krilova, I. Kastalskiy, V. Kazantsev, V. Makarov, and S. Lobov (2018), **EMG Data for Gestures**, UCI Machine Learning Repository, [DOI 10.24432/C5ZP5C](https://doi.org/10.24432/C5ZP5C). The [official dataset](https://archive.ics.uci.edu/dataset/481/emg%2Bdata%2Bfor%2Bgestures) is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Replay excerpts are derived from that dataset; channel values are scaled for visualization and predictions were added by this benchmark. No nonpublic recordings are used.

## Project provenance

The initial implementation, tests, and analysis were prepared with AI assistance. The published results are reproducible local benchmark measurements; they are not claims about personal authorship or hardware deployment.
