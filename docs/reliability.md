# Reliability Prediction

See `docs/research/methodology.md` and `docs/research/experiments.md` for
the full research writeup. This page is the practical/API-level summary.

## Training

```bash
uv run arl reliability train --seeds-per-profile 10
```

Generates a labeled dataset (`arl/reliability/dataset.py`) from the
benchmark suite under 8 fault profiles, trains a logistic regression
(`arl/reliability/model.py`), and writes:

- `models/reliability_model.json` — the fitted logistic-regression coefficients (plain JSON;
  pickle files are refused because loading one executes code)
- `models/reliability_metrics.json` — AUROC/AUPRC/precision/recall/F1,
  per-completion-fraction AUROC, and feature importances from this run

## Using the trained model

```python
from arl.reliability.model import ReliabilityModel
from arl.reliability.features import extract_features

model = ReliabilityModel.load("models/reliability_model.json")
probability = model.predict_proba(extract_features(trajectory_events).as_list())
```

## Feature set

See `arl/reliability/features.py` — 9 features computed purely from the
event log available at prediction time (no lookahead). Listed with
descriptions in `docs/research/methodology.md`.

## Intervention

`arl/experiments/intervention.py` implements one strategy: force the agent
to `finish` when predicted failure probability crosses a threshold,
instead of letting it keep burning steps. Read
`docs/research/limitations.md` before assuming this "fixes" failing
runs — it only reduces wasted steps on runs already headed for the label
it predicts; it cannot make a failing run succeed.


## Calibration and early warning

AUROC only says whether failing runs rank above passing ones. Two more
questions matter when the score drives an intervention:

- **Is the probability calibrated?** `arl/reliability/metrics.py` provides
  `brier_score`, `expected_calibration_error` and `calibration_bins`
  (equal-width bins for a reliability diagram). `arl reliability train`
  now records Brier score and ECE in the metrics file.
- **How early does the warning arrive, and at what cost?** `early_warning`
  folds prefix-level predictions into run-level numbers at one threshold:
  share of failing runs detected, the average point in the run where the
  first alarm fired, and the share of passing runs that raised a false
  alarm. `threshold_sweep` and `threshold_for_recall` help pick the
  threshold.

```bash
uv run arl reliability calibration --threshold 0.6
```

`calibration` generates fresh runs with seeds offset by `--base-seed`
(default 10000) so they do not overlap the training runs, scores them with
the saved model, and prints the reliability table and early-warning summary.


## Extended features (opt-in)

`extract_extended_features` returns the nine default features plus
`longest_error_streak`, `write_attempts`, `read_before_first_write` and
`longest_identical_run`. The default model and its saved format still use
the nine `FEATURE_NAMES`, so existing models keep loading; the extended
set is for experiments and has not been evaluated in the published tables.
