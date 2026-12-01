# Configuration

## Environment variables

See `.env.example`. Currently one variable, `ARL_DB_PATH`, read by the
dashboard (`arl/dashboard/app.py`) to locate the SQLite database; CLI
commands take `--db` explicitly instead and default to `arl.db` in the
current directory.

## Experiment configs

YAML files under `experiments/configs/`, validated against
`arl.domain.experiment.ExperimentConfig`:

```yaml
name: baseline-clean
agent_type: reference
benchmark_path: benchmarks/coding
seed: 42
fault_profile: {}        # kwargs for arl.agents.reference.FaultProfile
intervention:
  enabled: false
  probability_threshold: 0.6
```

`fault_profile` keys map directly onto `FaultProfile`'s fields
(`wrong_tool_rate`, `repeat_action_rate`, `ignore_error_rate`,
`premature_termination_rate`); omit for a clean (fault-free) agent.

## Task grader config

Per-task grader configuration is documented in `docs/benchmarks.md`.

## Reliability model paths

`arl reliability train`/`evaluate` default to `models/reliability_model.json`
and `models/reliability_metrics.json`; override with `--model-path` /
`--metrics-path`.


## Live intervention

When `intervention.enabled` is true, `arl experiment run` loads the model
from `--model-path` (default `models/reliability_model.json`) and attaches a
monitor to every run. Before each decision executes, the monitor scores the
trajectory so far; if the predicted failure probability is at or above
`probability_threshold` and the agent wants another tool call, the run is
stopped. The stop is recorded as an `intervention` event and the run ends
with `terminated_reason: intervention_stop`.

```yaml
intervention:
  enabled: true
  probability_threshold: 0.7
```

`experiments/configs/noisy_agent_intervention.yaml` is a ready-made
example. Compare it against `noisy_agent.yaml` with
`arl experiment compare` to see how many steps the stops save and what
they cost in success rate.
