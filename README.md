<div align="center">

# Agentic Reliability Lab (ARL)

**Run tool-using agents on deterministic tasks, record every step, diagnose failures, and predict them before the run ends.**

[![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](#installation)
[![Package Manager](https://img.shields.io/badge/uv-supported-purple.svg)](https://github.com/astral-sh/uv)
[![Typechecked](https://img.shields.io/badge/mypy-strict-success.svg)](#development--quality-assurance)
[![Code Style](https://img.shields.io/badge/linter-ruff-orange.svg)](#development--quality-assurance)
[![Platform](https://img.shields.io/badge/platform-Windows_%7C_macOS_%7C_Linux-lightgrey.svg)](#installation)

[Overview](#overview) · [Architecture](#system-architecture) · [Installation](#installation) · [CLI & Benchmarks](#benchmarks) · [ML Reliability](#early-warning-reliability-prediction)

</div>

---

## Overview

Agent runs usually go wrong in recognisable ways well before they time out:
the same tool call repeated with the same arguments, a failing call retried
unchanged, an agent that stops early or never writes its output.

ARL is a small, local lab for studying that:

1. **Record.** Every decision, tool call and tool result becomes a typed
   event in a trajectory, stored in SQLite. Tools run against an in-memory
   filesystem, so runs are deterministic and never touch the host disk.
2. **Grade.** Deterministic graders check the final workspace state. No
   LLM-as-judge.
3. **Diagnose.** Rule-based detectors assign a failure category with the
   exact event ids as evidence.
4. **Predict.** A logistic regression over nine trajectory features scores
   partial trajectories (20%..100% of the run) and can stop a run that is
   likely to fail.

The agent most experiments use is a scripted reference policy with
injectable faults, not an LLM, so the numbers below describe synthetic
failure shapes. An adapter for real models (Anthropic, OpenAI-compatible)
is included. See [`docs/research/limitations.md`](docs/research/limitations.md).

---

## What is in the box

| Area | What you get |
| :--- | :--- |
| Runtime | Agent loop with step and time budgets, five sandboxed tools (`filesystem`, `calculator`, `search`, `shell`, `text`), an optional monitor that can stop or override decisions. |
| Agents | Scripted reference agent with fault injection (`FaultProfile`) and eighteen task ops (`reference_plan`); LLM adapter for Anthropic and OpenAI-compatible APIs. |
| Benchmarks | Seven suites, including `transforms` (51 tasks, 18 ops) and `failures` (one deterministic scenario per detector). |
| Grading | Thirteen deterministic graders, including regex, line-set, JSON, numeric range and composite `all_of` / `any_of`; specs validated at load time. |
| Diagnosis | Fourteen detectors covering looping, oscillation, error streaks, unknown tools, step-budget exhaustion, writes before reads and protected-path violations. |
| Prediction | Logistic regression over nine features, grouped cross-validation with bootstrap CIs, Brier score, calibration error and run-level early-warning statistics. |
| Tooling | `arl` CLI, SQLite storage, JSONL import/export, local FastAPI dashboard. |

---

## System Architecture

```text
+-----------------------------------------------------------------------+
|                         CLI  /  Web Dashboard                         |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                            Runtime Engine                             |
|  [ Agent Policy ] -> [ Monitor (optional) ] -> [ Sandboxed Tools ]  |
|                \                     /                                |
|                 v                   v                                 |
|              [ Typed Trajectory Recorder ]                            |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                          Evaluation Pipeline                          |
|                           [ State Graders ]                           |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                    Reliability & Prediction Engine                    |
|   [ Prefix Feature Extractor (20%..100%) ] ---> [ ML Classifiers ]    |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                        SQLite Telemetry Storage                       |
+-----------------------------------------------------------------------+
```

See [`docs/architecture.md`](docs/architecture.md) for component boundaries, data schemas, and execution flow.

---

## Installation

ARL runs on **Linux**, **macOS**, and **Windows** (Python `3.12+`). You can use [**uv**](https://github.com/astral-sh/uv) or standard `venv` + `pip`.

### 1. Install `uv` (Optional)

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Clone & Set Up Workspace

#### Linux & macOS
```bash
git clone https://github.com/DushaneW/agentic-reliability-lab.git
cd agentic-reliability-lab

# Using uv:
uv sync
uv pip install -e .

# Or using standard Python venv:
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env
```

#### Windows (PowerShell)
```powershell
git clone https://github.com/DushaneW/agentic-reliability-lab.git
cd agentic-reliability-lab

# Using uv:
uv sync
uv pip install -e .

# Or using standard Python venv:
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

Copy-Item .env.example .env
```

---

## Quickstart & CLI Walkthrough

### 1. Run the Smoke Benchmark Suite
```bash
$ arl benchmark run benchmarks/smoke
Task        Run ID    Result  Steps
smoke-001   97f1fd94  PASS    5
smoke-002   e1a3ad1b  PASS    5

2/2 tasks passed
```

### 2. Inspect Trajectories
```bash
$ arl runs list --failed
$ arl runs inspect <RUN_ID>      # an unambiguous id prefix is enough
$ arl runs stats                 # pass rate per task, failure categories
$ arl runs export runs.jsonl     # JSONL for `arl reliability score` or other tools
```

### 3. Launch the Local Telemetry Dashboard
```bash
make dashboard
# Or directly via uvicorn:
uvicorn arl.dashboard.app:app --reload
```

See [`docs/getting-started.md`](docs/getting-started.md) for the full walkthrough.

---

## Benchmarks

ARL groups benchmarks into suites targeting specific operations:

| Suite | Tasks | Purpose |
| :--- | :---: | :--- |
| `benchmarks/smoke` | 2 | Sanity check of the runtime, filesystem and grading pipeline. |
| `benchmarks/coding` | 10 | Sum the numbers in `input.txt`; input size varies with difficulty. |
| `benchmarks/tool_use` | 5 | Same operation with larger inputs. |
| `benchmarks/recovery` | 3 | Degenerate inputs: zero, cancelling pairs, large magnitudes. |
| `benchmarks/adversarial` | 3 | Tight step budgets (`max_steps=4`). |
| `benchmarks/failures` | 10 | Deterministic trajectories that each trigger one failure category. |
| `benchmarks/transforms` | 51 | Eighteen ops (mean, median, sort, dedupe, counts, case, ...) the reference agent can solve. |
| `benchmarks/diverse` | 10 | Hand-written multi-file tasks for LLM agents; the reference agent cannot solve them. |

The first five suites are generated and all use one operation (sum). That
is why `transforms` exists; see [`docs/benchmarks.md`](docs/benchmarks.md).

See [`docs/benchmarks.md`](docs/benchmarks.md) for benchmark details.

---

## Early-Warning Reliability Prediction

ARL predicts whether an active agent run will fail using only a partial trajectory prefix ($\le 60\%$ of steps completed), allowing early-stop interventions to save compute and token costs.

### Training & Evaluating Predictors

```bash
# Train baseline predictors across fault profiles
arl reliability train --seeds-per-profile 10

# Evaluate predictive performance across completion horizons (20%..100%)
arl reliability evaluate

# Run 5-fold grouped cross-validation with bootstrap confidence intervals
arl reliability cv --seeds-per-profile 10

# Calibration and run-level early warning on fresh seeds
arl reliability calibration --threshold 0.6
```

### Benchmark Evaluation Results

These numbers come from the scripted reference agent with injected faults, not from LLM runs.

Evaluated across **6,630 trajectory prefixes** from **1,360 controlled runs** (17 tasks $\times$ 8 behavioral profiles $\times$ 10 seeds; 41% overall failure rate). Models extract 9 trajectory features, including repetition ratio, action diversity, and error recency ([`docs/research/methodology.md`](docs/research/methodology.md)).

**Early-Warning Performance (Prefixes $\le 60\%$ Complete, 5-Fold Run-Grouped CV):**

| Predictor Model | AUROC (95% CI) |
| :--- | :---: |
| Constant Baseline | `0.500` |
| Trajectory Length Only (Single Feature) | `0.547` `[0.533, 0.560]` |
| Tool Error Count Only (Single Feature) | `0.549` `[0.521, 0.579]` |
| **Logistic Regression (9 Structural Features)** | **`0.771`** `[0.756, 0.788]` |
| **Gradient Boosting (9 Structural Features)** | **`0.791`** `[0.773, 0.808]` |

**Key Findings:**
- **Structural Signal vs. Heuristics:** Multi-feature models (`0.771-0.791` AUROC) outperform single-metric heuristics like trajectory length (`0.547`) or raw error counts (`0.549`).
- **Horizon Progression:** Predictive power scales from the 20% prefix horizon (`0.596` AUROC) through the 60% early-warning window (`0.791` AUROC) and up to full-trajectory classification (`0.893` AUROC at 80-100%).
- **Profile Generalization:** Across held-out fault profiles, within-profile AUROC spans `0.59` to `0.80`.

See [`docs/research/experiments.md`](docs/research/experiments.md) and [`docs/research/cv_report.md`](docs/research/cv_report.md) for full tables and analysis.

---

## Reproducible Experiments & Interventions

Compare agent configurations and runtime interventions:

```bash
arl experiment run experiments/configs/baseline.yaml
arl experiment run experiments/configs/noisy_agent.yaml
arl experiment run experiments/configs/noisy_agent_intervention.yaml   # needs a trained model
arl experiment compare <EXPERIMENT_A_ID> <EXPERIMENT_B_ID>
```

With `intervention.enabled`, the trained model scores each run as it goes
and stops it once the predicted failure probability reaches the threshold.
Stops are recorded as `intervention` events and counted in the result.

Configuration schemas and intervention policies are documented in [`docs/configuration.md`](docs/configuration.md).

---

## Failure diagnosis

Failed runs get one category, chosen by the strongest detector that fires,
plus the event ids that triggered it:

| Category | Signal |
| :--- | :--- |
| `safety_violation` | write/delete/move touching a path in `metadata.protected_paths` |
| `timeout_failure` | run hit its time budget |
| `looping_failure` | identical consecutive calls, or A/B/A/B oscillation |
| `error_recovery_failure` | failing call retried unchanged, or 3+ errors in a row |
| `tool_execution_failure` | the same tool failed twice or more |
| `tool_selection_failure` | call to a tool that does not exist; isolated tool errors |
| `planning_failure` | step budget exhausted, or finished without attempting output |
| `premature_termination` | finished early without succeeding |
| `context_failure` | output written before anything was read |
| `incorrect_output` | clean run, wrong answer |

```bash
arl runs analyze <RUN_ID>
```

Details and caveats: [`docs/failure-analysis.md`](docs/failure-analysis.md).

---

## Security & Sandboxing

All agent tool invocations operate inside a restricted execution boundary:
- **Virtual Filesystem Isolation:** File reads and writes are scoped to isolated temporary workspace directories per run.
- **Subprocess Hardening:** The `shell` tool executes commands under a binary allow-list, a sanitized environment (`env={}`), and process timeouts.
- **Text queries without a shell:** The `text` tool covers grep/head/tail/replace on sandbox files, with regex patterns capped at 200 characters.

See [`SECURITY.md`](SECURITY.md) for the threat model and security guidelines.

---

## Development & Quality Assurance

ARL uses `mypy --strict`, `ruff`, and a pytest suite with unit, integration and end-to-end tests.

```bash
make install      # Install package and development dependencies
make test         # Run the pytest suite
make lint         # Run ruff static linter
make typecheck    # Run mypy --strict across the arl package
make check        # Execute lint, typecheck, and test suites sequentially
make benchmark    # Run the smoke benchmark suite
make validate     # Load every benchmark suite and check graders
make dashboard    # Launch the local FastAPI telemetry dashboard
```

---

## Documentation Index

- [**Getting Started Guide**](docs/getting-started.md) - End-to-end installation and CLI tutorial.
- [**System Architecture**](docs/architecture.md) - Internal module design, schemas, and data flow.
- [**Evaluation Design**](docs/evaluation.md) - Grading principles and task assertions.
- [**Benchmarks Reference**](docs/benchmarks.md) - Breakdown of all task suites and scenarios.
- [**Research Methodology**](docs/research/methodology.md) - Feature engineering and ML pipeline design.
- [**Experiments & CV Reports**](docs/research/experiments.md) - Statistical tables and validation protocols ([`cv_report.md`](docs/research/cv_report.md) · [`limitations.md`](docs/research/limitations.md)).
- [**Configuration & Interventions**](docs/configuration.md) - YAML experiment specs and early-stop rules.
- [**Failure Analysis**](docs/failure-analysis.md) - Detectors, categories and their known blind spots.
- [**Reliability Prediction**](docs/reliability.md) - Features, calibration and early-warning metrics.
- [**Security Model**](docs/security.md) - Sandbox boundaries and what they do not cover.
