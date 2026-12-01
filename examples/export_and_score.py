"""Export stored runs to JSONL and score them with a trained model.

Assumes `arl benchmark run ...` and `arl reliability train` have been run.

Run: python examples/export_and_score.py
"""

from __future__ import annotations

from pathlib import Path

from arl.exporters.jsonl import dumps_record, trajectory_to_record
from arl.importers.jsonl import load_jsonl
from arl.reliability.features import extract_features
from arl.reliability.model import ReliabilityModel
from arl.storage.repository import Repository


def main() -> None:
    out = Path("reports/runs.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with Repository("arl.db") as repo:
        results = {e.run_id: e.success for e in repo.list_evaluation_results()}
        lines = [
            dumps_record(
                trajectory_to_record(r.id, repo.get_trajectory(r.id).events, results.get(r.id))
            )
            for r in repo.list_runs()
        ]
    out.write_text("".join(line + "\n" for line in lines), encoding="utf-8")

    model = ReliabilityModel.load("models/reliability_model.json")
    for trajectory in load_jsonl(out):
        p = model.predict_proba(extract_features(trajectory.events).as_list())
        print(f"{trajectory.run_id[:8]}  success={trajectory.success}  p_fail={p:.2f}")


if __name__ == "__main__":
    main()
