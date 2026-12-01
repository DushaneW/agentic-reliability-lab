"""`arl runs ...` commands."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from arl.cli._common import resolve_run
from arl.exporters.jsonl import dumps_record, trajectory_to_record
from arl.storage.repository import Repository

app = typer.Typer(help="List and inspect persisted runs.")
console = Console()


@app.command("list")
def list_runs(
    db: str = typer.Option("arl.db", help="SQLite database path"),
    task: str = typer.Option("", help="Only runs of this task id"),
    failed: bool = typer.Option(False, "--failed", help="Only runs whose evaluation failed"),
    limit: int = typer.Option(0, help="Show at most this many runs (0 = all)"),
) -> None:
    """List stored runs with their evaluation result."""
    repo = Repository(db)
    runs = repo.list_runs(task_id=task or None)
    evaluations = {e.run_id: e for e in repo.list_evaluation_results()}
    repo.close()

    if failed:
        runs = [r for r in runs if r.id in evaluations and not evaluations[r.id].success]
    if limit > 0:
        runs = runs[:limit]

    if not runs:
        console.print("[yellow]No runs found. Run `arl benchmark run <path>` first.[/yellow]")
        return

    table = Table("Run ID", "Task", "Agent", "Status", "Result")
    for run in runs:
        ev = evaluations.get(run.id)
        result = "-" if ev is None else ("[green]PASS[/green]" if ev.success else "[red]FAIL[/red]")
        table.add_row(run.id[:8], run.task_id, run.agent_name, run.status.value, result)
    console.print(table)


@app.command("inspect")
def inspect_run(
    run_id: str,
    db: str = typer.Option("arl.db", help="SQLite database path"),
) -> None:
    repo = Repository(db)
    run = resolve_run(repo, run_id)
    if run is None:
        console.print(f"[red]No run matching '{run_id}'[/red]")
        raise typer.Exit(1)

    trajectory = repo.get_trajectory(run.id)
    result = repo.get_task_result(run.id)
    evaluation_results = repo.list_evaluation_results([run.id])
    repo.close()

    console.print(f"[bold]Run {run.id}[/bold]  task={run.task_id}  agent={run.agent_name}")
    if result:
        console.print(
            f"terminated: {result.terminated_reason}   steps: {result.steps_taken}   "
            f"wall_time: {result.wall_time_seconds:.3f}s"
        )
    if evaluation_results:
        ev = evaluation_results[0]
        status = "[green]SUCCESS[/green]" if ev.success else "[red]FAILURE[/red]"
        console.print(f"evaluation: {status}  ({ev.details.get('detail', '')})")

    table = Table("Step", "Event", "Detail")
    for event in trajectory.events:
        detail = _summarize_payload(event.event_type.value, event.payload)
        table.add_row(str(event.step_index), event.event_type.value, detail)
    console.print(table)


@app.command("analyze")
def analyze_run(
    run_id: str,
    db: str = typer.Option("arl.db", help="SQLite database path"),
) -> None:
    repo = Repository(db)
    run = resolve_run(repo, run_id)
    if run is None:
        console.print(f"[red]No run matching '{run_id}'[/red]")
        raise typer.Exit(1)

    diagnosis = repo.get_failure_diagnosis(run.id)
    repo.close()

    if diagnosis is None:
        console.print("[yellow]No failure diagnosis recorded for this run.[/yellow]")
        return

    console.print(f"[bold]Run {run.id}[/bold]")
    console.print(f"Diagnosis: [bold]{diagnosis.category.value}[/bold]")
    console.print(f"Confidence: {diagnosis.confidence:.2f}")
    console.print(f"Wasted tool calls: {diagnosis.wasted_tool_calls}")
    console.print(f"Recovered: {diagnosis.recovered}")
    for evidence in diagnosis.evidence:
        event_refs = ", ".join(e[:8] for e in evidence.event_ids)
        console.print(f"  - {evidence.description} (events: {event_refs})")


@app.command("export")
def export_runs(
    output: str = typer.Argument(..., help="Destination .jsonl file"),
    db: str = typer.Option("arl.db", help="SQLite database path"),
) -> None:
    """Write every run as JSONL readable by `arl reliability score`."""
    repo = Repository(db)
    evaluations = {e.run_id: e for e in repo.list_evaluation_results()}
    lines = []
    for run in repo.list_runs():
        evaluation = evaluations.get(run.id)
        success = None if evaluation is None else evaluation.success
        record = trajectory_to_record(run.id, repo.get_trajectory(run.id).events, success)
        lines.append(dumps_record(record))
    repo.close()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    console.print(f"[green]Wrote {len(lines)} runs to {output}[/green]")


@app.command("stats")
def run_stats(db: str = typer.Option("arl.db", help="SQLite database path")) -> None:
    """Pass rate per task and how often each failure category occurred."""
    repo = Repository(db)
    runs = {r.id: r for r in repo.list_runs()}
    evaluations = repo.list_evaluation_results()
    diagnoses = repo.list_failure_diagnoses()
    repo.close()
    if not evaluations:
        console.print("[yellow]No evaluated runs.[/yellow]")
        return

    per_task: dict[str, list[bool]] = {}
    for ev in evaluations:
        per_task.setdefault(ev.task_id, []).append(ev.success)
    table = Table("Task", "Runs", "Passed", "Pass rate")
    for task_id, outcomes in sorted(per_task.items()):
        passed = sum(outcomes)
        table.add_row(task_id, str(len(outcomes)), str(passed), f"{passed / len(outcomes):.0%}")
    console.print(table)

    categories = Counter(d.category.value for d in diagnoses if d.run_id in runs)
    categories.pop("none", None)
    if categories:
        cat_table = Table("Failure category", "Runs")
        for category, count in categories.most_common():
            cat_table.add_row(category, str(count))
        console.print(cat_table)
    total_passed = sum(ev.success for ev in evaluations)
    console.print(f"{total_passed}/{len(evaluations)} evaluated runs passed")


@app.command("delete")
def delete_run_cmd(
    run_id: str,
    db: str = typer.Option("arl.db", help="SQLite database path"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation"),
) -> None:
    """Delete one run and everything recorded for it."""
    repo = Repository(db)
    run = resolve_run(repo, run_id)
    if run is None:
        repo.close()
        console.print(f"[red]No run matching '{run_id}'[/red]")
        raise typer.Exit(1)
    if not yes and not typer.confirm(f"Delete run {run.id} ({run.task_id})?"):
        repo.close()
        raise typer.Exit(1)
    repo.delete_run(run.id)
    repo.close()
    console.print(f"Deleted {run.id}")


def _summarize_payload(event_type: str, payload: dict[str, Any]) -> str:
    if event_type == "tool_call":
        return f"{payload.get('tool_name')}({payload.get('arguments')})"
    if event_type == "tool_result":
        summary = str(payload.get("result_summary", ""))
        return summary if len(summary) < 80 else summary[:77] + "..."
    if event_type == "tool_error":
        return f"{payload.get('tool_name')}: {payload.get('message')}"
    return str(payload.get("reason", ""))
