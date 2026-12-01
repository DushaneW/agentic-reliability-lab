"""`arl benchmark ...` commands."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from arl.agents.base import Agent
from arl.agents.llm import (
    AnthropicClient,
    ChatClient,
    LLMAgent,
    LLMClientError,
    OpenAICompatClient,
)
from arl.agents.reference import agent_from_task_metadata
from arl.analysis.engine import diagnose
from arl.domain.run import Run
from arl.evaluation.benchmark import load_benchmark
from arl.evaluation.engine import evaluate
from arl.runtime.runner import run_task
from arl.storage.repository import Repository

app = typer.Typer(help="Run and inspect benchmark suites.")
console = Console()


@dataclass
class BenchmarkRow:
    task_id: str
    run_id: str
    success: bool
    steps: int
    category: str


@app.command("list")
def list_benchmarks(
    benchmarks_dir: str = typer.Argument("benchmarks", help="Root directory of benchmark suites"),
) -> None:
    """List available benchmark suites and task counts."""
    root = Path(benchmarks_dir)
    if not root.is_dir():
        console.print(f"[red]No such directory: {root}[/red]")
        raise typer.Exit(1)

    table = Table("Suite", "Tasks")
    for suite_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        n_tasks = len(list(suite_dir.glob("*.yaml")))
        if n_tasks:
            table.add_row(suite_dir.name, str(n_tasks))
    console.print(table)


@app.command("validate")
def validate_benchmarks(
    paths: list[str] = typer.Argument(..., help="Benchmark suite directories"),
) -> None:
    """Load suites without running them; report schema and grader problems."""
    failed = False
    for path in paths:
        try:
            tasks = load_benchmark(path)
        except (OSError, ValueError) as exc:
            console.print(f"[red]{path}: {exc}[/red]")
            failed = True
            continue
        console.print(f"[green]{path}: {len(tasks)} tasks OK[/green]")
    if failed:
        raise typer.Exit(1)


@app.command("show")
def show_task(
    path: str = typer.Argument(..., help="Benchmark suite directory"),
    task_id: str = typer.Argument(..., help="Task id within the suite"),
) -> None:
    """Print one task's description, grader and initial files."""
    matches = [t for t in load_benchmark(path) if t.id == task_id]
    if not matches:
        console.print(f"[red]No task {task_id!r} in {path}[/red]")
        raise typer.Exit(1)
    task = matches[0]
    console.print(f"[bold]{task.id}[/bold]  ({task.category.value}, {task.difficulty.value})")
    console.print(task.description)
    console.print(f"grader: {task.grader.kind} {json.dumps(task.grader.config)}")
    console.print(f"budget: {task.max_steps} steps, {task.timeout_seconds}s")
    for name, content in sorted(task.metadata.get("initial_files", {}).items()):
        preview = content if len(content) <= 60 else content[:57] + "..."
        console.print(f"  {name}: {preview!r}")


@app.command("run")
def run_benchmark(
    path: str = typer.Argument(..., help="Path to a benchmark suite, e.g. benchmarks/smoke"),
    db: str = typer.Option("arl.db", help="SQLite database path"),
    seed: int = typer.Option(0, help="Base seed for the reference agent"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON"),
    agent_kind: str = typer.Option("reference", "--agent", help="reference | llm"),
    provider: str = typer.Option("anthropic", help="llm only: anthropic | openai-compat"),
    model: str = typer.Option("", help="llm only: model name (required)"),
    base_url: str = typer.Option(
        "http://localhost:11434/v1", help="llm only: openai-compat endpoint (default: Ollama)"
    ),
) -> None:
    """Run every task in a benchmark suite and persist results.

    The default is the scripted reference agent. `--agent llm` drives a real
    model; it needs ANTHROPIC_API_KEY (anthropic) or a reachable endpoint
    (openai-compat). Tasks that hit a transport error are skipped, not
    recorded as agent failures.
    """
    if agent_kind not in ("reference", "llm"):
        console.print(f"[red]Unknown --agent {agent_kind!r}[/red]")
        raise typer.Exit(2)
    llm_agent: Agent | None = None
    if agent_kind == "llm":
        if not model:
            console.print("[red]--agent llm requires --model[/red]")
            raise typer.Exit(2)
        try:
            llm_agent = LLMAgent(_make_client(provider, model, base_url), model)
        except LLMClientError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(2) from exc

    tasks = load_benchmark(path)
    repo = Repository(db)
    rows: list[BenchmarkRow] = []

    for i, task in enumerate(tasks):
        agent = llm_agent or agent_from_task_metadata(task, seed=seed + i)
        run = Run(task_id=task.id, agent_name=agent.name, seed=seed + i)
        try:
            outcome = run_task(task, agent, run)
        except LLMClientError as exc:
            console.print(f"[yellow]skipped {task.id}: {exc}[/yellow]")
            continue
        evaluation = evaluate(task, outcome.task_result)
        diagnosis = diagnose(task, outcome.trajectory, evaluation)

        repo.save_run(run)
        repo.save_events(outcome.trajectory.events)
        repo.save_task_result(outcome.task_result)
        repo.save_evaluation_result(evaluation)
        repo.save_failure_diagnosis(diagnosis)

        rows.append(
            BenchmarkRow(
                task_id=task.id,
                run_id=run.id,
                success=evaluation.success,
                steps=outcome.task_result.steps_taken,
                category=diagnosis.category.value,
            )
        )

    repo.close()

    if tasks and not rows:
        console.print("[red]Every task was skipped; nothing was run.[/red]")
        raise typer.Exit(1)

    if json_output:
        console.print(json.dumps([row.__dict__ for row in rows], indent=2))
        return

    table = Table("Task", "Run ID", "Result", "Steps", "Failure category")
    for row in rows:
        result = "[green]PASS[/green]" if row.success else "[red]FAIL[/red]"
        table.add_row(row.task_id, row.run_id[:8], result, str(row.steps), row.category)
    console.print(table)
    n_success = sum(row.success for row in rows)
    console.print(f"\n{n_success}/{len(rows)} tasks passed")


def _make_client(provider: str, model: str, base_url: str) -> ChatClient:
    if provider == "anthropic":
        return AnthropicClient(model)
    if provider == "openai-compat":
        return OpenAICompatClient(model, base_url=base_url)
    raise LLMClientError(f"unknown provider {provider!r}")
