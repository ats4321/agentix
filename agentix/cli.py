"""Typer CLI for agentix."""
import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from .agent import Agent
from .llm import list_models
from .memory import LongTermMemory

app = typer.Typer(help="agentix — a local AI agent with tools and persistent memory, powered by Ollama.")
memory_app = typer.Typer(help="Manage long-term memory.")
app.add_typer(memory_app, name="memory")
console = Console()


class Display:
    """Colored streaming display + a spinner during tool execution."""

    def __init__(self):
        self.progress: Progress | None = None

    def __call__(self, kind: str, data) -> None:
        if kind == "thought":
            if data:
                console.print(f"[dim]\U0001f4ad {data}[/dim]")
        elif kind == "action":
            console.print(f"[yellow]\U0001f527 {data['tool']}({data['args']})[/yellow]")
            self.progress = Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
                transient=True,
            )
            self.progress.start()
            self.progress.add_task(f"Running {data['tool']}...", total=None)
        elif kind == "observation":
            self._stop()
            text = data if len(data) < 1500 else data[:1500] + "\n...[truncated]"
            console.print(f"[blue]\U0001f4e5 {text}[/blue]")
        elif kind == "final":
            self._stop()
            console.print(f"[green]✅ {data}[/green]")
        elif kind == "raw":
            self._stop()
            console.print(f"[red]Malformed LLM output (raw):[/red]\n{data}")

    def _stop(self) -> None:
        if self.progress:
            self.progress.stop()
            self.progress = None


@app.command()
def run(
    task: str,
    context_window: int = typer.Option(20, "--context-window", help="Short-term memory size."),
    model: str = typer.Option(None, "--model", help="Ollama model (auto-detected if omitted)."),
):
    """Run a one-shot task and optionally save the session to long-term memory."""
    agent = Agent(model=model, context_window=context_window, verbose_cb=Display())
    console.print(f"[dim]Using model: {agent.model}[/dim]")
    agent.run(task)
    if typer.confirm("\nSave this session to long-term memory?", default=False):
        with console.status("Extracting memories..."):
            summary = agent.extract_and_store_memories()
        console.print(f"[dim]Saved:\n{summary}[/dim]")


@app.command()
def chat(
    context_window: int = typer.Option(20, "--context-window"),
    model: str = typer.Option(None, "--model"),
):
    """Interactive REPL. Each message starts a new ReAct cycle (shared memory)."""
    agent = Agent(model=model, context_window=context_window, verbose_cb=Display())
    console.print(f"[bold]agentix chat[/bold] (model: {agent.model}) — type 'exit' to quit.")
    while True:
        try:
            user = console.input("[bold cyan]you> [/bold cyan]")
        except (EOFError, KeyboardInterrupt):
            break
        if user.strip().lower() in {"exit", "quit"}:
            break
        if not user.strip():
            continue
        agent.run(user)
    console.print("\n[dim]Goodbye.[/dim]")


@memory_app.command("list")
def memory_list():
    """Show stored long-term memories."""
    rows = LongTermMemory().list_all()
    if not rows:
        console.print("[dim]No memories stored.[/dim]")
        return
    table = Table("ID", "Created", "Content")
    for id_, content, created in rows:
        table.add_row(str(id_), str(created), content.replace("\n", " ")[:100])
    console.print(table)


@memory_app.command("clear")
def memory_clear():
    """Clear all long-term memory."""
    if typer.confirm("Clear ALL long-term memories?", default=False):
        LongTermMemory().clear()
        console.print("[green]Cleared.[/green]")


@app.command()
def models():
    """List available Ollama models."""
    available = list_models()
    if not available:
        console.print("[red]No Ollama models found. Is Ollama running?[/red]")
        return
    table = Table("Available Ollama Models")
    for m in available:
        table.add_row(m)
    console.print(table)


def main():
    app()


if __name__ == "__main__":
    main()
