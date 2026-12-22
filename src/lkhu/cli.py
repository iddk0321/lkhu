"""lkhu CLI entry point (Typer-based). See design doc §9.

Everything that touches memories goes through the daemon, which owns the store. The two commands
that must have the store to themselves (``reembed``, ``reset``) stop the daemon first.
Heavy dependencies (faiss, etc.) are lazily imported inside each command.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NoReturn

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from lkhu import __version__

if TYPE_CHECKING:
    from lkhu.server.client import LkhuClient

app = typer.Typer(
    name="lkhu",
    help="lkhu (Like Human) — an AI memory system that remembers like a human.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _version_callback(value: bool) -> None:
    """Handle the ``--version`` flag and exit immediately."""
    if value:
        console.print(__version__)
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Print the version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """lkhu command-line interface."""


def _fail(message: object) -> NoReturn:
    """Print an error and exit with code 1."""
    console.print(f"[red]✗[/red] {escape(str(message))}")
    raise typer.Exit(code=1)


def _connect(timeout: float = 30.0) -> LkhuClient:
    """Connect to the daemon, launching it if needed. Exits with an explanation if it can't run."""
    from lkhu.server.client import LkhuClient, ensure_daemon_running

    if not ensure_daemon_running():
        _fail("The memory daemon did not start. Run 'lkhu doctor' to see why.")
    return LkhuClient(timeout=timeout)


def _require_daemon_stopped() -> None:
    from lkhu.server.client import stop_daemon

    if not stop_daemon():
        _fail("The running daemon did not stop. Close Claude Code or end 'lkhu daemon' first.")


@app.command(name="init", hidden=True)
@app.command()
def install(
    skip_model: bool = typer.Option(
        False, "--skip-model", help="Don't auto-pull the embedding model"
    ),
) -> None:
    """Set up lkhu: codebook + Claude Desktop MCP + the local embedding model (alias: init).

    Pulls the embedding model via Ollama if it's missing (a one-time ~1.2 GB download), so the
    install finishes end to end. Claude Code itself is added separately as a plugin (shown below).
    """
    from lkhu.core.codebook import CodebookLostError
    from lkhu.platform import setup
    from lkhu.platform.ollama import configured_embedder, ollama_available

    console.print("[bold]Starting lkhu installation...[/bold]")
    try:
        result = setup.install()
    except (CodebookLostError, ValueError) as e:
        _fail(e)
    console.print(f"  Data directory: {result['data_dir']}")
    if result["codebook_created"]:
        codebook_state = "generated (triple backup)"
    elif result["codebook_restored"]:
        codebook_state = "restored from backup"
    else:
        codebook_state = "preserved"
    console.print(f"  [green]✓[/green] codebook {codebook_state}")
    console.print("  [green]✓[/green] Claude Desktop MCP registered")

    # Bootstrap the local embedding model so the user doesn't hit a "model missing" wall later.
    emb = configured_embedder()
    if not ollama_available():
        console.print(
            "  [yellow]![/yellow] Ollama not detected — install it from https://ollama.com, "
            f"then re-run 'lkhu install' (or 'ollama pull {emb.model}')"
        )
    elif emb.has_model():
        console.print(f"  [green]✓[/green] Ollama + {emb.model} available")
    elif skip_model:
        console.print(
            f"  [yellow]![/yellow] {emb.model} not pulled (--skip-model) — "
            f"run 'ollama pull {emb.model}' before first use"
        )
    else:
        try:
            with console.status(f"  Pulling {emb.model} (~1.2 GB, one time)…", spinner="dots"):
                emb.ensure_model()
            console.print(f"  [green]✓[/green] {emb.model} pulled")
        except Exception as e:  # noqa: BLE001
            console.print(
                f"  [yellow]![/yellow] Could not pull {emb.model} ({e}). "
                f"Run 'ollama pull {emb.model}' manually."
            )

    console.print(
        Panel.fit(
            "Desktop installation complete!\n\n"
            "[bold]Add lkhu to Claude Code as a plugin:[/bold]\n"
            "  claude plugin marketplace add iddk0321/lkhu\n"
            "  claude plugin install lkhu@lkhu\n"
            "  → restart Claude Code, then verify with 'lkhu doctor'",
            border_style="green",
        )
    )


@app.command()
def serve() -> None:
    """Run the MCP server (invoked automatically by Claude Code)."""
    from lkhu.server.mcp import run

    run()


@app.command()
def status() -> None:
    """Show system status and statistics."""
    s = _connect().status()

    table = Table(title="lkhu status", show_header=False)
    table.add_row("Total memories", str(s["total_memories"]))
    table.add_row("Archived", str(s["archived"]))
    table.add_row("Kind distribution", str(s["kinds"]))
    table.add_row("Avg/max strength", f"{s['strength_avg']} / {s['strength_max']}")
    table.add_row("codebook key count", str(s["codebook_keys"]))
    table.add_row("Dimension", str(s["dim"]))
    table.add_row("Decoder tier", str(s["decoder"]))
    console.print(table)


@app.command()
def remember(
    content: str,
    kind: str = typer.Option("fact", help="Memory kind (fact/decision, etc.)"),
) -> None:
    """Store a memory explicitly (directly from the CLI)."""
    mem = _connect().remember(content, kind=kind)
    console.print(f"[green]✓[/green] Stored (id={mem['id'][:8]}…): {escape(content)}")


@app.command()
def forget(
    query: str,
    confirm: bool = typer.Option(False, "--confirm", help="Confirm archiving."),
) -> None:
    """Archive memories matching the query (audit is preserved)."""
    res = _connect().forget(query, confirm=confirm)
    for match in res["matches"]:
        console.print(f"  • [dim]{match['similarity']}[/dim] {escape(match['text'])}")
    if not res["matches"]:
        console.print("[yellow]•[/yellow] No memory matches closely enough.")
    elif not confirm:
        console.print("[yellow]•[/yellow] Add --confirm to archive these.")
    else:
        console.print(f"[green]✓[/green] Archived {res['archived']} memories.")


@app.command()
def recall(query: str, k: int = typer.Option(5, help="Number of memories to retrieve")) -> None:
    """Search memories directly from the CLI (for debugging)."""
    result = _connect().recall(query, k=k)
    body = escape(result["text"]) or "[dim](no relevant memories)[/dim]"
    console.print(Panel(body, title=f"recall (tier {result['tier']})"))
    for src in result["sources"]:
        console.print(f"  • [dim]{src['strength']}[/dim] {escape(src['audit_text'])}")


@app.command()
def doctor() -> None:
    """Diagnose the environment: Ollama / store / MCP / hooks / daemon."""
    from lkhu.core.codebook import CodebookLostError
    from lkhu.core.engine import LkhuEngine, ModelMismatchError
    from lkhu.platform import claude_code, claude_hooks, mcp_config
    from lkhu.platform.ollama import configured_embedder
    from lkhu.platform.paths import LkhuPaths
    from lkhu.server.client import LkhuClient

    paths = LkhuPaths()
    table = Table(title="lkhu doctor")
    table.add_column("Item")
    table.add_column("Status")
    advice: list[str] = []

    def mark(ok: bool, yes: str = "OK", no: str = "missing") -> str:
        return f"[green]{yes}[/green]" if ok else f"[red]{no}[/red]"

    emb = configured_embedder()
    ollama_ok = emb.is_available()
    table.add_row(f"Ollama ({emb.model})", mark(ollama_ok))
    if not ollama_ok:
        advice.append(f"Start Ollama and run 'ollama pull {emb.model}'.")

    daemon_ok = LkhuClient().health()
    if daemon_ok and not LkhuClient().is_current():
        advice.append(
            "The running daemon is from an older lkhu and has no stop command. End the "
            "'lkhu daemon' process (or restart the computer) once."
        )
    if daemon_ok:
        table.add_row("Store", mark(True))  # the daemon verified it when it opened it
    else:
        try:
            LkhuEngine.open(emb).close()
            table.add_row("Store", mark(True))
        except FileNotFoundError:
            table.add_row("Store", "[yellow]uninitialized (run lkhu install)[/yellow]")
        except ModelMismatchError as e:
            table.add_row("Store", "[red]made with another embedding model[/red]")
            advice.append(str(e))
        except CodebookLostError as e:
            table.add_row("Store", "[red]codebook lost[/red]")
            advice.append(str(e))
        except ValueError as e:
            table.add_row("Store", "[red]unusable[/red]")
            advice.append(str(e))
    table.add_row("Daemon", mark(True, "running") if daemon_ok else "stopped (starts on demand)")

    plugin = claude_hooks.plugin_enabled()
    hooks = claude_hooks.hooks_installed()
    table.add_row("Claude Code plugin", mark(plugin, "enabled", "not enabled"))
    if not plugin:
        # Without the plugin, a manual registration of both parts does the same job.
        table.add_row("  Auto-memory hooks", mark(hooks, "installed", "not installed"))
        table.add_row(
            "  Claude Code MCP", mark(claude_code.is_registered(), "registered", "unregistered")
        )
    if plugin and hooks:
        advice.append(
            "Hooks are installed twice (plugin and settings.json), so every prompt is processed "
            "twice. Run 'lkhu uninstall-hooks'."
        )
    table.add_row(
        "Claude Desktop MCP", mark(mcp_config.is_registered(), "registered", "unregistered")
    )
    table.add_row("Data directory", str(paths.data_dir))
    console.print(table)
    for line in advice:
        console.print(f"[yellow]![/yellow] {escape(line)}")


@app.command()
def export(
    out: str = typer.Option("lkhu_export.jsonl", help="Output file path"),
) -> None:
    """Export audit data as JSONL."""
    res = _connect(timeout=300).export(out)
    console.print(f"[green]✓[/green] Exported {res['exported']} records to {out}.")


@app.command(name="import")
def import_(file: str) -> None:
    """Import audit JSONL from another machine and reconstruct memories."""
    import json
    from pathlib import Path

    lines = Path(file).read_text("utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    count = _connect(timeout=300).import_records(records)
    console.print(f"[green]✓[/green] Imported {count} memories.")


@app.command()
def backup() -> None:
    """Take a snapshot of the store now (the daemon also takes one every day)."""
    from lkhu.core.backup import BackupManager
    from lkhu.platform.paths import LkhuPaths

    paths = LkhuPaths()
    if not paths.codebook_path.exists():
        _fail("Nothing to back up yet. Run 'lkhu install' first.")
    # Named "manual" so that the daily rotation never removes it.
    dest = BackupManager(paths).snapshot("manual")
    console.print(f"[green]✓[/green] Backup complete: {dest}")


@app.command()
def uninstall() -> None:
    """Remove Claude Desktop MCP + legacy integration (data is preserved).

    Remove the Claude Code plugin with 'claude plugin uninstall lkhu@lkhu'.
    """
    from lkhu.platform import setup

    try:
        result = setup.uninstall()
    except ValueError as e:
        _fail(e)
    console.print("[green]✓[/green] Removed lkhu integration (data and codebook preserved).")
    console.print(f"  Desktop MCP: {'removed' if result['desktop_mcp'] else 'none'}")
    console.print(
        "  [dim]Remove the Claude Code plugin with 'claude plugin uninstall lkhu@lkhu'[/dim]"
    )


@app.command()
def reset(
    confirm: bool = typer.Option(False, "--confirm", help="Confirm deletion of all data."),
) -> None:
    """Delete all memories (dangerous, requires --confirm). Snapshots in backups/ are kept."""
    from lkhu.platform.paths import LkhuPaths

    if not confirm:
        console.print(
            "[red]Danger:[/red] all memories and the codebook will be deleted. Add --confirm."
        )
        raise typer.Exit(code=1)

    import shutil

    _require_daemon_stopped()
    paths = LkhuPaths()
    for target in (paths.db_path, paths.short_term_path, paths.lifecycle_state_path):
        target.unlink(missing_ok=True)
    for path in (paths.codebook_path, paths.codebook_backup_path):
        path.unlink(missing_ok=True)
        path.with_name(path.name + ".meta.json").unlink(missing_ok=True)
    for directory in (paths.audit_dir, paths.logs_dir):
        shutil.rmtree(directory, ignore_errors=True)
    console.print("[green]✓[/green] All memories deleted.")
    console.print(
        f"  [dim]Snapshots in {paths.backups_dir} still hold old memories. "
        "Delete that folder too if you want them gone.[/dim]"
    )


@app.command()
def dashboard(
    no_open: bool = typer.Option(False, "--no-open", help="Do not auto-open the browser"),
) -> None:
    """Open the web dashboard (visualizes stored memories, strength, and lifecycle)."""
    import webbrowser

    from lkhu.server.client import daemon_url

    _connect()
    url = daemon_url() + "/"
    console.print(f"[green]✓[/green] Dashboard: [bold]{url}[/bold]  (stays up without Ctrl+C)")
    if not no_open:
        webbrowser.open(url)


@app.command(name="eval")
def eval_(
    k: int = typer.Option(5, help="Top-k for recall metrics"),
    offline: bool = typer.Option(
        False, "--offline", help="Skip embedding-dependent metrics (filter only, no Ollama)"
    ),
    model: str = typer.Option(
        "",
        "--model",
        help="Ollama embedding model to benchmark; dimension auto-detected",
    ),
    out: str = typer.Option("", "--out", help="Write the scorecard JSON to this path"),
) -> None:
    """Score recall quality / noise / multilingual / save-filter on a fixed gold corpus.

    Runs in a throwaway data directory — production memories are never touched. This is the
    objective signal for iterating on usefulness: higher hit@k and lower noise_rate are better.
    Pass --model to compare a different embedder (the eval builds its own codebook at the
    model's dimension, so it never affects your stored memories).
    """
    import json as _json

    from lkhu.core.encoder import Embedder, HashingEmbedder
    from lkhu.eval import run_eval

    embedder: Embedder
    if offline:
        embedder = HashingEmbedder(dim=1024)
    else:
        from lkhu.platform.ollama import OllamaEmbedder, configured_embedder

        if model:
            probe = OllamaEmbedder(model=model, dim=1)
            embedder = OllamaEmbedder(model=model, dim=probe.detect_dim())
            console.print(f"[dim]model={model} dim={embedder.dim}[/dim]")
        else:
            embedder = configured_embedder()

    console.print("[dim]Running eval over the gold corpus (isolated data dir)…[/dim]")
    card = run_eval(embedder, k=k, offline=offline)

    table = Table(title=f"lkhu eval — {card.mode} (k={card.k})", show_header=True)
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_column("Good when", justify="right")
    table.add_row("save filter — signal kept", f"{card.filter['signal_kept_rate']:.0%}", "→ 100%")
    table.add_row(
        "save filter — hard noise dropped",
        f"{card.filter['hard_noise_dropped_rate']:.0%}",
        "→ 100%",
    )
    if not offline:
        cold, warm = card.recall_cold, card.recall
        table.add_row(
            "recall — hit@k (cold → warm)",
            f"{cold['hit_at_k']:.0%} → {warm['hit_at_k']:.0%}",
            "→ 100%",
        )
        table.add_row(
            "recall — noise rate (cold → warm)",
            f"{cold['noise_rate']:.2f} → {warm['noise_rate']:.2f}",
            "→ 0",
        )
        table.add_row(
            "recall — cross-lingual hit@k (warm)",
            f"{warm['cross_lingual_hit_at_k']:.0%}",
            "→ 100%",
        )
        table.add_row(
            "Hebbian — noise saturated (ungated)",
            f"{card.hebbian_baseline['noise_saturated']:.0f}",
            "lower",
        )
        table.add_row(
            "Hebbian — noise saturated (gated)",
            f"{card.hebbian_gated['noise_saturated']:.0f}",
            "→ 0",
        )
    console.print(table)

    if out:
        from pathlib import Path as _Path

        _Path(out).write_text(_json.dumps(card.to_dict(), ensure_ascii=False, indent=2), "utf-8")
        console.print(f"[green]✓[/green] Scorecard written to {out}")


@app.command()
def reembed(
    yes: bool = typer.Option(False, "--yes", help="Proceed without the confirmation prompt"),
) -> None:
    """Rebuild all memory vectors with the configured embedding model (after switching models).

    Vectors saved with a different model live in a different space, so recall breaks until they
    are re-encoded. This preserves your memories' text, strength, and metadata. The daemon is
    stopped first and starts again by itself the next time it is needed.
    """
    from lkhu.core.codebook import CodebookLostError
    from lkhu.core.engine import LkhuEngine
    from lkhu.platform.ollama import configured_embedder

    embedder = configured_embedder()
    if not yes:
        console.print(
            f"[yellow]•[/yellow] This re-encodes every memory with '{embedder.model}'. "
            "Re-run with --yes to proceed."
        )
        return
    if not embedder.is_available():
        _fail(f"Can't embed with '{embedder.model}'. Run 'ollama pull {embedder.model}' first.")
    _require_daemon_stopped()
    try:
        engine = LkhuEngine.open(embedder, allow_model_change=True)
    except (FileNotFoundError, CodebookLostError, ValueError) as e:
        _fail(e)
    try:
        count = engine.reembed()
    finally:
        engine.close()
    console.print(f"[green]✓[/green] Re-embedded {count} memories with '{embedder.model}'.")


@app.command()
def daemon() -> None:
    """Run the memory daemon (a resident service shared by hooks, MCP, and CLI)."""
    from lkhu.server.daemon import run_daemon

    run_daemon()


@app.command()
def stop() -> None:
    """Stop the memory daemon (it starts again by itself when needed)."""
    _require_daemon_stopped()
    console.print("[green]✓[/green] Daemon stopped.")


@app.command()
def hook(event: str) -> None:
    """Handle a Claude Code hook event (stdin JSON → stdout JSON). Internal, always exits safely."""
    import json
    import sys

    from lkhu.server import hooks as hookmod
    from lkhu.server.client import LkhuClient, ensure_daemon_running

    try:
        raw = sys.stdin.read()
        data = json.loads(raw) if raw.strip() else {}
    except Exception:  # noqa: BLE001
        data = {}

    out = hookmod.PASS
    try:
        if ensure_daemon_running():
            out = hookmod.dispatch(event, data, LkhuClient())
    except Exception:  # noqa: BLE001 — so a memory-system error never blocks the user's work
        out = hookmod.PASS

    sys.stdout.write(json.dumps(out, ensure_ascii=False))


@app.command(name="install-hooks")
def install_hooks_cmd() -> None:
    """Register auto recall/save hooks in Claude Code."""
    from lkhu.platform import claude_hooks

    path = claude_hooks.install_hooks()
    console.print(f"[green]✓[/green] Claude Code hooks registered: {path}")
    console.print("  New claude sessions auto-recall at start and auto-save mid-conversation.")


@app.command(name="uninstall-hooks")
def uninstall_hooks_cmd() -> None:
    """Remove the Claude Code auto recall/save hooks."""
    from lkhu.platform import claude_hooks

    claude_hooks.uninstall_hooks()
    console.print("[green]✓[/green] Removed lkhu hooks (other hooks and data preserved).")


if __name__ == "__main__":  # pragma: no cover
    app()
