"""Command-line interface: ``linkeval run|validate|list-plugins|schema|gui``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from . import __version__
from .config import expand, load
from .core import registry

app = typer.Typer(add_completion=False, help="Wireless link performance evaluation.")


@app.command()
def run(
    scenario: Annotated[Path, typer.Argument(exists=True, help="scenario YAML/JSON")],
    out: Annotated[Path | None, typer.Option(help="output directory")] = None,
    workers: Annotated[int | None, typer.Option(help="parallel worker processes")] = None,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="ignore the result cache")] = False,
    strict: Annotated[
        bool, typer.Option(help="exit with code 2 on cross-validation alerts")
    ] = False,
) -> None:
    """Evaluate a scenario with all enabled engines and cross-validate them."""
    from .io import save
    from .runner import run as run_scenario

    scn = load(scenario)
    rs = run_scenario(scn, workers=workers, use_cache=not no_cache)
    path = save(rs, out)
    typer.echo(f"{len(rs.table)} results, {len(rs.checks)} checks, {rs.n_alerts} alerts -> {path}")
    if rs.n_alerts and (strict or scn.validation.strict):
        raise typer.Exit(code=2)


@app.command()
def validate(scenario: Annotated[Path, typer.Argument(exists=True)]) -> None:
    """Validate a scenario file and print the number of sweep points."""
    scn = load(scenario)
    typer.echo(f"OK: {scn.meta.name}, {len(expand(scn))} sweep points, {len(scn.metrics)} metrics")


@app.command("list-plugins")
def list_plugins() -> None:
    """List registered channels, modulations and metrics with their references."""
    for info in registry.all_plugins():
        refs = "; ".join(info.references)
        typer.echo(f"{info.kind:<11} {info.name:<18} v{info.version}  {refs}")


@app.command()
def gui(
    port: Annotated[int, typer.Option(help="port of the local web server")] = 8501,
    no_browser: Annotated[
        bool, typer.Option("--no-browser", help="do not open a browser tab")
    ] = False,
) -> None:
    """Open the graphical interface (needs the ``gui`` extra: pip install "linkeval[gui]")."""
    import subprocess
    import sys
    from importlib.util import find_spec

    if find_spec("streamlit") is None:
        typer.echo('The GUI needs Streamlit: pip install "linkeval[gui]"', err=True)
        raise typer.Exit(code=1)
    app_path = Path(__file__).with_name("gui") / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(port)]
    cmd += ["--server.address", "localhost", "--browser.gatherUsageStats", "false"]
    cmd += ["--client.toolbarMode", "minimal"]
    if no_browser:
        cmd += ["--server.headless", "true"]
    raise typer.Exit(code=subprocess.call(cmd))


@app.command()
def schema() -> None:
    """Print the JSON schema of a scenario (used by editors and the future GUI)."""
    from .config.schema import Scenario

    typer.echo(json.dumps(Scenario.model_json_schema(), indent=2))


@app.command()
def version() -> None:
    typer.echo(__version__)


if __name__ == "__main__":  # pragma: no cover
    app()
