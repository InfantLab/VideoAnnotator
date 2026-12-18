"""CLI parity (spec 032 FR-013): what the viewer does, a script can do too.

`cli_parity.yaml` lists the viewer's actions, each with a command that prints
JSON or a reviewed reason it has none (contracts/cli-parity.md).
"""

import re
from pathlib import Path

import click
import pytest
import yaml
from typer.main import get_command

from videoannotator.cli import app as cli_app

ROOT = Path(__file__).resolve().parents[2]
ENTRIES = yaml.safe_load(
    (Path(__file__).parent / "cli_parity.yaml").read_text(encoding="utf-8")
)
CLIENT = ROOT / "viewer" / "src" / "api" / "client.ts"


def _path(route: str) -> str:
    """The path of "METHOD /path", each {name} as {}."""
    path = route.split()[-1]
    return re.sub(r"\{[^}]*\}", "{}", path).rstrip("/") or "/"


def _client_paths() -> set[str]:
    """Every API path the viewer's client calls, `${...}` as {}."""
    source = CLIENT.read_text(encoding="utf-8")

    def norm(path: str) -> str:
        path = re.sub(r"\$\{[^}]*\?[^}]*\}", "", path)  # ${x ? '?a=b' : ''}
        path = re.sub(r"\$\{[^}]*$", "", path)  # cut at a quote inside ${...}
        path = re.sub(r"\$\{[^}]*\}", "{}", path).split("?")[0]
        path = re.sub(r"(?<=[^/])\{\}$", "", path)  # ${suffix}
        return path.rstrip("/") or "/"

    literals = re.findall(r"[`'\"](/(?:api/v1/|health)[^`'\"]*)[`'\"]", source)
    literals += re.findall(r"\$\{this\.baseURL\}(/[^`]*)`", source)
    return {norm(p) for p in literals}


def _command(words: str) -> click.Command | None:
    command: click.Command | None = get_command(cli_app)
    for word in words.split()[1:]:
        subcommands = getattr(command, "commands", None)
        command = subcommands.get(word) if subcommands else None
        if command is None:
            return None
    return command


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda e: e["action"])
def test_each_action_has_a_command_or_a_reason(entry):
    assert entry.get("page"), "say which page the action is on"
    has_command, has_gap = bool(entry.get("command")), "gap" in entry
    assert has_command != has_gap, "give exactly one of command and gap"
    if has_gap:
        assert str(entry["gap"]).strip(), "a gap needs its reason"


@pytest.mark.parametrize(
    "words", sorted({e["command"] for e in ENTRIES if e.get("command")})
)
def test_each_command_exists_and_prints_json(words):
    command = _command(words)
    assert command is not None, f"`{words}` is not a command"
    options = {o for p in command.params for o in getattr(p, "opts", [])}
    assert "--json" in options, f"`{words}` has no --json"


def test_every_route_the_viewer_calls_is_under_an_action():
    listed = {_path(r) for e in ENTRIES for r in e.get("routes", [])}
    missing = sorted(_client_paths() - listed)
    assert not missing, (
        "the viewer calls these, but no action in cli_parity.yaml lists them: "
        f"{missing}"
    )


def test_every_listed_route_is_one_the_server_has():
    from videoannotator.api.main import app

    served = {
        (method.upper(), _path(path))
        for path, operations in app.openapi()["paths"].items()
        for method in operations
    }

    def matching(path: str) -> set[tuple[str, str]]:
        # A listed {name} is any one segment: {kind} is table, elan or methods.
        pattern = re.compile(
            "^" + re.escape(path).replace(re.escape("{}"), "[^/]+") + "$"
        )
        return {(m, p) for m, p in served if pattern.match(p)}

    wrong = []
    for entry in ENTRIES:
        for route in entry.get("routes", []):
            method, path = route.split()[0], _path(route)
            found = matching(path)
            if not any(m == method for m, _ in found):
                hint = "another method" if found else "no such path"
                wrong.append(f"{route} ({hint})")
    assert not wrong, f"cli_parity.yaml lists routes the server lacks: {wrong}"
