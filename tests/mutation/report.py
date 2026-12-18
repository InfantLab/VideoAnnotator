"""The weekly mutation report (spec 032 FR-020/021, contracts/mutation.md).

    uv run python tests/mutation/report.py --group provenance [--output FILE] [--no-run]

Runs mutmut on one group's modules (`[tool.mutmut]` in pyproject.toml lists
every group's files and tests), then writes a Markdown report: per module, the
mutants, how many the tests caught and how many survived; then each survivor
not recorded as harmless in `tests/mutation/harmless.toml`, with its file,
line, the line's text and the change. `--no-run` reports on the last run.

The report never fails: a survivor is something to read, not a broken build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HARMLESS = Path(__file__).with_name("harmless.toml")
PACKAGE = "src/videoannotator"

GROUPS: dict[str, list[str]] = {
    "provenance": ["provenance.py"],
    "exporters": ["exporters/"],
    "jobpath": [
        "api/background_tasks.py",
        "worker/job_processor.py",
        "storage/sqlite_backend.py",
        "batch/batch_orchestrator.py",
    ],
}

# mutmut's exit codes (mutmut/stats.py), as the report counts them.
CAUGHT = {1, 3, 37}
SURVIVED = {0}
NO_TESTS = {5, 33}


@dataclass
class Survivor:
    name: str
    file: str
    line: int | None
    before: str
    after: str

    @property
    def line_sha(self) -> str:
        return line_sha(self.before)


def line_sha(text: str) -> str:
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()


def modules(group: str) -> list[str]:
    """The group's module names, e.g. videoannotator.exporters.table."""
    out = []
    for entry in GROUPS[group]:
        path = ROOT / PACKAGE / entry
        files = sorted(path.rglob("*.py")) if path.is_dir() else [path]
        for file in files:
            rel = file.relative_to(ROOT / "src").with_suffix("")
            out.append(".".join(rel.parts))
    return out


def module_file(module: str) -> str:
    return "src/" + module.replace(".", "/") + ".py"


def run_mutmut(group: str) -> int:
    names = [f"{m}.*" for m in modules(group)]
    return subprocess.call(["mutmut", "run", *names], cwd=ROOT)


def meta(module: str) -> dict:
    path = ROOT / "mutants" / (module_file(module) + ".meta")
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def diff_for(name: str) -> str:
    result = subprocess.run(
        ["mutmut", "show", name], cwd=ROOT, capture_output=True, text=True
    )
    return result.stdout


def survivor(name: str, module: str, span: list[int] | None) -> Survivor:
    diff = diff_for(name)
    removed = [
        line[1:] for line in diff.splitlines()
        if line.startswith("-") and not line.startswith("---")
    ]  # fmt: skip
    added = [
        line[1:] for line in diff.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    ]  # fmt: skip
    before = removed[0] if removed else ""
    after = added[0] if added else ""
    file = module_file(module)
    line = None
    source = (ROOT / file).read_text(encoding="utf-8").splitlines()
    if span and 0 < span[0] <= len(source):
        # The span is where the change starts; the line's text is what a
        # harmless entry keys on.
        line = span[0]
        before = source[line - 1]
    return Survivor(name, file, line, before.strip(), after.strip())


def load_harmless() -> list[dict[str, str]]:
    if not HARMLESS.exists():
        return []
    entries = tomllib.loads(HARMLESS.read_text(encoding="utf-8")).get("harmless", [])
    for entry in entries:
        missing = {"file", "line_sha", "mutation", "reason"} - set(entry)
        if missing or not str(entry.get("reason", "")).strip():
            raise SystemExit(
                f"harmless.toml: {entry} needs file, line_sha, mutation, reason"
            )
    return entries


def is_harmless(s: Survivor, entries: list[dict[str, str]]) -> bool:
    return any(
        e["file"] == s.file and e["line_sha"] == s.line_sha and e["mutation"] == s.after
        for e in entries
    )


def stale(entries: list[dict[str, str]]) -> list[dict[str, str]]:
    """Entries whose line no longer exists: they stop applying."""
    out = []
    for e in entries:
        path = ROOT / e["file"]
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        if not any(line_sha(text) == e["line_sha"] for text in lines):
            out.append(e)
    return out


def _cell(text: str) -> str:
    return "`" + text.replace("|", "\\|").replace("`", "'") + "`" if text else ""


def report(group: str) -> str:
    harmless = load_harmless()
    rows = []
    shown: list[Survivor] = []
    hidden = 0
    for module in modules(group):
        data = meta(module)
        codes = dict(data.get("exit_code_by_key", {}))
        spans = data.get("source_span_by_key", {})
        if not codes:
            continue
        counts = Counter(
            "caught" if c in CAUGHT
            else "survived" if c in SURVIVED
            else "no tests" if c in NO_TESTS
            else "other"
            for c in codes.values()
        )  # fmt: skip
        tested = counts["caught"] + counts["survived"]
        share = f"{100 * counts['caught'] / tested:.0f}%" if tested else "–"
        rows.append(
            f"| `{module_file(module)}` | {len(codes)} | {counts['caught']} "
            f"| {counts['survived']} | {counts['no tests']} | {share} |"
        )
        for name, code in sorted(codes.items()):
            if code in SURVIVED:
                s = survivor(name, module, spans.get(name))
                if is_harmless(s, harmless):
                    hidden += 1
                else:
                    shown.append(s)

    out = [f"# Mutation report: {group}", ""]
    if not rows:
        out += ["No results: mutmut didn't run, or found nothing to mutate.", ""]
        return "\n".join(out)
    out += [
        "| Module | Mutants | Caught | Survived | No tests reach it | Caught of tested |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        f"## Survivors ({len(shown)}; {hidden} recorded as harmless)",
        "",
    ]
    if shown:
        out += ["| File | Line | Was | Became | Mutant |", "|---|---:|---|---|---|"]
        for s in shown:
            out.append(
                f"| `{s.file}` | {s.line or '?'} | {_cell(s.before)} "
                f"| {_cell(s.after)} | `{s.name}` |"
            )
        out += [
            "",
            "Each is a change the tests didn't notice. Add a test that would, or, if the "
            "change can't matter, record it in `tests/mutation/harmless.toml` with the "
            "reason. `uv run mutmut show <mutant>` shows the change in full.",
            "",
        ]
    gone = stale(harmless)
    if gone:
        out += ["## Harmless entries that no longer apply (their line changed)", ""]
        out += [f"- `{e['file']}`: {e['mutation']} ({e['reason']})" for e in gone]
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--group", required=True, choices=sorted(GROUPS))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.no_run:
        run_mutmut(args.group)
    text = report(args.group)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
