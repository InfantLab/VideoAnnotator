"""The mutation report counts, hides what's recorded harmless, and flags stale entries."""

import json

import pytest

from tests.mutation import report


@pytest.fixture
def repo(tmp_path, monkeypatch):
    source = tmp_path / "src/videoannotator/thing.py"
    source.parent.mkdir(parents=True)
    source.write_text('def f(x):\n    return x.read_text(encoding="utf-8")\n')
    meta = tmp_path / "mutants/src/videoannotator/thing.py.meta"
    meta.parent.mkdir(parents=True)
    meta.write_text(
        json.dumps(
            {
                "exit_code_by_key": {
                    "videoannotator.thing.x_f__mutmut_1": 1,
                    "videoannotator.thing.x_f__mutmut_2": 0,
                    "videoannotator.thing.x_f__mutmut_3": 0,
                    "videoannotator.thing.x_f__mutmut_4": 33,
                },
                "source_span_by_key": {
                    f"videoannotator.thing.x_f__mutmut_{i}": [2, 4, 2, 40]
                    for i in range(1, 5)
                },
            }
        )
    )
    changes = {
        "videoannotator.thing.x_f__mutmut_2": 'return x.read_text(encoding="UTF-8")',
        "videoannotator.thing.x_f__mutmut_3": "return None",
    }
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(report, "GROUPS", {"g": ["thing.py"]})
    monkeypatch.setattr(
        report,
        "diff_for",
        lambda name: f"--- a\n+++ b\n-    old\n+    {changes[name]}\n",
    )
    monkeypatch.setattr(report, "HARMLESS", tmp_path / "harmless.toml")
    return tmp_path


def _harmless(repo, line, mutation, reason="codec names ignore case"):
    (repo / "harmless.toml").write_text(
        "[[harmless]]\n"
        'file = "src/videoannotator/thing.py"\n'
        f'line_sha = "{report.line_sha(line)}"\n'
        f"mutation = {json.dumps(mutation)}\n"
        f'reason = "{reason}"\n'
    )


def test_counts_and_lists_survivors(repo):
    text = report.report("g")
    assert "| `src/videoannotator/thing.py` | 4 | 1 | 2 | 1 | 33% |" in text
    assert "## Survivors (2; 0 recorded as harmless)" in text
    assert "| `src/videoannotator/thing.py` | 2 | " in text
    assert "`return None`" in text


def test_a_harmless_survivor_is_not_listed(repo):
    _harmless(
        repo,
        'return x.read_text(encoding="utf-8")',
        'return x.read_text(encoding="UTF-8")',
    )
    text = report.report("g")
    assert "## Survivors (1; 1 recorded as harmless)" in text
    assert "UTF-8" not in text


def test_an_entry_stops_applying_when_its_line_changes(repo):
    _harmless(repo, "return x.read_bytes()", "return None")
    text = report.report("g")
    assert "## Survivors (2; 0 recorded as harmless)" in text
    assert "no longer apply" in text


def test_an_entry_needs_a_reason(repo):
    _harmless(repo, "x", "y", reason="")
    with pytest.raises(SystemExit):
        report.report("g")
