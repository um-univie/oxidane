"""Runs every Python block of COOKBOOK.md, docs/*.md and the agent files
(AGENTS.md, llms.txt, docs/agents/python-idioms.md), each in a fresh namespace."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[1]
# Agent-facing files at the repository root; absent when testing an sdist.
AGENT_PAGES = [REPOSITORY / "AGENTS.md", REPOSITORY / "llms.txt",
               REPOSITORY / "docs" / "agents" / "python-idioms.md"]
PAGES = [ROOT / "COOKBOOK.md", *sorted((ROOT / "docs").glob("*.md")),
         *(page for page in AGENT_PAGES if page.exists())]
BLOCKS = [
    (page.name, block)
    for page in PAGES
    for block in re.findall(r"```python\n(.*?)```", page.read_text(encoding="utf-8"), re.S)
]


def test_cookbook_has_recipes():
    assert len(BLOCKS) >= 10


@pytest.mark.parametrize("number", range(len(BLOCKS)), ids=lambda n: f"{BLOCKS[n][0]}-{n + 1}")
def test_cookbook_block(number):
    page, block = BLOCKS[number]
    exec(compile(block, f"{page} block {number + 1}", "exec"), {})


@pytest.mark.skipif(not (REPOSITORY / "scripts" / "agent_docs.py").exists(), reason="not a repository checkout")
def test_agent_files_are_up_to_date():
    import subprocess
    import sys

    result = subprocess.run([sys.executable, str(REPOSITORY / "scripts" / "agent_docs.py"), "--check"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
