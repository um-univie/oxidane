"""Runs every Python block of COOKBOOK.md and docs/*.md, each in a fresh namespace."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "COOKBOOK.md", *sorted((ROOT / "docs").glob("*.md"))]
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
