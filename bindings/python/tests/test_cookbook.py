"""Runs every Python block of COOKBOOK.md, each in a fresh namespace."""

import re
from pathlib import Path

import pytest

COOKBOOK = Path(__file__).resolve().parents[1] / "COOKBOOK.md"
BLOCKS = re.findall(r"```python\n(.*?)```", COOKBOOK.read_text(encoding="utf-8"), re.S)


def test_cookbook_has_recipes():
    assert len(BLOCKS) >= 10


@pytest.mark.parametrize("number", range(len(BLOCKS)), ids=lambda n: f"block{n + 1}")
def test_cookbook_block(number):
    exec(compile(BLOCKS[number], f"COOKBOOK.md block {number + 1}", "exec"), {})
