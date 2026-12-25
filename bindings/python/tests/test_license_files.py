"""The licence files a wheel carries are copies of the repository's own."""
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]


@pytest.mark.parametrize(
    "copy, original",
    [
        ("LICENSE.txt", "LICENSE"),
        ("LICENSE-APACHE", "src/surge/LICENSE"),
        ("NOTICE", "src/surge/NOTICE"),
        ("THIRD_PARTY.md", "THIRD_PARTY.md"),
    ],
)
def test_the_copy_is_current(copy, original):
    if not (ROOT / original).exists():
        pytest.skip("not in a repository checkout")
    assert (PACKAGE / copy).read_bytes() == (ROOT / original).read_bytes()
