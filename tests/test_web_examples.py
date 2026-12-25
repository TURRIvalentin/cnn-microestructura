"""Guard the demo page's example micrographs, the only dataset images in the repository.

They are an exception to "never commit data", recorded in ``docs/THIRD_PARTY.md``. The record,
the files and the page must agree, and the files must stay lossless and at native resolution.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "web" / "examples"
PAGE = REPO_ROOT / "web" / "index.html"
RECORD = REPO_ROOT / "docs" / "THIRD_PARTY.md"
UHCSDB_SIZE = (645, 522)
DEMO_MAX_BYTES = 5 * 1024 * 1024
ROW = re.compile(
    r"^\| `(?P<file>[^`]+\.png)` \| (?P<label>[^|]+?) \| (?P<sample>[^|]+?) \| (?P<mag>\d+) "
    r"\| (?P<role>clear|hard) \| `(?P<sha>[0-9a-f]{64})` \|$",
    re.MULTILINE,
)


def _record() -> dict[str, dict[str, str]]:
    return {m["file"]: m.groupdict() for m in ROW.finditer(RECORD.read_text(encoding="utf-8"))}


def _buttons() -> dict[str, dict[str, str]]:
    """data-src -> attributes of every example button on the page."""
    buttons = {}
    for tag in re.findall(r"<button[^>]*\bdata-example\b[^>]*>", PAGE.read_text(encoding="utf-8")):
        attrs = dict(re.findall(r'(data-[a-z]+)="([^"]*)"', tag))
        buttons[attrs["data-src"]] = attrs
    return buttons


def test_record_lists_exactly_the_committed_files():
    files = {p.name for p in EXAMPLES.iterdir()}
    assert files == set(_record())
    assert {r["role"] for r in _record().values()} == {"clear", "hard"}


def test_files_match_the_recorded_hashes():
    for name, row in _record().items():
        assert hashlib.sha256((EXAMPLES / name).read_bytes()).hexdigest() == row["sha"], name


def test_files_are_lossless_png_at_native_resolution():
    for name in _record():
        path = EXAMPLES / name
        with Image.open(path) as image:
            assert image.format == "PNG", name
            assert image.size == UHCSDB_SIZE, name
        assert path.stat().st_size <= DEMO_MAX_BYTES, name


def test_page_offers_every_example_with_its_magnification():
    buttons = _buttons()
    record = _record()
    assert set(buttons) == {f"examples/{name}" for name in record}
    for src, attrs in buttons.items():
        name = src.removeprefix("examples/")
        assert attrs["data-name"] == name
        assert attrs["data-magnification"] == record[name]["mag"]


def test_page_attributes_the_examples_and_says_they_do_not_measure_performance():
    page = PAGE.read_text(encoding="utf-8")
    examples = page[page.index('id="examples-title"') : page.index('id="upload-title"')]
    assert "creativecommons.org/licenses/by/3.0/us/" in examples
    assert "DeCost" in examples
    assert "do not measure the model’s" in examples
    assert "training set" in examples
    assert "no miden el rendimiento del modelo" in examples


def test_result_card_can_flag_an_example_result_in_both_languages():
    page = PAGE.read_text(encoding="utf-8")
    result = page[page.index('id="result"') : page.index("</section>", page.index('id="result"'))]
    note = re.search(r'<p id="training-note"[^>]*>.*?</p>', result, re.DOTALL)
    assert note is not None
    assert " hidden" in note.group(0).split(">")[0]  # shown only for example results
    text = " ".join(note.group(0).split())
    english = "This image is part of the training set; its result does not measure the model’s"
    assert english + " performance." in text
    assert "su resultado no mide el rendimiento del modelo" in text
