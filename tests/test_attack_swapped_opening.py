"""The first two word labels are transposed, but both belong to this one line."""

import pytest

from lyric_timer.whole_song import align_song


@pytest.mark.xfail(strict=True, reason="Wrong unflagged start: swapped opening")
def test_swapped_opening():
    segments = []
    for onset, text in [(0, "fep zub bim")]:
        words = [
            {"word": word, "start": onset + i * 0.25, "end": onset + i * 0.25 + 0.2}
            for i, word in enumerate(text.split())
        ]
        segments.append({"text": text, "start": onset, "end": words[-1]["end"], "words": words})

    _, rows = align_song(["zub fep bim"], segments)
    row = rows[0]
    assert row["flagged"] or row["start"] == 0, row
