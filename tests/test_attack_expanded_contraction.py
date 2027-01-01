"""Spoken zo'll precedes the sung line, transcribed with zo will expanded."""

import pytest

from lyric_timer.whole_song import align_song


@pytest.mark.xfail(strict=True, reason="Wrong unflagged start: expanded contraction")
def test_expanded_contraction():
    segments = []
    for onset, text in [(0, "zo'll"), (1, "zo will zub fep")]:
        words = [
            {"word": word, "start": onset + i * 0.25, "end": onset + i * 0.25 + 0.2}
            for i, word in enumerate(text.split())
        ]
        segments.append({"text": text, "start": onset, "end": words[-1]["end"], "words": words})

    _, rows = align_song(["zo'll zub fep"], segments)
    row = rows[0]
    assert row["flagged"] or row["start"] == 1, row
