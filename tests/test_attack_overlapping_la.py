"""A backing la overlaps the last lead syllable. The next lead starts at 1 s."""

import pytest

from lyric_timer.whole_song import align_song


@pytest.mark.xfail(strict=True, reason="Wrong unflagged start: overlapping la")
def test_overlapping_la():
    segments = []
    for onset, text in [(0, "la la la"), (0.6, "la"), (1, "la la la")]:
        words = [
            {"word": word, "start": onset + i * 0.25, "end": onset + i * 0.25 + 0.2}
            for i, word in enumerate(text.split())
        ]
        segments.append({"text": text, "start": onset, "end": words[-1]["end"], "words": words})

    _, rows = align_song(["la la la", "la la la"], segments)
    row = rows[0]
    assert row["flagged"] or row["start"] == 0, row
