"""The spoken count uses digits. The sung line 30 seconds later is transcribed in words."""

import pytest

from lyric_timer.whole_song import align_song


@pytest.mark.xfail(strict=True, reason="Wrong unflagged start: spoken count")
def test_spoken_count():
    segments = []
    for onset, text in [(0, "7 8"), (30, "seven eight")]:
        words = [
            {"word": word, "start": onset + i * 0.25, "end": onset + i * 0.25 + 0.2}
            for i, word in enumerate(text.split())
        ]
        segments.append({"text": text, "start": onset, "end": words[-1]["end"], "words": words})

    _, rows = align_song(["7 8"], segments)
    row = rows[0]
    assert row["flagged"] or row["start"] == 30, row
