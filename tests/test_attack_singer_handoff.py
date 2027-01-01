"""A sings all three words. B starts at 2 s; only B's opening bim is missing."""

import pytest

from lyric_timer.whole_song import align_song


@pytest.mark.xfail(strict=True, reason="Wrong unflagged start: singer handoff")
def test_singer_handoff():
    segments = []
    for onset, text in [(0, "zub fep bim"), (2, "wog")]:
        # The second singer/line starts at 2; the surviving word follows one beat later.
        first_heard = onset + 0.25 if onset == 2 else onset
        words = [
            {"word": word, "start": first_heard + i * 0.25, "end": first_heard + i * 0.25 + 0.2}
            for i, word in enumerate(text.split())
        ]
        segments.append({"text": text, "start": onset, "end": words[-1]["end"], "words": words})

    _, rows = align_song(["zub fep bim", "bim wog"], segments)
    row = rows[1]
    assert row["flagged"] or row["start"] == 2, row
