"""The hook is intact. The transcript drops the next line's opening zub at 1.75 s."""

import pytest

from lyric_timer.whole_song import align_song


@pytest.mark.xfail(strict=True, reason="Wrong unflagged start: hook prefix")
def test_hook_prefix():
    segments = []
    for onset, text in [(0, "zub"), (1.75, "fep")]:
        # The surviving word follows the missing zub one beat later.
        first_heard = onset + 0.25 if onset else onset
        words = [
            {"word": word, "start": first_heard + i * 0.25, "end": first_heard + i * 0.25 + 0.2}
            for i, word in enumerate(text.split())
        ]
        segments.append({"text": text, "start": onset, "end": words[-1]["end"], "words": words})

    _, rows = align_song(["zub", "zub fep"], segments)
    row = rows[1]
    assert row["flagged"] or row["start"] == 1.75, row
