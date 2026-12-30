from lyric_timer import align_ordered


def test_damaged_word_fallback_needs_review():
    _, rows = align_ordered(["aa bb"], [{"text": "aa bb", "start": 0, "end": 5,
        "words": [{"word": "aa", "start": 2, "end": 1},
                  {"word": "bb", "start": 3, "end": 4}]}])
    assert rows[0]["flagged"] and "word_timing_invalid" in rows[0]["reasons"]
