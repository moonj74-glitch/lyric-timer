from lyric_timer import align_ordered


def test_same_printed_time_needs_review():
    _, rows = align_ordered(["aa bb", "cc dd"], [
        {"text": "aa bb", "start": 1.001, "end": 1.002},
        {"text": "cc dd", "start": 1.003, "end": 2}])
    assert rows[0]["stamp"] == rows[1]["stamp"]
    assert rows[1]["flagged"] and "non_increasing_start" in rows[1]["reasons"]
