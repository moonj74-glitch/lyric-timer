"""Ordered-alignment regressions. Author: Vibe Computer Code."""
import pytest

from lyric_timer.align import align, align_ordered, comparison_words, to_lrc


def measured_segment(start, end, words):
    return {"start": start, "end": end, "text": " ".join(w[2] for w in words),
            "words": [{"start": w[0], "end": w[1], "word": w[2]} for w in words]}


def test_trailing_lines_cannot_reuse_final_segment():
    segments = [
        {"start": 0.0, "end": 1.0, "text": "intro"},
        measured_segment(2.0, 4.0, [(2.0, 2.4, "gamma"), (2.5, 2.9, "delta"),
                                    (3.1, 3.8, "epsilon")]),
    ]
    pairs, rows = align_ordered(["gamma delta", "gamma delta", "gamma delta"], segments)
    assert len(pairs) == 1
    assert rows[0]["status"] == "matched" and rows[0]["word_span"] == [1, 3]
    assert [r["status"] for r in rows[1:]] == ["unmatched", "unmatched"]
    assert all(r["start"] is None and r["stamp"] is None for r in rows[1:])
    assert all(r["flagged"] for r in rows[1:])
    assert len(to_lrc(pairs).splitlines()) == 1 and len(rows) == 3


def test_disjoint_lines_may_share_one_segment():
    segment = measured_segment(0.0, 4.0, [(0.0, 0.4, "gamma"), (0.5, 0.9, "delta"),
                                          (1.2, 1.5, "epsilon"), (1.7, 2.0, "zeta")])
    pairs, rows = align_ordered(["gamma delta", "epsilon zeta"], [segment])
    assert len(pairs) == 2
    assert [r["word_span"] for r in rows] == [[0, 2], [2, 4]]
    assert pairs[0][0] == 0.0 and pairs[1][0] == 1.2


def test_single_word_confidence_is_not_perfect():
    segment = measured_segment(0.0, 4.0, [(0.0, 0.5, "hello"), (1.2, 1.8, "world"),
                                          (2.5, 3.0, "today")])
    pairs, rows = align_ordered(["world"], [segment])
    assert pairs[0][0] == 1.2
    assert rows[0]["score"] == 0.33 and rows[0]["flagged"] is True
    assert "single_word" in rows[0]["reasons"]


def test_repeated_single_word_is_ambiguous():
    segment = measured_segment(0.0, 2.0, [(0.0, 0.2, "the"), (0.4, 0.6, "cat"),
                                          (0.8, 1.0, "the")])
    pairs, rows = align_ordered(["the"], [segment])
    assert pairs == []
    assert rows[0]["status"] == "unmatched"
    assert rows[0]["reasons"] == ["ambiguous_ordered_span"]
    assert rows[0]["candidate_count"] == 2 and rows[0]["stamp"] is None


def test_order_matters():
    pairs, rows = align_ordered(["alpha beta"], [{"start": 0, "end": 1, "text": "beta alpha"}])
    assert pairs == [] and rows[0]["status"] == "unmatched"
    assert rows[0]["start"] is None


def test_unmatched_line_does_not_consume_cursor():
    segments = [{"start": 0, "end": 1, "text": "alpha beta"},
                {"start": 1, "end": 2, "text": "gamma delta"}]
    pairs, rows = align_ordered(["alpha beta", "missing line", "gamma delta"], segments)
    assert len(pairs) == 2
    assert rows[1]["status"] == "unmatched" and rows[1]["cursor_after"] == rows[1]["cursor_before"]
    assert rows[2]["status"] == "matched"


def test_empty_transcript_marks_every_line_and_preserves_blank_inventory():
    pairs, rows = align_ordered(["one", "", "!!!", "two"], [])
    assert pairs == []
    assert [r["status"] for r in rows] == ["unmatched", "skipped", "skipped", "unmatched"]
    assert rows[0]["reasons"] == ["no_transcript"]
    assert [r["line_index"] for r in rows] == [0, 1, 2, 3]


def test_window_rejects_without_timestamp_and_wide_window_matches():
    segments = [{"start": float(i * 2), "end": float(i * 2 + 2), "text": f"filler {i}"}
                for i in range(20)]
    segments.append({"start": 40.0, "end": 42.0, "text": "the real line words"})
    pairs, rows = align_ordered(["the real line words"], segments, window=3)
    assert pairs == [] and rows[0]["reasons"] == ["outside_window"]
    pairs, rows = align_ordered(["the real line words"], segments, window=25)
    assert len(pairs) == 1 and rows[0]["segment_span"] == [20, 20]
    with pytest.raises(ValueError):
        align_ordered(["anything"], segments, window=0)


def test_contraction_and_accent_comparison():
    assert comparison_words("I ain’t afraid at the café") == ["i", "aint", "afraid", "at", "the", "cafe"]
    segments = [{"start": 0, "end": 2, "text": "i aint afraid cafe"}]
    pairs, rows = align_ordered(["I ain't afraid", "café"], segments)
    assert len(pairs) == 2
    assert rows[0]["timing_basis"] == "segment" and rows[0]["score"] == 0.5
    assert rows[1]["flagged"] is True  # one word, even though the span is unique


def test_backwards_timestamp_is_rejected_not_clamped():
    segments = [{"start": 5, "end": 6, "text": "alpha"},
                {"start": 2, "end": 3, "text": "beta"}]
    pairs, rows = align_ordered(["alpha", "beta"], segments, window=2)
    assert len(pairs) == 1 and pairs[0][0] == 5
    assert rows[1]["status"] == "unmatched" and rows[1]["reasons"] == ["backwards_start"]
    assert rows[1]["start"] is None


def test_word_segment_source_mismatch_is_flagged():
    segment = {"start": 0, "end": 2, "text": "hello world",
               "words": [{"start": 0, "end": 0.5, "word": "hello"},
                         {"start": 0.6, "end": 1.0, "word": "there"}]}
    warnings = []
    pairs, rows = align_ordered(["hello there"], [segment], warnings=warnings)
    assert len(pairs) == 1 and rows[0]["flagged"] is True
    assert "word_source_mismatch" in rows[0]["reasons"]
    assert warnings == [{"segment_index": 0, "reason": "word_segment_text_mismatch"}]


def test_unordered_word_timings_never_certified_as_word_basis():
    # Three words, middle word's timing jumps ahead then the last word comes back:
    # (0.1-0.5), (8.0-8.5), (2.0-2.5) inside segment 0-3. Must NOT be word-basis 1.0 unflagged.
    segment = {"start": 0, "end": 3, "text": "one two three",
               "words": [{"start": 0.1, "end": 0.5, "word": "one"},
                         {"start": 8.0, "end": 8.5, "word": "two"},
                         {"start": 2.0, "end": 2.5, "word": "three"}]}
    pairs, rows = align_ordered(["one two three"], [segment])
    assert len(pairs) == 1
    row = rows[0]
    assert row["timing_basis"] == "segment_fallback"
    assert row["start"] == 0 and row["end"] == 3
    assert row["flagged"] is True
    assert "word_timing_unordered" in row["reasons"]
    assert row["score"] < 1.0


def test_negative_middle_word_timing_never_certified_as_word_basis():
    segment = {"start": 0, "end": 3, "text": "one two three",
               "words": [{"start": 0.1, "end": 0.5, "word": "one"},
                         {"start": -1.0, "end": -0.5, "word": "two"},
                         {"start": 2.0, "end": 2.5, "word": "three"}]}
    pairs, rows = align_ordered(["one two three"], [segment])
    assert len(pairs) == 1
    row = rows[0]
    assert row["timing_basis"] == "segment_fallback"
    assert row["flagged"] is True and row["score"] < 1.0
    assert any(r.startswith("word_timing") for r in row["reasons"])


def test_normal_measured_order_still_word_basis_certified():
    segment = {"start": 0, "end": 3, "text": "one two three",
               "words": [{"start": 0.1, "end": 0.5, "word": "one"},
                         {"start": 0.6, "end": 1.0, "word": "two"},
                         {"start": 2.0, "end": 2.5, "word": "three"}]}
    pairs, rows = align_ordered(["one two three"], [segment])
    assert pairs == [(0.1, "one two three")]
    row = rows[0]
    assert row["timing_basis"] == "word" and row["score"] == 1.0 and row["flagged"] is False


def test_earlier_word_ending_after_line_end_never_certified_as_word_basis():
    # Starts are ordered, but "two" ends at 8.5, after the line's reported end
    # (2.5, the last word's end) and after the segment end. Must NOT be word-basis 1.0.
    segment = {"start": 0, "end": 3, "text": "one two three",
               "words": [{"start": 0.1, "end": 0.5, "word": "one"},
                         {"start": 0.6, "end": 8.5, "word": "two"},
                         {"start": 2.0, "end": 2.5, "word": "three"}]}
    pairs, rows = align_ordered(["one two three"], [segment])
    assert len(pairs) == 1
    row = rows[0]
    assert row["timing_basis"] == "segment_fallback"
    assert row["start"] == 0 and row["end"] == 3
    assert row["flagged"] is True and row["score"] < 1.0
    assert "word_timing_end_after_line_end" in row["reasons"]


def test_ordinary_word_overlap_stays_word_basis_certified():
    # "two" ends just after "three" starts, and ends exactly at the line end.
    segment = {"start": 0, "end": 3, "text": "one two three",
               "words": [{"start": 0.1, "end": 0.7, "word": "one"},
                         {"start": 0.6, "end": 2.5, "word": "two"},
                         {"start": 2.0, "end": 2.5, "word": "three"}]}
    pairs, rows = align_ordered(["one two three"], [segment])
    assert pairs == [(0.1, "one two three")]
    row = rows[0]
    assert row["timing_basis"] == "word" and row["score"] == 1.0 and row["flagged"] is False
    assert row["end"] == 2.5


def test_an_empty_word_entry_does_not_stop_the_matching():
    segment = measured_segment(0, 3, [(0.1, 0.5, "one"), (0.6, 1.0, "two")])
    segment["words"] += [None, "three", {"word": None}, {"word": 4}]
    pairs, rows = align_ordered(["one two"], [segment])
    assert pairs == [(0.1, "one two")] and rows[0]["timing_basis"] == "word"
    assert align(["one two"], [segment]) == [(0.1, "one two")]


def test_a_line_ending_before_the_line_above_is_flagged():
    segments = [measured_segment(0, 9, [(0.1, 0.5, "one"), (0.6, 8.5, "two")]),
                measured_segment(1, 3, [(1.0, 1.5, "three"), (1.6, 2.0, "four")])]
    _, rows = align_ordered(["one two", "three four"], segments)
    assert [r["flagged"] for r in rows] == [False, True]
    assert "ends_before_previous_line" in rows[1]["reasons"]
