import unittest

from lyric_timer import align, lrc_stamp, to_lrc, words


class AlignTests(unittest.TestCase):
    def test_words_normalize(self):
        self.assertEqual(words("Death comes knocking, at my DOOR!"), ["death", "comes", "knocking", "at", "my", "door"])

    def test_lrc_stamp(self):
        self.assertEqual(lrc_stamp(0), "00:00.00")
        self.assertEqual(lrc_stamp(65.25), "01:05.25")

    def test_lrc_stamp_carries_rounded_seconds_into_minutes(self):
        self.assertEqual(lrc_stamp(59.994), "00:59.99")
        self.assertEqual(lrc_stamp(59.999), "01:00.00")
        self.assertEqual(lrc_stamp(60), "01:00.00")
        self.assertEqual(lrc_stamp(119.999), "02:00.00")

    def test_align_basic(self):
        segments = [
            {"start": 0.0, "end": 2.0, "text": "instrumental intro"},
            {"start": 2.0, "end": 5.0, "text": "death comes knocking at my door"},
            {"start": 5.0, "end": 9.0, "text": "i aint afraid of you no more"},
        ]
        pairs = align(["Death comes knocking at my door", "I ain't afraid of you no more"], segments)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0][1], "Death comes knocking at my door")
        self.assertGreaterEqual(pairs[0][0], 2.0)
        self.assertLess(pairs[0][0], 5.0)
        self.assertGreaterEqual(pairs[1][0], pairs[0][0])  # non-decreasing
        self.assertLess(pairs[1][0], 9.0)

    def test_align_empty_inputs(self):
        self.assertEqual(align([], [{"start": 0, "end": 1, "text": "x"}]), [])
        self.assertEqual(align(["hello"], []), [])
        self.assertEqual(align(["  ", ""], [{"start": 0, "end": 1, "text": "x"}]), [])

    def test_to_lrc_format(self):
        out = to_lrc([(2.0, "line one"), (5.5, "line two")])
        self.assertEqual(out, "[00:02.00]line one\n[00:05.50]line two\n")

    def test_no_lexical_match_keeps_time_order(self):
        segments = [
            {"start": 0.0, "end": 1.0, "text": "aaa bbb"},
            {"start": 1.0, "end": 2.0, "text": "ccc ddd"},
        ]
        pairs = align(["zzz qqq", "yyy www"], segments)
        self.assertEqual([t for t, _ in pairs], sorted(t for t, _ in pairs))
        self.assertEqual(pairs[0][0], 0.0)


if __name__ == "__main__":
    unittest.main()


class V2Tests:
    pass

def test_windowed_matching_and_confidence():
    from lyric_timer.align import align_verbose
    segs = [{"start": 0.0, "end": 2.0, "text": "alpha beta"},
            {"start": 2.0, "end": 4.0, "text": "gamma delta"},
            {"start": 4.0, "end": 6.0, "text": "epsilon zeta"}]
    lines = ["alpha beta", "totally unrelated words here", "epsilon zeta"]
    pairs, report = align_verbose(lines, segs, window=2)
    assert len(pairs) == 3 and all(pairs[i][0] <= pairs[i+1][0] for i in range(2))
    assert report[1]["flagged"] is True and report[1]["score"] == 0.0  # named doubtful, not hidden
    assert report[0]["flagged"] is False and report[2]["flagged"] is False


def test_window_limits_scan():
    from lyric_timer.align import align_verbose
    # 20 segments; the matching line is beyond the window from cursor 0 -> flagged
    segs = [{"start": float(i*2), "end": float(i*2+2), "text": f"filler {i}"} for i in range(20)]
    segs.append({"start": 40.0, "end": 42.0, "text": "the real line words"})
    pairs, report = align_verbose(["the real line words"], segs, window=3)
    assert report[0]["flagged"] is True  # outside the window: no match found
    pairs2, report2 = align_verbose(["the real line words"], segs, window=25)
    assert report2[0]["flagged"] is False and report2[0]["segment"] == 20


def test_word_level_start():
    from lyric_timer.align import align_verbose
    segs = [{"start": 0.0, "end": 4.0, "text": "hello world today",
             "words": [{"start": 0.0, "end": 0.5, "word": "hello"},
                       {"start": 1.2, "end": 1.8, "word": "world"},
                       {"start": 2.5, "end": 3.0, "word": "today"}]}]
    pairs, report = align_verbose(["world"], segs)
    assert pairs[0][0] == 1.2  # word-level start, not segment midpoint


def test_malformed_segment_timing_never_crashes():
    from lyric_timer.align import align_verbose
    pairs, rep = align_verbose(["hello"], [{"text": "hello world"}])  # no start/end
    assert pairs == [(0.0, "hello")] and rep[0]["flagged"] is True
    pairs, rep = align_verbose(["hello"], [{"text": "hello", "words": [{"word": "hello"}]}])
    assert rep[0]["flagged"] is True


def test_to_lrc_sanitizes_embedded_newlines():
    from lyric_timer.align import to_lrc
    out = to_lrc([(1.0, "line1\nline2"), (2.0, "ok")])
    assert out == "[00:01.00]line1 line2\n[00:02.00]ok\n"
