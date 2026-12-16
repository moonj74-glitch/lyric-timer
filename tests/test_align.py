import unittest

from lyric_timer import align, lrc_stamp, to_lrc, words


class AlignTests(unittest.TestCase):
    def test_words_normalize(self):
        self.assertEqual(words("Death comes knocking, at my DOOR!"), ["death", "comes", "knocking", "at", "my", "door"])

    def test_lrc_stamp(self):
        self.assertEqual(lrc_stamp(0), "00:00.00")
        self.assertEqual(lrc_stamp(65.25), "01:05.25")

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
