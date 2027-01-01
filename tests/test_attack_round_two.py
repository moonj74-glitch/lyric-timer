"""Perplexity Computer, GPT-6.3 Astra. Synthetic word timings only, in seconds."""

from lyric_timer.whole_song import align_song


def row(sheet, *parts):
    """Return the last sheet line. Each part gives the first audible word and its text."""
    segments = []
    for start, text in parts:
        words = [
            {"word": word, "start": start + i / 4, "end": start + i / 4 + 0.2}
            for i, word in enumerate(text.split())
        ]
        segments.append({"text": text, "start": start, "end": words[-1]["end"], "words": words})
    return align_song(sheet, segments)[1][-1]


def test_count_in_beats_near_spellings():
    # Spoken digits precede two slightly misspelled sung words.
    r = row(["seven eight"], (0, "7 8"), (30, "sevn eigt"))
    assert r["flagged"] or r["start"] == 30, r


def test_count_in_spliced_to_sung_tail():
    # Only the first word is misspelled. The rest of the singing is exact.
    r = row(["seven zub fep"], (0, "7"), (1.75, "sevn zub fep"))
    assert r["flagged"] or r["start"] == 1.75, r


def test_two_word_hook_taken_by_longer_line():
    # The second zub fep at 1.75 was dropped. Only bim survived at 2.25.
    r = row(["zub fep", "zub fep bim"], (0, "zub fep"), (2.25, "bim"))
    assert r["flagged"] or r["start"] == 1.75, r


def test_unheard_interjection_hides_handoff():
    # A ends on bim. Kiv goes unheard, as does B's opening bim at 2.25.
    r = row(["zub fep bim", "kiv", "bim wog"], (0, "zub fep bim"), (2.5, "wog"))
    assert r["flagged"] or r["start"] == 2.25, r


def test_swapped_words_across_rest():
    # Both labels belong to the same line, with a rest after the opening note.
    r = row(["zub fep bim"], (0, "fep"), (2, "zub bim"))
    assert r["flagged"] or r["start"] == 0, r


def test_backing_la_after_spaced_lead():
    # Lead at 0, 1.75, 2.0. A backing voice overlaps the third syllable.
    r = row(["la la la"], (0, "la"), (1.75, "la la"), (2.1, "la"))
    assert r["flagged"] or r["start"] == 0, r


def test_expansion_with_misheard_second_word():
    # Spoken zo'll, then sung zo will. Zub was heard as kiv.
    r = row(["zo'll zub fep"], (0, "zo'll"), (1.25, "zo will kiv fep"))
    assert r["flagged"] or r["start"] == 1.25, r


def test_distant_near_rhyme_is_not_a_handoff():
    # Kiv replaces bim. The exact next line starts after 19 seconds of silence.
    r = row(["zub fep bim", "bimm wog"], (0, "zub fep kiv"), (20, "bimm wog"))
    assert r["start"] == 20 and not r["flagged"], r


def test_near_rhyme_of_last_word_before_exact_line():
    # A pickup resembles the END, not the start, of the fully heard line.
    r = row(["zub fep bim"], (0, "bimm"), (0.5, "zub fep bim"))
    assert r["start"] == 0.5 and not r["flagged"], r


def test_two_backing_words_inside_exact_lead():
    # Two unrelated backing syllables, with only one possible lead onset.
    r = row(["zub fep bim"], (0, "zub kiv wog fep bim"))
    assert r["start"] == 0 and not r["flagged"], r
