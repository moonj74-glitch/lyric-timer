"""Line up a whole lyric sheet with everything that was heard, in order, near matches allowed.

Claude (claude-opus-5-6), 2027-01-01, after a trial by the Claude Code PC seat on a real recording. Finding each
line by itself lost a line for one misheard word, and the title at the top of the sheet could use up the first chorus.
Pure functions: no model, no sound, no network.
"""
from __future__ import annotations

from difflib import SequenceMatcher
from functools import lru_cache

from .align import _flatten_transcript, _time, comparison_words, lrc_stamp

SAME, NEAR, SKIP = 2.0, 1.0, 0.5
ENOUGH = 0.5     # a line with fewer of its words heard gets no time
LONG = 1.5       # seconds; a first word this long may really start later
CLEAR = 2 / 3    # and one with fewer than this is flagged
MARGIN = 2.4     # another place that is worse by less than about one word is as good
PAUSE = 2.0      # seconds: a longer silence inside a line may mean that a stray word was taken for part of it
NUMBERS = {str(n): word for n, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split())}   # the sheet may say "seven" and the speech program "7"
BACK = 0.6       # seconds: an unclear word this close before the first clear one belongs to the line


@lru_cache(maxsize=100_000)
def likeness(a: str, b: str) -> float:
    if a == b:
        return SAME
    return NEAR if min(len(a), len(b)) > 2 and SequenceMatcher(None, a, b).ratio() >= 0.75 else 0.0


def _fit(lines: list[list[str]], heard: list[str]) -> tuple[list[dict], set]:
    """The best way to lay the lines, in order, over the heard words. Leaving out heard words costs something only in
    the middle of a line. Returns for each line {its word: heard word}, and the lines that fit elsewhere as well."""
    words = [(k, w, norm) for k, line in enumerate(lines) for w, norm in enumerate(line)]
    n, m = len(words), len(heard)
    alike = [[likeness(norm, h) for h in heard] for _, _, norm in words]
    inside = [SKIP if 0 < i < n and words[i - 1][0] == words[i][0] else 0.0 for i in range(n + 1)]

    before = [[0.0] * (m + 1)]
    for i in range(1, n + 1):
        above, like, cost = before[-1], alike[i - 1], inside[i]
        row = [above[0] - SKIP]
        for j in range(1, m + 1):
            best = max(above[j] - SKIP, row[j - 1] - cost)
            if like[j - 1]:
                best = max(best, above[j - 1] + like[j - 1])
            row.append(best)
        before.append(row)
    after = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        below, like, cost, row = after[i + 1], alike[i], inside[i], after[i]
        row[m] = below[m] - SKIP
        for j in range(m - 1, -1, -1):
            best = max(below[j] - SKIP, row[j + 1] - cost)
            if like[j]:
                best = max(best, below[j + 1] + like[j])
            row[j] = best
    total = before[n][m]

    found = [{} for _ in lines]
    i, j = n, m
    while i:
        here = before[i][j]
        if j and alike[i - 1][j - 1] and here == before[i - 1][j - 1] + alike[i - 1][j - 1]:
            i, j = i - 1, j - 1
            found[words[i][0]][words[i][1]] = j
        elif j and here == before[i][j - 1] - inside[i]:
            j -= 1
        else:
            i -= 1

    unsure, first = set(), 0
    for k, line in enumerate(lines):
        last = first + len(line)
        if found[k]:
            left_out = max(b + a for b, a in zip(before[first], after[last])) - SKIP * len(line)
            low, high = min(found[k].values()), max(found[k].values())
            elsewhere = 0
            for i in range(first, last):
                elsewhere += any(alike[i][j] and not low <= j <= high
                                 and before[i][j] + alike[i][j] + after[i + 1][j + 1] >= total - MARGIN for j in range(m))
            if left_out >= total - MARGIN or 2 * elsewhere >= len(line):
                unsure.add(k)
        first = last
    return found, unsure


def _sung_again(line: list[str], heard: list[str], free: set, low: int, high: int, enough=ENOUGH) -> int | None:
    """Was this line also heard, well or badly, among the words between low and high that no line has used? Then the
    singer sang it more often than the sheet says, and nothing tells which of them the sheet means. Returns where."""
    letters = "".join(line) if len(line) > 1 else ""
    for first in range(low, high):
        if first not in free:
            continue
        run = ""  # the speech program may write two sung words as one
        for j in range(first, min(high, first + len(line) + 2)):
            if len(letters) < 5 or j not in free or len(run) > 1.3 * len(letters):
                break
            run += heard[j]
            if SequenceMatcher(None, letters, run).ratio() >= 0.85:
                return first
        found, index = 0.0, 0
        for j in range(first, min(high, first + len(line) + 2)):
            if j not in free:
                break
            near = next((i for i in range(index, min(len(line), index + 3)) if likeness(line[i], heard[j])), None)
            if near is not None:
                found, index = found + likeness(line[near], heard[j]) / SAME, near + 1
        if found >= max(1.5, enough * len(line)):
            return first
    return None


def _together(tokens, hits: dict) -> dict:
    """The words of a line that stand together. One word of it, heard long before or after, is a stray."""
    groups, last = [], None
    for index, place in sorted(hits.items()):
        token = tokens[place]
        apart = token["measured_timer"] and last is not None and last["measured_timer"] and token["start"] - last["end"] > PAUSE
        if last is None or apart:
            groups.append({})
        groups[-1][index] = place
        last = token
    return max(groups, key=len)


def _first_word_doubts(k: int, sung: list[int], norms, heard, tokens, places: dict, free: set) -> list[str]:
    """Reasons why the first word found for line k may not be where the line starts."""
    line, hits, doubts = norms[k], places[k], []
    index, place = min(hits.items())

    def gap(a: int, b: int):  # seconds of silence between two heard words; None when they have no time of their own
        one, two = tokens[a], tokens[b]
        return two["start"] - one["end"] if one["measured_timer"] and two["measured_timer"] else None
    after = sorted(hits.values())[1:2]
    for before in reversed([q for q in sung if q < k] if index == 0 else []):
        there, other = places[before], norms[before]
        if len(other) - 1 not in there and likeness(other[-1], heard[place]):
            away = gap(max(there.values()), place) if there else None
            own = gap(place, after[0]) if after else None
            if away is None or away <= max(PAUSE, own or 0):  # a word long after that line is not its end
                doubts.append("first_word_may_end_the_line_before")
                break
        if there:
            break
        if len(other) < len(line) and all(likeness(x, y) for x, y in zip(other, heard[place:place + len(other)])):
            doubts.append("first_words_may_be_the_line_before")  # which was not heard, and is how this one begins
            break
    if place - 1 in free:
        alike = [n for n, word in enumerate(line) if likeness(word, heard[place - 1])]
        quiet = gap(place - 1, place)
        if any(n == 0 or n not in hits for n in alike) and (quiet is None or quiet <= PAUSE):
            doubts.append("one_of_its_words_just_before")
    if index == 0:  # the singer starts, someone calls something in between, and the line follows: where did it begin?
        for back in range(place - 2, max(place - 7, -1), -1):
            quiet = gap(back, back + 1)
            if back + 1 not in free or back not in free or quiet is not None and quiet > PAUSE:
                break
            if likeness(line[0], heard[back]):
                doubts.append("its_first_word_earlier_as_well")
                break
    if index == 0 and after:
        between = range(place + 1, after[0])
        extra = len(between) - (min(n for n in hits if n) - 1)
        rest = gap(place, place + 1)
        if any(likeness(line[0], heard[j]) for j in between) or extra > 1 and (rest is None or rest > BACK):
            doubts.append("other_words_after_the_first")
    return doubts


def _sung_time(tokens, segments, hits: dict, free: set, newest):
    """(start, end, how it was measured, what to look at) for one line."""
    reasons = []
    index, place = min(hits.items())
    # The first words of the line were heard as something else: start with those.
    while index and place - 1 in free:
        gap = None
        if tokens[place]["measured_timer"] and tokens[place - 1]["measured_timer"]:
            gap = tokens[place]["start"] - tokens[place - 1]["end"]
        if gap is None or gap > BACK:
            break
        index, place = index - 1, place - 1
    if 0 not in hits:
        reasons.append("first_word_not_heard")
    end_place = max(hits.values())
    span = tokens[place:end_place + 1]
    first_segment, last_segment = (segments[t["segment_index"]] for t in (span[0], span[-1]))
    timed = [t for t in span if t["measured_timer"]]
    if len(timed) == len(span):
        starts = [t["start"] for t in span]
        bad = None
        if min(starts) < 0 or any(b < a for a, b in zip(starts, starts[1:])) or (newest is not None and starts[0] < newest):
            bad = "word_timing_unordered"
        elif any(t["end"] > span[-1]["end"] for t in span):
            bad = "word_timing_end_after_line_end"
        else:
            for t in span:
                low, high = (_time(segments[t["segment_index"]].get(key)) for key in ("start", "end"))
                if (low is not None and t["start"] < low) or (high is not None and t["end"] > high):
                    bad = "word_outside_segment"
        if span[0]["part"]:
            bad = bad or "partial_word"
        if bad is None:
            if span[0]["end"] - span[0]["start"] > LONG:  # often a pause before the line, counted as part of its first word
                reasons.append("first_word_very_long")
            return span[0]["start"], span[-1]["end"], "word", reasons
        reasons.append(bad)
        basis = "segment_fallback"
    else:
        basis = "segment_fallback" if any(t["token_source"] == "words" for t in span) else "segment"
        reasons.append("word_timing_invalid" if basis == "segment_fallback" else "no_word_timing")
    if span[0]["token_index"] > 0:
        reasons.append("starts_mid_segment")  # the time is the segment's start, so it is early
    return _time(first_segment.get("start")), _time(last_segment.get("end")), basis, reasons


def align_song(lyric_lines: list[str], segments: list[dict], flag_below: float = 0.34, warnings: list = None,
               length: float = None):
    """Returns (pairs, rows) like align_ordered: only matched lines get a time, and every input line has a row.
    length is how long the song lasts: the speech program sometimes hears words after its end."""
    warnings = [] if warnings is None else warnings
    tokens = _flatten_transcript(segments, warnings)
    heard = [NUMBERS.get(t["norm"], t["norm"]) for t in tokens]
    norms = [[NUMBERS.get(word, word) for word in comparison_words(line)] for line in lyric_lines]

    # A line that was hardly heard, such as a credit, must not take words from the lines around it. A line that was
    # not heard at all stays in: if it could just as well be the one that was heard, neither of them is certain.
    sung = [k for k, line in enumerate(norms) if line]
    thin = {}
    while True:
        found, unsure = _fit([norms[k] for k in sung], heard)
        weak = {k: len(hits) / len(norms[k]) for k, hits in zip(sung, found) if 0 < len(hits) < ENOUGH * len(norms[k])}
        if not weak:
            break
        thin.update(weak)
        sung = [k for k in sung if k not in weak]
    strayed = {k for k, hits in zip(sung, found) if hits and len(_together(tokens, hits)) < len(hits)}
    places = {k: _together(tokens, hits) if hits else hits for k, hits in zip(sung, found)}
    unsure = {sung[k] for k in unsure}
    taken = {j for hits in places.values() for j in hits.values()}
    free = set(range(len(tokens))) - taken
    # Was a line sung more often than the sheet has it? Look between the nearest certain lines of other verses: a whole
    # chorus is repeated together. Without empty lines between the verses, look between the nearest certain lines.
    verse, number = [], 0
    for line in norms:
        number += not line
        verse.append(number)
    if len({verse[k] for k in sung if places[k]}) < 2:
        verse = list(range(len(norms)))
    more = True
    while more:
        more = False
        certain = [k for k in sung if places[k] and k not in unsure]
        for k in certain:
            low = max((max(places[c].values()) + 1 for c in certain if c < k and verse[c] != verse[k]), default=0)
            high = min((min(places[c].values()) for c in certain if c > k and verse[c] != verse[k]), default=len(tokens))
            if _sung_again(norms[k], heard, free, low, high) is not None:
                unsure.add(k)
                more = True

    # A line that was left with few words because the next or the last one took the rest: if it was sung whole, those
    # words are its own, and the other line was sung differently or not at all.
    for k in thin:
        for other in (max((c for c in sung if c < k and places[c]), default=None),
                      min((c for c in sung if c > k and places[c]), default=None)):
            if other is None:
                continue
            low, high = min(places[other].values()), max(places[other].values()) + 1
            near = set(range(max(0, low - len(norms[k])), min(len(tokens), high + len(norms[k])))) - (taken - set(places[other].values()))
            best = max(sum(j in near and likeness(word, heard[j]) > 0 for j, word in enumerate(norms[k], first)) for first in near)
            if best >= CLEAR * len(norms[k]) and best > 1:
                unsure.add(other)

    pairs, rows = [], []
    previous_start = previous_end = newest = None
    for k, raw in enumerate(lyric_lines):
        text, line = raw.strip(), norms[k]
        row = {"line_index": k, "line": text, "text": text, "status": "unmatched", "start": None, "end": None,
               "stamp": None, "segment_span": None, "word_span": None, "timing_basis": None, "score": 0.0,
               "flagged": True, "reasons": [], "heard_share": 0.0,
               "word_starts": []}
        rows.append(row)
        if not line:
            row.update(status="skipped", flagged=False, reasons=["no_comparison_tokens" if text else "blank_line"])
            continue
        if not tokens:
            row["reasons"] = ["no_transcript"]
            continue
        if k in thin:
            row.update(reasons=["few_of_its_words_heard"], heard_share=round(thin[k], 3))
            continue
        hits = places[k]
        if not hits:
            row["reasons"] = ["not_heard"]
            continue
        share = row["heard_share"] = round(len(hits) / len(line), 3)
        if share < ENOUGH:
            row["reasons"] = ["few_of_its_words_heard"]
            continue
        if k in unsure:
            row["reasons"] = ["more_than_one_place"]
            continue
        start, end, basis, reasons = _sung_time(tokens, segments, hits, free, newest)
        reasons += _first_word_doubts(k, sung, norms, heard, tokens, places, free)
        if k in strayed:
            reasons.append("pause_inside_the_line")
        if start is None or end is None or start < 0 or end < start or (length is not None and start >= length):
            row["reasons"] = ["invalid_timing"]
            continue
        if previous_start is not None and start < previous_start:
            row["reasons"] = ["backwards_start"]
            continue
        score = share * (1.0 if basis == "word" else 0.5)
        if share < CLEAR:
            reasons.append("some_words_not_heard")
        if len(line) == 1:
            score = min(score, 0.33)
            reasons.append("single_word")
        if any(not tokens[j]["source_consistent"] for j in hits.values()):
            score = min(score, 0.33)
            reasons.append("word_source_mismatch")
        if previous_start is not None and lrc_stamp(start) == lrc_stamp(previous_start):
            reasons.append("non_increasing_start")
        if previous_end is not None and end < previous_end:
            reasons.append("ends_before_previous_line")
        low, high = min(hits.values()), max(hits.values())
        row.update(status="matched", start=round(start, 3), end=round(end, 3), stamp=lrc_stamp(start), score=round(score, 3),
                   segment_span=[tokens[low]["segment_index"], tokens[high]["segment_index"]], word_span=[low, high + 1],
                   timing_basis=basis, flagged=score < flag_below or bool(reasons), reasons=reasons)
        if basis == "word":  # one for each word of the line; None for a word that was not heard. For chords over words.
            row["word_starts"] = [round(tokens[hits[n]]["start"], 3) if n in hits else None for n in range(len(line))]
        pairs.append((start, text))
        previous_start, previous_end = start, end
        if basis == "word":
            newest = start

    # The order of the sheet settles which singing a line means, but one it does not have gets no caption: say so.
    # When the same words also stand on the sheet without a time, that line may be the one: its own mark tells enough.
    extra, used = [], set(free)
    untimed = " | ".join(["", *(" ".join(line) for row, line in zip(rows, norms) if row["status"] == "unmatched"), ""])
    for row, line in zip(rows, norms):
        if row["status"] != "matched" or len(line) < 3 or f" {' '.join(line)} " in untimed:
            continue
        place = 0
        while (place := _sung_again(line, heard, used, place, len(tokens), CLEAR)) is not None:
            at = _time(tokens[place]["start"])
            extra.append((max(at or 0.0, 0.0), row["text"]))  # with a stem, a time can lie before the song
            used -= set(range(place, place + len(line)))
    if extra:
        warnings.append("Sung once more than the sheet has it, so without a caption: "
                        + "; ".join(f'"{text}" near {lrc_stamp(at)}' for at, text in sorted(extra)) + ".")
    return pairs, rows
