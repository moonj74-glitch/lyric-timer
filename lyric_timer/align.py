"""Align plain lyrics to Whisper segments and emit an LRC with explicit uncertainty.

Author: Vibe Computer Code.
Pure functions only — no model, no audio, no network — so tests need no assets.
Legacy segment matching is approximate. align_ordered uses ordered word spans and
available word timestamps; unmatched lines remain null instead of receiving a guess.
"""
from __future__ import annotations

import math
import re
import unicodedata

_WORD = re.compile(r"[a-z0-9']+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def lrc_stamp(seconds: float) -> str:
    """Format centiseconds with minute carry; never emit seconds=60."""
    total_hundredths = int(round(max(0.0, seconds) * 100))
    minutes, remainder = divmod(total_hundredths, 6000)
    secs, hundredths = divmod(remainder, 100)
    return f"{minutes:02d}:{secs:02d}.{hundredths:02d}"


def align(lyric_lines: list[str], segments: list[dict]) -> list[tuple[float, str]]:
    """Backward-compatible wrapper: pairs only."""
    pairs, _ = align_verbose(lyric_lines, segments)
    return pairs


def align_verbose(lyric_lines: list[str], segments: list[dict], window: int = 8,
                  flag_below: float = 0.34) -> tuple[list[tuple[float, str]], list[dict]]:
    """Windowed greedy alignment with a per-line confidence report.

    v2 changes vs v1: matching only scans a window of segments ahead of the
    cursor (default 8) instead of every remaining segment, and each line gets a
    confidence score; lines below `flag_below` are flagged as doubtful instead of
    being silently trusted. When segments carry word timestamps, the line start
    is the first matched word's start.
    Returns (pairs, report) where report = [{line, start, segment, score, flagged}].
    """
    lines = [ln for ln in lyric_lines if ln.strip()]
    if not lines or not segments:
        return [], []
    seg_words = [words(s.get("text", "")) for s in segments]
    out: list[tuple[float, str]] = []
    report: list[dict] = []
    cursor = 0
    last_start = 0.0
    for line in lines:
        lw = words(line)
        if not lw:
            continue
        hi = min(cursor + max(1, window), len(segments))  # window ahead of cursor only
        best, best_score = cursor, -1.0
        for i in range(cursor, hi):
            sw = seg_words[i]
            if not sw:
                continue
            overlap = len(set(lw) & set(sw)) / max(1, min(len(lw), len(sw)))
            if overlap > best_score:
                best, best_score = i, overlap
        seg = segments[best]
        seg_start = _time(seg.get("start"))
        seg_end = _time(seg.get("end"))
        if seg_start is None or seg_end is None or seg_end < seg_start:
            # malformed segment timing: never crash; anchor to last known time, always flag
            out.append((last_start, line.strip()))
            report.append({"line": line.strip(), "start": round(last_start, 3), "segment": best,
                           "score": 0.0, "flagged": True})
            cursor = min(best + 1, len(segments) - 1)
            continue
        if best_score <= 0:
            start = seg_start  # no lexical match: segment start, keep time order
        else:
            # word-level start when available: first segment word that matches the line
            start = None
            seg_words_detail = seg.get("words") or []
            lw_set = set(lw)
            for w in filter(_is_word, seg_words_detail):
                if words(w.get("word", "")) and lw_set & set(words(w.get("word", ""))):
                    start = _time(w.get("start"))
                    if start is None:
                        start = seg_start
                    break
            if start is None:
                share = len(lw) / max(1, len(seg_words[best]))
                start = seg_start + min(0.8, share) * (seg_end - seg_start) * 0.5
        out.append((start, line.strip()))
        report.append({"line": line.strip(), "start": round(start, 3), "segment": best,
                       "score": round(max(0.0, best_score), 3),
                       "flagged": best_score < flag_below})
        last_start = start
        cursor = min(best + 1, len(segments) - 1)
    # Enforce non-decreasing timestamps.
    for i in range(1, len(out)):
        if out[i][0] < out[i - 1][0]:
            out[i] = (out[i - 1][0], out[i][1])
            report[i]["start"] = round(out[i][0], 3)
            report[i]["flagged"] = True  # a clamped timestamp is always doubtful
    return out, report


def comparison_words(text: str) -> list[str]:
    """Unicode-aware comparison tokens; public legacy `words()` is unchanged."""
    normalized = unicodedata.normalize("NFKD", (text or "").casefold().replace("’", "'"))
    normalized = "".join(c for c in normalized if not unicodedata.combining(c))
    normalized = normalized.replace("'", "")
    return re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)


def _is_word(entry) -> bool:
    """An empty or damaged word entry is passed over; the line is then timed without it and flagged."""
    return isinstance(entry, dict) and isinstance(entry.get("word", ""), str)


def _time(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _join_contractions(details, text_norms):
    """Join split suffixes only when the segment confirms the full spelling."""
    joined = []
    count = 0
    for detail in filter(_is_word, details):
        word = detail.get("word", "")
        if joined and word.startswith(("'", "’")) and comparison_words(word):
            prev = joined[-1]
            spelling = prev.get("word", "") + word
            if count and comparison_words(spelling) == text_norms[count-1:count]:
                a, b, c, d = map(_time, (prev.get("start"), prev.get("end"),
                                        detail.get("start"), detail.get("end")))
                valid = None not in (a, b, c, d) and 0 <= a < b <= d and a <= c < d
                joined[-1] = {"word": spelling, "start": a if valid else None, "end": d}
                continue
        joined.append(detail)
        count += len(comparison_words(word))
    return joined


def _flatten_transcript(segments: list[dict], warnings: list):
    """One ordered token source per segment, preserving duplicates and order."""
    tokens = []
    for segment_index, segment in enumerate(segments):
        segment_start = _time(segment.get("start"))
        segment_end = _time(segment.get("end"))
        text_norms = comparison_words(segment.get("text", ""))
        details = segment.get("words") or []
        segment_tokens = []
        detail_norms = []
        for detail in _join_contractions(details, text_norms):
            norms = comparison_words(detail.get("word", ""))
            start = _time(detail.get("start"))
            end = _time(detail.get("end"))
            compound = any(mark in detail["word"] for mark in "-‐‑") if norms else False
            measured = ((len(norms) == 1 or compound) and start is not None
                        and end is not None and end > start)
            for part, norm in enumerate(norms):
                detail_norms.append(norm)
                segment_tokens.append({
                    "norm": norm, "start": start, "end": end,
                    "segment_index": segment_index,
                    "token_index": len(segment_tokens),
                    "measured_timer": measured,
                    "part": part, "parts": len(norms),
                    "token_source": "words",
                    "source_consistent": True,
                })
        if details and not segment_tokens and text_norms:
            warnings.append({"segment_index": segment_index,
                             "reason": "word_tokens_unusable_segment_text_fallback"})
            details = []
        if details:
            consistent = detail_norms == text_norms
            if not consistent:
                warnings.append({"segment_index": segment_index,
                                 "reason": "word_segment_text_mismatch"})
            for token in segment_tokens:
                token["source_consistent"] = consistent
        else:
            segment_tokens = [{
                "norm": norm, "start": segment_start, "end": segment_end,
                "segment_index": segment_index, "token_index": i,
                "measured_timer": False,
                "token_source": "segment_text",
                "source_consistent": True,
            } for i, norm in enumerate(text_norms)]
        tokens.extend(segment_tokens)
    return tokens


def _times_heard(tokens: list[dict], line: list[str], start: int) -> int:
    """How often these words come, in order and one after the other, from here to the end."""
    heard = [token["norm"] for token in tokens]
    count, j = 0, start
    while j + len(line) <= len(heard):
        if heard[j:j + len(line)] == line:
            count, j = count + 1, j + len(line)
        else:
            j += 1
    return count


def _lines_at_risk(coming: list[list[str]], tokens: list[dict], word_cursor: int, j: int, heard: int) -> bool:
    """True when timing coming[0] at token j could lose a line. It was heard fewer times than it is sung, so j may
    be any of the first few repeats. Nothing is lost when only its own repeats lie between, or when a line
    between them is heard after j as often as it is still sung, and not before it."""
    repeats = [i for i, line in enumerate(coming) if line == coming[0]]
    between = [line for line in coming[:repeats[len(repeats) - heard]] if line != coming[0]]
    if not between:
        return False
    before = [_times_heard(tokens[:j], line, word_cursor) for line in between]
    after = j + len(coming[0])  # the words this match uses up are gone for the others
    return any(before) or not any(_times_heard(tokens, line, after) >= coming.count(line) for line in between)


def _settled_places(lines: list[list[str]], tokens: list[dict]) -> dict:
    """Where the order of the whole song leaves a line only one possible place.

    Looks at every way to lay the lines, in order, over the words that were heard, and keeps the ways that
    account for the most words. A line is settled when all of those ways put it in the same place. A chorus
    sung four times and heard four times is settled; one heard three times with nothing to tell which is not.
    Returns {line index: (first token, end token)}.
    """
    heard = [token["norm"] for token in tokens]
    size, count = len(heard), len(lines)
    places = []
    for line in lines:
        n = len(line)
        places.append([j for j in range(size - n + 1) if heard[j:j + n] == line] if n else [])
    # before[i][p]: most words the first i lines explain within the first p heard words.
    before = [[0] * (size + 1)]
    for i, line in enumerate(lines):
        row, n, here = before[-1][:], len(line), set(places[i])
        for p in range(1, size + 1):
            row[p] = max(row[p], row[p - 1])
            if p - n in here:
                row[p] = max(row[p], before[-1][p - n] + n)
        before.append(row)
    # after[i][p]: most words the lines from i on explain from heard word p to the end.
    after = [[0] * (size + 1) for _ in range(count + 1)]
    for i in range(count - 1, -1, -1):
        row, n, here = after[i + 1][:], len(lines[i]), set(places[i])
        for p in range(size - 1, -1, -1):
            row[p] = max(row[p], row[p + 1])
            if p in here:
                row[p] = max(row[p], n + after[i + 1][p + n])
        after[i] = row
    best = before[count][size]
    settled = {}
    for i, line in enumerate(lines):
        n = len(line)
        fits = [j for j in places[i] if before[i][j] + n + after[i + 1][j + n] == best]
        left_out = any(before[i][p] + after[i + 1][p] == best for p in range(size + 1))
        if len(fits) == 1 and not left_out:
            settled[i] = (fits[0], fits[0] + n)
    return settled


DEFAULT_WINDOW = 8


def align_ordered(lyric_lines: list[str], segments: list[dict], window: int | None = DEFAULT_WINDOW,
                  flag_below: float = 0.34, warnings: list = None):
    """Align exact ordered word spans with a non-decreasing global word cursor.

    Returns `(matched_pairs, rows)`. Only matched pairs receive LRC timestamps.
    Rows cover every input line, including unmatched and skipped lines. Ambiguous
    or unmatched lines never consume transcript words. A line sung more often than
    it was heard is not matched past other words, because it may be a later repeat. A line heard in more than
    one place is matched only when the order of the whole song leaves it one place. `window` remains measured
    in transcript segments, relative to the segment containing the word cursor. With `window=None` the usual
    window applies, but a line the whole song settles is also found beyond it, and flagged.
    """
    beyond_window = window is None
    if beyond_window:
        window = DEFAULT_WINDOW
    if window < 1:
        raise ValueError("window must be at least 1 segment")
    if warnings is None:
        warnings = []
    tokens = _flatten_transcript(segments, warnings)
    pairs = []
    rows = []
    word_cursor = 0
    settled = _settled_places([comparison_words(raw) for raw in lyric_lines], tokens)
    refused = set()     # spans an earlier repeat was not given
    previous_start = previous_end = None
    last_word_start = None

    def base_row(line_index, raw, status, cursor_before, reasons,
                 candidate_count=0):
        return {"line_index": line_index, "line": raw.strip(), "text": raw.strip(),
                "status": status, "start": None, "end": None, "stamp": None,
                "segment_span": None, "word_span": None, "timing_basis": None,
                "score": 0.0, "flagged": status == "unmatched",
                "reasons": reasons, "cursor_before": cursor_before,
                "cursor_after": word_cursor, "candidate_count": candidate_count}

    for line_index, raw in enumerate(lyric_lines):
        cursor_before = word_cursor
        lyric_norms = comparison_words(raw)
        if not lyric_norms:
            reason = "blank_line" if not raw.strip() else "no_comparison_tokens"
            row = base_row(line_index, raw, "skipped", cursor_before, [reason])
            row["flagged"] = False
            rows.append(row)
            continue
        if not tokens:
            rows.append(base_row(line_index, raw, "unmatched", cursor_before,
                                 ["no_transcript"]))
            continue
        if word_cursor >= len(tokens):
            rows.append(base_row(line_index, raw, "unmatched", cursor_before,
                                 ["transcript_exhausted"]))
            continue

        cursor_segment = tokens[word_cursor]["segment_index"]
        last_segment = min(len(segments) - 1,
                           cursor_segment + window - 1)
        candidates = []
        outside_window = False
        for j in range(word_cursor, len(tokens)):
            e = j + len(lyric_norms)
            if e > len(tokens):
                break
            if tokens[e - 1]["segment_index"] > last_segment:
                outside_window = True
                break
            if [token["norm"] for token in tokens[j:e]] == lyric_norms:
                candidates.append((j, e))

        place = settled.get(line_index)
        by_order = False
        far = False
        if place is not None and place[0] >= word_cursor:
            if len(candidates) > 1 and place in candidates:
                candidates, by_order = [place], True
            elif not candidates and outside_window and beyond_window:
                candidates, by_order, far = [place], True, True

        if not candidates:
            reason = "outside_window" if outside_window else "no_ordered_span_after_cursor"
            rows.append(base_row(line_index, raw, "unmatched", cursor_before, [reason]))
            continue
        if len(candidates) > 1:
            row = base_row(line_index, raw, "unmatched", cursor_before,
                           ["ambiguous_ordered_span"], len(candidates))
            row["candidates"] = [[j, e] for j, e in candidates]
            rows.append(row)
            continue

        j, e = candidates[0]
        # A lone refrain may be just the beginning of the next, longer line.
        if j == word_cursor and line_index + 1 < len(lyric_lines):
            following = comparison_words(lyric_lines[line_index + 1])
            if (len(following) > len(lyric_norms) and following[:len(lyric_norms)] == lyric_norms
                    and [t["norm"] for t in tokens[j:j + len(following)]] == following
                    and tokens[j + len(following) - 1]["segment_index"] <= last_segment
                    and lyric_norms in map(comparison_words, lyric_lines[line_index + 2:])
                    and _times_heard(tokens, lyric_norms, j) == 1):
                rows.append(base_row(line_index, raw, "unmatched", cursor_before,
                                     ["repeat_overlaps_next_line"], 1))
                continue
        # Words were passed over to get here. If this line is sung again later and was not heard
        # every time, the one we found may be the later one. Taking it could lose the lines between.
        maybe_later = False
        if j > word_cursor and not by_order:
            coming = [norms for norms in map(comparison_words, lyric_lines[line_index:]) if norms]
            heard = _times_heard(tokens, lyric_norms, word_cursor)
            maybe_later = coming.count(lyric_norms) > heard
            if maybe_later and _lines_at_risk(coming, tokens, word_cursor, j, heard):
                refused.add((j, e))
                rows.append(base_row(line_index, raw, "unmatched", cursor_before,
                                     ["repeat_may_be_a_later_one"], 1))
                continue
        span = tokens[j:e]
        word_span_reasons = []
        if any(t["token_source"] == "words" and not t["measured_timer"] for t in span):
            word_span_reasons.append("word_timing_invalid")
        if all(token["measured_timer"] for token in span):
            # Every word in the span must carry finite, nonnegative, ordered
            # timing before the span may be certified on word timestamps.
            if span[0]["part"] or span[-1]["part"] + 1 != span[-1]["parts"]:
                word_span_reasons.append("partial_word")
            prev_start = last_word_start
            for token in span:
                ws, we = token["start"], token["end"]
                if ws is None or we is None or ws < 0 or we < ws:
                    word_span_reasons.append("word_timing_invalid")
                    break
                if prev_start is not None and ws < prev_start:
                    word_span_reasons.append("word_timing_unordered")
                    break
                prev_start = ws
            for token in span:
                owner = segments[token["segment_index"]]
                lo, hi = _time(owner.get("start")), _time(owner.get("end"))
                if ((lo is not None and token["start"] < lo)
                        or (hi is not None and token["end"] > hi)):
                    word_span_reasons.append("word_outside_segment")
                    break
            # Keep this independent: a word can overrun both line and segment.
            line_end = span[-1]["end"]
            if any(token["end"] > line_end for token in span[:-1]):
                word_span_reasons.append("word_timing_end_after_line_end")
        if all(token["measured_timer"] for token in span) and not word_span_reasons:
            start, end = span[0]["start"], span[-1]["end"]
            timing_basis = "word"
        else:
            # Malformed word timings are never fully certified: fall back to the
            # segment timing and flag the row with an explicit reason.
            first_segment = segments[span[0]["segment_index"]]
            last = segments[span[-1]["segment_index"]]
            start, end = _time(first_segment.get("start")), _time(last.get("end"))
            timing_basis = "segment"
            if word_span_reasons:
                timing_basis = "segment_fallback"
        if (start is None or end is None or start < 0 or end < start
                or (previous_start is not None and start < previous_start)):
            reason = "backwards_start" if (start is not None and previous_start is not None
                                           and start < previous_start) else "invalid_timing"
            rows.append(base_row(line_index, raw, "unmatched", cursor_before,
                                 [reason], 1))
            continue

        reasons = list(word_span_reasons)
        if far:
            reasons.append("found_after_a_long_gap")
        if timing_basis != "word" and span[0]["token_index"] > 0:
            reasons.append("starts_mid_segment")  # the time is the segment's start, so it is early
        score = 1.0 if timing_basis == "word" else 0.5
        if maybe_later:
            reasons.append("repeat_may_be_a_later_one")
        if (j, e) in refused:
            reasons.append("repeat_may_be_an_earlier_one")
        if len(lyric_norms) == 1:
            score = min(score, 0.33)
            reasons.append("single_word")
        if any(not token["source_consistent"] for token in span):
            score = min(score, 0.33)
            reasons.append("word_source_mismatch")
        if previous_start is not None and lrc_stamp(start) == lrc_stamp(previous_start):
            reasons.append("non_increasing_start")
        if previous_end is not None and end < previous_end:
            reasons.append("ends_before_previous_line")
        flagged = score < flag_below or bool(reasons)
        pairs.append((start, raw.strip()))
        row = base_row(line_index, raw, "matched", cursor_before, reasons, 1)
        row.update({"start": round(start, 3), "end": round(end, 3),
                    "stamp": lrc_stamp(start),
                    "segment_span": [span[0]["segment_index"], span[-1]["segment_index"]],
                    "word_span": [j, e], "timing_basis": timing_basis,
                    "score": round(score, 3), "flagged": flagged,
                    "cursor_after": e})
        rows.append(row)
        word_cursor = e
        if timing_basis == "word":
            last_word_start = span[-1]["start"]
        previous_start, previous_end = start, end
    return pairs, rows


def to_lrc(pairs: list[tuple[float, str]]) -> str:
    # One LRC record per line: embedded newlines would corrupt the file.
    return "".join(f"[{lrc_stamp(t)}]{line.replace(chr(13), ' ').replace(chr(10), ' ')}\n"
                   for t, line in pairs)
