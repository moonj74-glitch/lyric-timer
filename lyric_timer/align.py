"""Align plain lyrics to a Whisper segment list and emit an approximate .lrc.

Pure functions only — no model, no audio, no network — so tests need no assets.
Timings are approximate by design: without word-level timestamps, each lyric line
gets the start of the segment it best matches, spread inside the segment by word count.
"""
from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9']+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def lrc_stamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    m = int(seconds // 60)
    s = seconds - m * 60
    return f"{m:02d}:{s:05.2f}"


def align(lyric_lines: list[str], segments: list[dict]) -> list[tuple[float, str]]:
    """Return [(start_seconds, line)] for each non-empty lyric line, in order.

    segments: [{'start': float, 'end': float, 'text': str}] from faster-whisper.
    Greedy best-overlap assignment; a line with no overlap keeps its neighbours' order
    by falling back to the closest segment in time.
    """
    lines = [ln for ln in lyric_lines if ln.strip()]
    if not lines or not segments:
        return []
    seg_words = [words(s.get("text", "")) for s in segments]
    out: list[tuple[float, str]] = []
    cursor = 0  # segments are in time order; never assign backwards
    for line in lines:
        lw = words(line)
        if not lw:
            continue
        best, best_score = cursor, -1.0
        for i in range(cursor, len(segments)):
            sw = seg_words[i]
            if not sw:
                continue
            overlap = len(set(lw) & set(sw)) / max(1, min(len(lw), len(sw)))
            if overlap > best_score:
                best, best_score = i, overlap
        seg = segments[best]
        if best_score <= 0:
            start = seg["start"]  # no lexical match: segment start, keep time order
        else:
            # Spread the line inside the segment by its share of the segment's words.
            share = len(lw) / max(1, len(seg_words[best]))
            start = seg["start"] + min(0.8, share) * (seg["end"] - seg["start"]) * 0.5
        out.append((start, line.strip()))
        cursor = min(best + 1, len(segments) - 1)
    # Enforce non-decreasing timestamps.
    for i in range(1, len(out)):
        if out[i][0] < out[i - 1][0]:
            out[i] = (out[i - 1][0], out[i][1])
    return out


def to_lrc(pairs: list[tuple[float, str]]) -> str:
    return "".join(f"[{lrc_stamp(t)}]{line}\n" for t, line in pairs)
