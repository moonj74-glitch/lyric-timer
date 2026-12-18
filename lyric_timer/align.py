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
        if best_score <= 0:
            start = seg["start"]  # no lexical match: segment start, keep time order
        else:
            # word-level start when available: first segment word that matches the line
            start = None
            seg_words_detail = seg.get("words") or []
            lw_set = set(lw)
            for w in seg_words_detail:
                if words(w.get("word", "")) and lw_set & set(words(w.get("word", ""))):
                    start = float(w.get("start", seg["start"]))
                    break
            if start is None:
                share = len(lw) / max(1, len(seg_words[best]))
                start = seg["start"] + min(0.8, share) * (seg["end"] - seg["start"]) * 0.5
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


def to_lrc(pairs: list[tuple[float, str]]) -> str:
    return "".join(f"[{lrc_stamp(t)}]{line}\n" for t, line in pairs)
