"""Where in the song does a vocal stem begin? Some programs cut the silence off the front of a stem, and then every
time found in it is too early for the song.

Claude (claude-opus-5-6), 2027-01-01. The stem is part of the mix, so the two sounds fit each other at one place only.
"""
from __future__ import annotations

import transcriber as t

SAME_LENGTH = 0.5   # seconds
NO_SHIFT = 0.05
STEP = 4            # 16,000 samples a second are more than this needs


def offset(song, stem):
    """Seconds from the start of the song to the start of the stem, or None when they fit nowhere clearly."""
    import numpy as np
    song, stem = (np.asarray(x, dtype=np.float32) for x in (song, stem))
    song, stem = (x[:len(x) // STEP * STEP].reshape(-1, STEP).mean(axis=1) for x in (song, stem))
    if not song.any() or not stem.any():
        return None
    size = 1 << (len(song) + len(stem)).bit_length()
    fit = np.abs(np.fft.irfft(np.fft.rfft(song, size) * np.conj(np.fft.rfft(stem, size)), size))
    best, rate = int(fit.argmax()), 16000 // STEP
    peak = float(fit[best])
    around = np.arange(best - rate // 10, best + rate // 10 + 1) % size
    fit[around] = 0
    if peak < 0.05 * float(np.linalg.norm(song) * np.linalg.norm(stem)) or peak < 1.5 * float(fit.max()):
        return None
    return (best if best < len(song) else best - size) / rate


def place_in_song(audio, stem, segments: list, warnings: list) -> bool:
    """Moves the times in segments from the stem's clock to the song's. True when the lines need a mark instead."""
    try:
        long, short = t.probe(audio), t.probe(stem)
        found = offset(t.read_audio(audio, 0, long), t.read_audio(stem, 0, short))
    except (ImportError, OSError, ValueError, MemoryError) as exc:
        warnings.append(f"The stem was not compared with the song ({exc}). Check one early line by ear.")
        return True
    if found is None:
        differ = abs(long - short) > SAME_LENGTH
        if differ:
            warnings.append(f"The stem lasts {short:.1f} s and the song {long:.1f} s, and where the stem begins in the "
                            "song could not be found. All times may be off by the same amount.")
        return differ
    if abs(found) > NO_SHIFT:
        for segment in segments:
            for part in [segment, *(segment.get("words") or [])]:
                for key in ("start", "end"):
                    if part.get(key) is not None:
                        part[key] += found
        warnings.append(f"The stem begins {found:.2f} s into the song, so every time was moved by that much.")
    return False
