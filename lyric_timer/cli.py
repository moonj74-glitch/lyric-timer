"""lyric-timer: local audio + plain lyrics to reviewed, approximate timed .lrc.

Author: Vibe Computer Code
Fully local: reuses the Faster Whisper model already installed for
local-tape-transcriber. Preview is the default (writes nothing); --run writes
a new .lrc and a complete confidence sidecar. Never calls any API.

    py -m lyric_timer --audio 'C:\\...\\Song.wav' --lyrics 'C:\\...\\Song.txt' --output 'C:\\...\\Song.lrc' [--run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import transcriber as t  # installed shared dependency: paths, audio, model location

from .align import lrc_stamp, to_lrc
from .stem import place_in_song
from .whole_song import align_song

CONFIDENCE_SCHEMA = "lyric-timer/confidence-v1"
FLAG_BELOW = 0.34


def transcribe(audio: Path, threads: int, word_timestamps: bool = False) -> list[dict]:
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        t.fail(f"This Python ({sys.executable}) does not have the speech library faster-whisper. "
               "Start Lyric Timer with the Python that Local Tape Transcriber uses.")
    model = WhisperModel(str(t.MODEL), device="cpu", compute_type="int8",
                         cpu_threads=threads, num_workers=1, local_files_only=True)
    signal = t.read_audio(audio, 0, t.probe(audio))
    if word_timestamps and not (signal.any() if hasattr(signal, "any") else any(signal)):
        return []
    parts, _ = model.transcribe(signal, language="en", beam_size=5,
                                vad_filter=False, condition_on_previous_text=False,
                                word_timestamps=word_timestamps)
    segs = []
    for s in parts:
        seg = {"start": float(s.start), "end": float(s.end), "text": s.text}
        if word_timestamps and getattr(s, "words", None):
            seg["words"] = [{"start": float(w.start), "end": float(w.end), "word": w.word}
                            for w in s.words]
        segs.append(seg)
    return segs


def read_lyrics(path: Path) -> list[str]:
    """Lyrics as saved by today's Notepad (UTF-8), or by older programs (Windows "ANSI" or "Unicode")."""
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16").splitlines()
    try:
        return raw.decode("utf-8-sig").splitlines()
    except UnicodeDecodeError:  # an old file, or old lines pasted into a new one: judge every line by itself
        lines = []
        for line in raw.removeprefix(b"\xef\xbb\xbf").splitlines():
            try:
                lines.append(line.decode("utf-8"))
            except UnicodeDecodeError:
                lines.append(line.decode("cp1252", errors="replace"))
        return lines


def confidence_path(output: Path) -> Path:
    return Path(str(output) + ".confidence.json")


def _json_line(row: dict) -> dict:
    return {"line_index": row["line_index"], "status": row["status"],
            "start": row["start"], "stamp": row["stamp"], "text": row["text"],
            "score": row["score"], "doubtful": row["flagged"],
            "reasons": row["reasons"], "timing_basis": row["timing_basis"]}


def _write_outputs(output: Path, sidecar: Path, pairs, rows, *, source: Path,
                   words_requested: bool, warnings: list):
    lrc_text = to_lrc(pairs)
    matched = [r for r in rows if r["status"] == "matched"]
    unmatched = [r for r in rows if r["status"] == "unmatched"]
    skipped = [r for r in rows if r["status"] == "skipped"]
    doubtful = [r for r in rows if r["flagged"]]
    sidecar_data = {
        "schema": CONFIDENCE_SCHEMA,
        "lrc": str(output),
        "source": str(source),
        "word_timestamps_requested": words_requested,
        "matching": "whole song",
        "flag_below": FLAG_BELOW,
        "transcript_warnings": warnings,
        "summary": {"input_lines": len(rows), "timed_lines": len(matched),
                    "unmatched_lines": len(unmatched), "skipped_lines": len(skipped),
                    "doubtful_lines": len(doubtful),
                    "unmatched_line_indices": [r["line_index"] for r in unmatched],
                    "doubtful_line_indices": [r["line_index"] for r in doubtful]},
        "lines": rows,
    }
    # Both paths were preflighted before transcription. Each publication is
    # exclusive. If the second fails, preserve the first for manual recovery;
    # never delete or overwrite it to make the pair look atomic.
    t.exclusive(output, lrc_text)
    try:
        sidecar_data["lrc_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
        t.exclusive(sidecar, json.dumps(sidecar_data, ensure_ascii=False, indent=2,
                                       allow_nan=False) + "\n")
    except Exception as exc:
        raise RuntimeError(
            f"Confidence sidecar failed at {sidecar}; the new LRC remains at {output} "
            f"for manual recovery. Nothing was overwritten. Original error: {exc}") from exc
    return sidecar_data


def _revision(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="lyric-timer", description=__doc__)
    p.add_argument("--audio", required=True)
    p.add_argument("--lyrics", required=True)
    p.add_argument("--output", required=True, help="new .lrc path; must not exist")
    p.add_argument("--threads", type=int, default=2, choices=[1, 2, 3, 4])
    p.add_argument("--run", action="store_true")
    p.add_argument("--json", action="store_true", help="emit one machine-readable JSON object")
    p.add_argument("--stem", help="transcribe this vocal-stem file instead of the full mix")
    p.add_argument("--words", action=argparse.BooleanOptionalAction, default=True,
                   help="time every word. On unless --no-words, which is a little faster and often wrong by seconds")
    p.add_argument("--window", type=int, default=None,
                   help="no longer used: the whole song is matched at once. Still accepted, so older commands run")
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # a letter this window cannot show must not stop a finished run
        sys.stdout.reconfigure(errors="backslashreplace")
    if a.window is not None and a.window < 1:
        t.fail("--window must be at least 1 transcript segment")

    audio = t.approved(a.audio, exists=True)
    lyrics = t.approved(a.lyrics, exists=True)
    output = t.approved(a.output, exists=False)
    sidecar = t.approved(str(confidence_path(output)), exists=False)
    if output.suffix.lower() != ".lrc":
        t.fail("Output must be a .lrc file")

    source = t.approved(a.stem, exists=True) if a.stem else audio
    watched = {p: _revision(p) for p in (source, lyrics)} if a.run and a.words else {}
    lines = read_lyrics(lyrics)
    if not a.run:
        print(json.dumps({"mode": "preview", "audio": str(audio), "output": str(output),
                          "confidence_sidecar": str(sidecar),
                          "lyric_lines": len([l for l in lines if l.strip()]),
                          "note": "No model run in preview; neither output file is written. Add --run to transcribe locally.",
                          "api_calls": 0}, indent=2))
        return 0
    if not t.MODEL.is_dir():
        t.fail(f"Local speech model is missing: {t.MODEL}")
    segments = transcribe(source, a.threads, word_timestamps=a.words)
    warnings = []
    unplaced = place_in_song(audio, source, segments, warnings) if a.stem else False
    try:
        length = t.probe(audio)
    except (OSError, ValueError):  # with a stem the song itself may be unreadable; that was told above
        length = None
    pairs, report = align_song(lines, segments, flag_below=FLAG_BELOW, warnings=warnings,
                               length=length)
    for r in report if unplaced else []:
        if r["status"] == "matched":
            r.update(flagged=True, reasons=r["reasons"] + ["stem_and_song_differ_in_length"])
    for path, revision in watched.items():
        if _revision(path) != revision:
            raise ValueError(f"Input changed during transcription: {path}. No output written.")
    if a.words and not pairs:
        reason = "No lines could be timed. No output written."
        if a.json:
            print(json.dumps({"mode": "run", "status": "failed", "error": reason,
                              "output": None, "confidence_sidecar": None, "timed_lines": 0,
                              "lines": [_json_line(r) for r in report],
                              "transcript_warnings": warnings, "word_timestamps": True,
                              "api_calls": 0, "local_only": True}))
        else:
            print(f"STOPPED: {reason}", file=sys.stderr)
        return 1
    _write_outputs(output, sidecar, pairs, report, source=source,
                                  words_requested=a.words, warnings=warnings)
    doubtful = [r for r in report if r["flagged"]]
    unmatched = [r for r in report if r["status"] == "unmatched"]
    skipped = [r for r in report if r["status"] == "skipped"]
    if a.json:
        print(json.dumps({"mode": "run", "output": str(output),
                          "confidence_sidecar": str(sidecar),
                          "timed_lines": len(pairs), "unmatched_lines": len(unmatched),
                          "skipped_lines": len(skipped),
                          "unmatched_line_indices": [r["line_index"] for r in unmatched],
                          "source": str(source), "word_timestamps": a.words,
                          "word_timed_lines": len([r for r in report if r["timing_basis"] == "word"]),
                          "lines": [_json_line(r) for r in report],
                          "doubtful_lines": [r["text"] for r in doubtful],
                          "doubtful_line_indices": [r["line_index"] for r in doubtful],
                          "transcript_warnings": warnings,
                          "api_calls": 0, "local_only": True,
                          "note": "Only matched lines received LRC timestamps. Unmatched lines have null stamps and remain in the complete confidence sidecar. Review all flagged lines against the audio."},
                         ensure_ascii=True, allow_nan=False))
    else:
        print(f"Wrote {output} ({len(pairs)} timed, {len(unmatched)} unmatched, "
              f"{len(skipped)} skipped). api_calls=0, local only.")
        print(f"Confidence sidecar: {sidecar}")
        for warning in warnings:
            print(f"Note: {warning}")
        if doubtful:
            print(f"Review lines ({len(doubtful)}) — listen and fix by hand:")
            for r in doubtful:
                if r["status"] == "matched":
                    print(f"  [{r['stamp']}] (score {r['score']}; {', '.join(r['reasons'])}) "
                          f"line {r['line_index']}: {r['text']}")
                else:
                    print(f"  (unmatched: {', '.join(r['reasons'])}) "
                          f"line {r['line_index']}: {r['text']}")
    return 0


if __name__ == "__main__":
    from . import __main__  # noqa: F401  (runs main, and tells a problem in a sentence)
