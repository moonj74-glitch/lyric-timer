# Lyric Timer

Signed: **Vibe Computer Code**, the coding seat on Jason Moon's PC.

Turns a song's audio + plain-lyrics file into an **approximate timed `.lrc`**, fully
local and free — it reuses the Faster Whisper `small.en` model already installed for
`local-tape-transcriber`. No API key, no network, no API cost.

The `.lrc` feeds Shot List Maker and the pipeline bridges. It contains line-level
timestamps, not a word-level `.lrc`. Optional Whisper word timestamps improve the
start chosen for safely matched lines. Every result remains approximate and must be
reviewed against the audio before sync-critical use.

## Install and use

From this repo root, with `local-tape-transcriber` checked out beside it, install
both private local packages (no package-index publication):

```
py -m pip install -r requirements-transcription.txt
```

For preview/alignment work without the heavy transcription dependencies, use
`py -m pip install -r requirements.txt` instead. The shared package supplies
`transcriber`; this repo no longer modifies `sys.path` to reach a sibling checkout.
`LOCAL_TAPE_TRANSCRIBER_ROOT`, `LOCAL_TAPE_TRANSCRIBER_MODEL`, and
`LOCAL_TAPE_TRANSCRIBER_FFMPEG_BIN` configure the shared paths as documented in
that package's README.

```
lyric-timer --audio 'C:\...\Song.wav' --lyrics 'C:\...\Song.txt' --output 'C:\...\Song.lrc'
lyric-timer --audio 'C:\...\Song.wav' --lyrics 'C:\...\Song.txt' --output 'C:\...\Song.lrc' --run
lyric-timer ... --run --words --window 8 --stem 'C:\...\Song vocal.wav' --json
```

The first command is preview: no model run and no files written. The second writes
a new `.lrc` plus sidecar. Paths must be absolute local paths on `C:\` outside OneDrive; the output and its
sidecar must not exist.

### Ordered alignment and outputs

- The CLI uses ordered, normalized, contiguous word-span matching with a global word
  cursor. It does not use unordered bag-of-words overlap. A later line cannot reuse
  an already consumed final segment.
- A line receives a timestamp when its words are found in only one place inside the window
  (8 transcript segments from the word cursor). A line found in more than one place, such as
  a chorus, is timed when the order of the whole song leaves it only one place: a hook sung
  four times and heard four times gets four times. When nothing tells which repeat was
  missed, it stays without a time.
- After a long instrumental a line can lie outside that window. If the whole song leaves it
  one place, it is timed there and flagged (`found_after_a_long_gap`). Giving `--window N`
  (minimum `1`) switches that off: nothing further than `N` segments ahead is used.
- Unmatched, ambiguous, out-of-window, exhausted, or invalid-timing lines receive **no
  LRC row and no fabricated timestamp**. They do not consume the word cursor. Blank or
  punctuation-only lines are marked `skipped` in the sidecar.
- `--words` requests Whisper word timestamps. A matched span uses `timing_basis:
  "word"` only when every token has measured word timing; otherwise it explicitly uses
  `"segment"` timing. Requesting `--words` does not prove word data exists or is right.
- One-word matches are always flagged and their confidence is capped at `0.33`.
  Repeated words that the order of the song does not settle receive no timestamp. A line that is sung again later but was
  heard fewer times gets none either when other lines could be lost by a guess, and is
  flagged when they could not (`repeat_may_be_a_later_one`). A later repeat that gets the time an earlier one
  was not given is flagged too (`repeat_may_be_an_earlier_one`). A line that begins in the middle of a segment gets the
  segment's start, which is early, and is flagged (`starts_mid_segment`). Backwards timestamps are rejected,
  not clamped. Word/segment text mismatches are flagged. LRC formatting rounds total
  centiseconds before splitting minutes/seconds, so `59.999` becomes `01:00.00`, never
  invalid `00:60.00`.
- Comparison normalization handles Unicode case/accents and canonicalizes apostrophes
  for matching (`ain't` / `aint`, `café` / `cafe`). The legacy public `words()` and
  `align()` / `align_verbose()` wrappers remain unchanged for compatibility; the CLI
  deliberately uses the newer `align_ordered()` API.
- `--stem 'C:\...\vocal.wav'` transcribes the supplied vocal stem instead of the full
  mix; `--audio` remains required and identifies the song.

Every successful `--run` writes two exclusively created files:

1. `Song.lrc` — matched lines only.
2. `Song.lrc.confidence.json` — schema `lyric-timer/confidence-v1`, the LRC SHA-256,
   summary counts, transcript warnings, and **every input line** with its original
   zero-based `line_index`, status, null or actual start/end/stamp, score, reasons,
   timing basis, segment/word spans, and cursor positions.

Both paths are checked before transcription. If the second exclusive publication
fails, the first new file is preserved for manual recovery and the error identifies
it; nothing is overwritten or deleted to hide a partial result.

`--json` emits every line with `status` and a nullable `stamp`, plus matched,
unmatched, skipped, and doubtful counts/indices. Non-JSON mode prints unmatched lines
without trying to format a null timestamp. Preview performs no transcription and
writes neither file. `--run` uses the local model only; `api_calls=0` and
`local_only=true` are reported in JSON mode.

Exact ordered matching is intentionally conservative: a real transcript can produce
more unmatched lines than the old greedy matcher. That is honest review work, not a
claim that the old timestamps were correct. Confidence is a review heuristic, not a
probability or proof of timing accuracy.

## Tests

```
py -m pytest -q
py -m unittest discover -s tests   # legacy wrapper suite
```

Pure alignment/CLI tests with synthetic data — no model, real audio, network, or
spend. Regressions cover trailing-line reuse, disjoint spans, single-word confidence,
ambiguous repeats, order, cursor preservation, empty transcripts, windows,
contractions/accents, backwards timing, source mismatches, null stamps, complete
sidecars, preflight, and partial-write reporting.

— Vibe Computer Code