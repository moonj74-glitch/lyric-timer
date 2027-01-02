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
lyric-timer ... --run --stem 'C:\...\Song vocal.wav' --json
```

The first command is preview: no model run and no files written. The second writes
a new `.lrc` plus sidecar. Paths must be absolute local paths on `C:\` outside OneDrive; the output and its
sidecar must not exist.

### How the lines are matched

- The whole lyric sheet is lined up with everything that was heard, in order, all at once. A word that was
  heard a little differently still counts, so one misheard word does not lose a line.
- A chorus is timed each time it is sung. Title, credits, "(Solo)" and other lines nobody sings get no time.
- **No guessing.** When a line fits in two places about equally well, such as a hook sung four times and heard
  three times, or a chorus the singer repeats although the sheet has it once, it gets no time
  (`more_than_one_place`). When the lines around it settle which one is meant, it gets that time, and a note says where
  the extra singing was heard, because that one has no caption. In made-up songs every extra chorus line was told
  or marked when all words were heard right. With one word in ten wrong, 1 line in 11 was missed, and with one in five wrong,
  about 1 in 5. So listen to the end of a song that repeats more than its sheet. A line with fewer than half its words heard gets none
  either (`few_of_its_words_heard`, or `not_heard`).
- A line gets the time of its first word. If that word was heard as something else, the unclear word just before
  counts; if it was not heard at all, the line is flagged (`first_word_not_heard`) because its time may be late.
- Also flagged: fewer than two thirds of the words heard (`some_words_not_heard`), a stray word of the line far
  from the others (`pause_inside_the_line`), one-word lines, and every doubt about the timing itself.
- A doubt about the first word is flagged too: it could be the last word of the line before
  (`first_word_may_end_the_line_before`), another word of the line was heard just before it
  (`one_of_its_words_just_before`), or two or more other words came after it (`other_words_after_the_first`).
- "7" on the sheet and "seven" in what was heard count as the same word (zero to twenty).
- **Not perfect yet.** When the singer repeats a chorus that is not on the sheet again **and** some of its words are
  heard wrong, a line can get the time of the other singing with no flag. In made-up songs like that it was about 1
  line in 200 to 1 in 60, and about 1 in 30 when a quarter of all words were wrong. Write a repeated chorus out on the
  sheet, or check those lines by ear. In songs sung as written it was none to 1 in 600.
- A first word that lasts longer than 1.5 seconds is flagged (`first_word_very_long`): a pause before the line is often
  counted as part of it, and then the time is too early.
- A line that the speech program "heard" after the end of the song gets no time (`invalid_timing`). A time written in the
  words themselves, such as `[01:00.00]`, goes into the caption file with round brackets, or players would take it for a second time.
- `heard_share` in the sidecar says how much of each line was heard.
- `--window` is still accepted so that older commands run, but does nothing. The older line-by-line matcher stays
  in the package as `align_ordered()` for code that uses it.

### Outputs

- Lines without a time get **no LRC row and no made-up timestamp**. Blank or punctuation-only lines are `skipped`.
- Every word is timed (`--words`, on since January 1, 2027). Measured that day on Jason's PC against the caption files
  of three of his songs: 161 of 165 timed lines were within 1.5 seconds, 137 within half a second, and 2 were further
  off without a flag. With `--no-words` only 107 of 169 were within 1.5 seconds, so every line it times is flagged
  (`no_word_timing`). Captions show when words appear, not the exact moment they are sung.
- A matched span uses `timing_basis: "word"` only when every token has measured word timing; otherwise it explicitly
  uses `"segment"` timing. Asking for word timing does not prove word data exists or is right.
- One-word lines are always flagged and their confidence is capped at `0.33`. A line that begins in the middle of
  a segment gets the segment's start, which is early, and is flagged (`starts_mid_segment`). Backwards timestamps
  are rejected, not clamped. Word/segment text mismatches are flagged. LRC formatting rounds total centiseconds
  before splitting minutes/seconds, so `59.999` becomes `01:00.00`, never invalid `00:60.00`.
- Comparison normalization handles Unicode case/accents and canonicalizes apostrophes
  for matching (`ain't` / `aint`, `café` / `cafe`). The legacy public `words()` and
  `align()` / `align_verbose()` wrappers remain unchanged for compatibility; the CLI
  uses `align_song()`.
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

## A vocal stem that begins later than the song

With `--stem`, the program compares the stem with the song given in `--audio` and finds where the stem begins. If a
program cut the silence off the front, every time is moved to the song's own clock and the run says by how much. If the
two fit nowhere clearly and their lengths differ by more than half a second, every line is marked for checking by ear.
