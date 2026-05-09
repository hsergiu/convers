"""Streaming-pipeline utilities.

The Phase-3 latency win comes from sentence-level streaming: LLM tokens
buffer until a sentence boundary, the sentence is handed to a streaming
TTS, the TTS audio chunks start playing while the LLM is still generating.
This module owns the sentence-detection logic — kept separate from the
LLM/TTS providers so all backends share the same boundary policy.

Sentence boundary policy (per `MODULARIZATION_PLAN.md` §14.2 caveat —
"sentence-level, not word-level — XTTS-v2 in particular produces choppy
prosody on sub-clause input"):

* Any of ``. ! ? …`` followed by whitespace or end-of-buffer ends a sentence.
* If the buffer grows past ``flush_word_count`` without one of those, force
  a flush so the TTS doesn't sit waiting for a never-arriving period (model
  outputs without trailing punctuation, code/URLs, etc.).
"""

from __future__ import annotations

import re
from typing import List

# Multilingual sentence-end set: ASCII period/!/?, ellipsis, plus Romanian
# `?!` ordering and Spanish/French question/exclamation.
_SENTENCE_END = re.compile(r"[\.!?…¡¿]+(?=\s|$)", re.UNICODE)


class SentenceBuffer:
    """Accumulate token deltas, hand back complete sentences as they form."""

    def __init__(self, *, flush_word_count: int = 24) -> None:
        if flush_word_count < 4:
            raise ValueError("flush_word_count must be >= 4")
        self._buf: str = ""
        self._flush_word_count = flush_word_count

    # --- Mutation ---------------------------------------------------------

    def feed(self, fragment: str) -> None:
        if fragment:
            self._buf += fragment

    # --- Drains -----------------------------------------------------------

    def drain_complete(self) -> List[str]:
        """Return any sentences fully formed so far. Buffer keeps the rest."""

        out: List[str] = []
        while True:
            match = _SENTENCE_END.search(self._buf)
            if match:
                end = match.end()
                # Eat the trailing whitespace separator if present so the
                # next sentence doesn't lead with a space.
                while end < len(self._buf) and self._buf[end].isspace():
                    end += 1
                sentence = self._buf[:end].strip()
                self._buf = self._buf[end:]
                if sentence:
                    out.append(sentence)
                continue

            # No punctuation — force-flush after enough words to avoid
            # gaps in TTS output (per §14.2). Cut at a word boundary near
            # ``flush_word_count`` rather than slicing mid-token.
            words = self._buf.split()
            if len(words) >= self._flush_word_count * 2:
                first = words[: self._flush_word_count]
                cut_text = " ".join(first)
                # Walk the original buffer to find the matching boundary so
                # we keep punctuation/whitespace stripping consistent.
                idx = _word_boundary(self._buf, len(first))
                sentence = self._buf[:idx].strip()
                self._buf = self._buf[idx:]
                if sentence:
                    out.append(sentence)
                else:
                    # Defensive: if walk failed, treat the joined-words as
                    # canonical. Cannot recurse here without risk of infinite
                    # loop — eat whatever ``cut_text`` represents.
                    out.append(cut_text)
                    self._buf = ""
                continue
            break
        return out

    def drain_all(self) -> List[str]:
        """Return everything still in the buffer (use at end-of-stream)."""

        out = self.drain_complete()
        rest = self._buf.strip()
        if rest:
            out.append(rest)
            self._buf = ""
        return out

    @property
    def buffered(self) -> str:
        return self._buf


def _word_boundary(text: str, n_words: int) -> int:
    """Return the byte index just past the n-th word in ``text``."""

    if n_words <= 0:
        return 0
    seen = 0
    in_word = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if in_word:
                seen += 1
                if seen == n_words:
                    return i
                in_word = False
        else:
            in_word = True
    return len(text)


# Markdown line-prefix markers stripped when at line start. Matched at
# the offset passed to ``re.match`` (Python anchors there implicitly).
# ``* `` bullets are matched here (NOT just dropped via the inline ``*``
# strip) so the trailing space is consumed too — otherwise a stripped
# ``*`` leaves behind a stray leading space on the line.
_LINE_PREFIX_RE = re.compile(
    r"[ \t]*("
    r"#+[ \t]+"          # ATX headers
    r"|[-+*][ \t]+"      # unordered list (-, +, *)
    r"|\d+[.)][ \t]+"    # ordered list (1. , 1))
    r"|>[ \t]+"          # blockquote
    r")"
)

# Characters that could begin a line-prefix marker. Any other character
# at line-start lets us short-circuit the carry/lookahead.
_LINE_PREFIX_STARTERS = frozenset("#-+*>0123456789 \t")

# Inline markers stripped anywhere in the line. ``_`` is intentionally
# excluded — too high a chance of legitimate use (filenames, identifiers).
_INLINE_MARKERS = frozenset("*`")


class MarkdownStripper:
    """Streaming-safe filter that strips markdown markers from voice output.

    Removes bullet/header/quote line prefixes, fenced-code fences, and
    inline emphasis markers (``*``, ``**``, `` ` ``). Em-dashes, ellipses,
    underscores, and ordinary punctuation pass through unchanged. Bare
    ``\r`` is dropped (normalised to nothing; ``\r\n`` becomes ``\n``).
    Note: ``*`` and `` ` `` are dropped *unconditionally* — content like
    ``"5 * 3"`` (dictated multiplication) loses the ``*``. The persona
    forbids those characters in voice output anyway, so this trade-off
    is intentional.

    Why this exists: the voice persona instructs the LLM to "speak only
    words — no markdown, bullets, headers, code, or symbols like * # or
    `". When the LLM violates that rule (Qwen3 occasionally does on
    instructional questions), markdown formatting eats the 150-token
    voice cap and the response ends mid-sentence. Stripping markdown
    server-side keeps the rule enforced without losing tokens to
    formatting and without raising the cap (which would push past the
    sub-2s first-audio target).

    Streaming contract: ``feed()`` may be called many times with
    arbitrary substrings (a single ``**`` or ``1.`` may straddle two
    calls); ``flush()`` returns any carry remaining at end-of-stream.
    """

    def __init__(self) -> None:
        self._carry = ""
        self._line_start = True
        self._markdown_seen = False

    @property
    def markdown_seen(self) -> bool:
        """True if any markdown marker has been observed since construction."""

        return self._markdown_seen

    def feed(self, text: str) -> str:
        """Accept new tokens, return the cleaned text safe to emit downstream."""

        if not text:
            return ""
        return self._process(self._carry + text, end=False)

    def flush(self) -> str:
        """Drain any held carry at end-of-stream.

        Also resets the line-start flag so the same stripper can be
        re-used across LLM rounds — the next ``feed()`` is treated as
        starting at a logical beginning-of-line. ``markdown_seen`` is
        intentionally NOT reset; it's a turn-level signal.
        """

        out = self._process(self._carry, end=True)
        self._carry = ""
        self._line_start = True
        return out

    def _process(self, buf: str, *, end: bool) -> str:
        out: List[str] = []
        i = 0
        n = len(buf)
        while i < n:
            if self._line_start:
                # Collapse adjacent newlines. We just emitted ``\n`` (or
                # we're at start-of-stream); a second ``\n`` is the
                # ``\n\n`` paragraph break the LLM uses for visual emphasis.
                # Voice has no paragraph concept, but each extra newline
                # costs a token in BOTH the LLM output budget AND the
                # next-turn assistant-history context. Dropping them keeps
                # the saved transcript clean and stops the pattern from
                # being reinforced in future replies. ``markdown_seen``
                # is intentionally NOT set — paragraph breaks aren't
                # markdown, just persona drift.
                if buf[i] == "\n":
                    i += 1
                    continue
                # Quick reject: if the next non-whitespace character cannot
                # start a line-prefix marker, no need to carry. Emits
                # leading whitespace (if any) along with the rest of the
                # line. Without this fast path, ordinary first tokens
                # would block on the lookahead and delay first-audio.
                j = i
                while j < n and buf[j] in " \t":
                    j += 1
                if j >= n:
                    # All whitespace and no non-ws yet — wait for more
                    # unless we're at end-of-stream.
                    if end:
                        out.append(buf[i:j])
                        i = j
                        self._line_start = False
                        continue
                    self._carry = buf[i:]
                    return "".join(out)
                if buf[j] not in _LINE_PREFIX_STARTERS:
                    out.append(buf[i:j])
                    i = j
                    self._line_start = False
                    continue
                # Could be a marker — try to match it fully.
                m = _LINE_PREFIX_RE.match(buf, i)
                if m:
                    self._markdown_seen = True
                    i = m.end()
                    self._line_start = False
                    continue
                # Possible-but-incomplete marker (e.g. ``"#"`` waiting
                # for the trailing space). Hold and wait for more, but
                # only if we don't have enough chars to decide.
                if not end and (n - i) <= 8:
                    self._carry = buf[i:]
                    return "".join(out)
                # At end-of-stream with an unmatched marker-only prefix
                # (``#``, ``-``, ``+``, ``>``, ``*``, possibly with
                # whitespace), no trailing space ever arrived. Drop the
                # marker chars rather than leak them as content. Digits
                # are NOT dropped — ``1`` at EOF is more often legitimate
                # content than a list marker. Without this, a final
                # token like ``"#"`` slipped through verbatim.
                if end:
                    k = i
                    while k < n and buf[k] in "#-+>* \t":
                        k += 1
                    if k > i:
                        self._markdown_seen = True
                        i = k
                        continue
                # Enough chars to know it's not a marker.
                self._line_start = False
            ch = buf[i]
            if ch == "\r":
                # Drop bare CR; CRLF collapses to LF on the next iter.
                i += 1
                continue
            if ch == "\n":
                out.append(ch)
                self._line_start = True
                i += 1
                continue
            if ch in _INLINE_MARKERS:
                self._markdown_seen = True
                i += 1
                continue
            out.append(ch)
            i += 1
        self._carry = ""
        return "".join(out)


__all__ = ["SentenceBuffer", "MarkdownStripper"]
