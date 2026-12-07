"""Reading marks typed into the text: pauses, slower or faster phrases, louder words.

    #  ##  #2     a pause after this place: short (0.7 s), long (1.5 s), or that many seconds
    {phrase}      slower and clearer
    [phrase]      faster ([1]-style footnote numbers are left alone)
    ^phrase^      louder, with emphasis

The marks are never spoken. A marked part is synthesized as its own piece, so marking a whole phrase (or the part
between commas) sounds best: F5-TTS cannot change the pace of one word inside a phrase, and a single marked word
is glued to its neighbours.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from .text import Chunk, is_speakable

SLOW, FAST = 0.8, 1.25  # speed factors
LOUD = 1.8  # ≈ +5 dB
SHORT_PAUSE, LONG_PAUSE, MAX_PAUSE = 0.7, 1.5, 10.0

PAUSE = re.compile(r"#(?:#+|\d+(?:[.,]\d+)?)?")
SPANS = {
    "slow": re.compile(r"\{([^{}\n]+)\}"),
    "fast": re.compile(r"\[([^\[\]\n]*[^\W\d_][^\[\]\n]*)\]"),  # needs a letter: «[1]» stays a footnote
    "loud": re.compile(r"\^([^\^\n]+)\^"),
}
MARK_CHARS = re.compile(r"[{}\[\]^#]")


@dataclass(frozen=True)
class _Span:
    start: int  # inner text
    end: int
    kind: str


def pause_seconds(token: str) -> float:
    if token == "#":
        return SHORT_PAUSE
    if token.startswith("##"):
        return LONG_PAUSE
    return min(float(token[1:].replace(",", ".")), MAX_PAUSE)


def has_marks(text: str) -> bool:
    return bool(MARK_CHARS.search(text))


def apply_marks(text: str, chunks: list[Chunk]) -> list[Chunk]:
    """Split the chunks at the marks; each piece gets its speed, loudness and pause. Offsets stay in `text`
    (the marks themselves are left out of every piece), so highlighting while reading still works."""
    if not chunks or not has_marks(text):
        return chunks
    lo, hi = chunks[0].start, chunks[-1].end
    spans: list[_Span] = []
    hidden: list[tuple[int, int, float]] = []  # (start, end, pause after) of every mark character run
    for kind, regex in SPANS.items():
        for m in regex.finditer(text, lo, hi):
            spans.append(_Span(m.start(1), m.end(1), kind))
            hidden += [(m.start(), m.start(1), 0.0), (m.end(1), m.end(), 0.0)]
    for m in PAUSE.finditer(text, lo, hi):
        hidden.append((m.start(), m.end(), pause_seconds(m.group())))
    if not hidden:
        return chunks

    out: list[Chunk] = []
    for chunk in chunks:
        cuts = {chunk.start, chunk.end}
        for a, b, _p in hidden:
            if chunk.start < b and a < chunk.end:
                cuts.update((max(a, chunk.start), min(b, chunk.end)))
        for sp in spans:
            for x in (sp.start, sp.end):
                if chunk.start < x < chunk.end:
                    cuts.add(x)
        points = sorted(cuts)
        pieces: list[Chunk] = []
        extra = 0.0  # pause marks before the first spoken piece of this chunk go after the previous chunk
        for a, b in zip(points, points[1:], strict=False):
            mark = next((h for h in hidden if h[0] <= a and b <= h[1]), None)
            if mark is not None:
                if mark[2] and b == mark[1]:
                    if pieces:
                        pieces[-1] = replace(pieces[-1], pause=pieces[-1].pause + mark[2])
                    elif out:
                        out[-1] = replace(out[-1], pause=out[-1].pause + mark[2])
                    else:
                        extra += mark[2]
                continue
            piece_text = text[a:b]
            speed, gain = 1.0, 1.0
            for sp in spans:
                if sp.start <= a and b <= sp.end:
                    speed *= SLOW if sp.kind == "slow" else FAST if sp.kind == "fast" else 1.0
                    gain *= LOUD if sp.kind == "loud" else 1.0
            if not is_speakable(piece_text):
                continue
            prev = pieces[-1] if pieces else None
            if prev is not None and prev.speed == speed and prev.gain == gain and prev.pause == 0.0:
                pieces[-1] = replace(prev, end=b, text=text[prev.start:b])
            else:
                pieces.append(Chunk(a, b, piece_text, 0.0, chunk.voice, speed, gain))
        if not pieces:
            if out:
                out[-1] = replace(out[-1], pause=out[-1].pause + chunk.pause + extra)
            continue
        # a cut inside a sentence gets the short breath of a comma, unless a pause mark set one
        pieces = [p if p.pause or i == len(pieces) - 1 else replace(p, pause=0.12) for i, p in enumerate(pieces)]
        pieces[-1] = replace(pieces[-1], pause=pieces[-1].pause + chunk.pause)
        out.extend(pieces)
    return [replace(c, text=c.text.strip()) for c in out]


def strip_marks(text: str) -> str:
    """What is left of the marks in a piece's text (stray ones): never spoken."""
    return MARK_CHARS.sub("", PAUSE.sub(" ", text)) if has_marks(text) else text
