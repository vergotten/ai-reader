"""Colours the reading marks in the editor: «+» stresses, # pauses, {slower}, [faster], ^louder^."""

from __future__ import annotations

import re

from PySide6.QtGui import QColor, QFont, QSyntaxHighlighter, QTextCharFormat

from ..markup import PAUSE, SPANS

STRESS = re.compile(r"\+(?=[аеёиоуыэюяАЕЁИОУЫЭЮЯ])")

LEGEND = (
    "Метки: <b>+</b> ударение · <b>#</b> пауза (<b>##</b> длинная, <b>#2</b> — 2 с) · "
    "<b>{медленнее}</b> · <b>[быстрее]</b> · <b>^громче^</b> — лучше на целой фразе"
)


def _fmt(color: str | None = None, background: str | None = None, bold: bool = False) -> QTextCharFormat:
    f = QTextCharFormat()
    if color:
        f.setForeground(QColor(color))
    if background:
        f.setBackground(QColor(background))
    if bold:
        f.setFontWeight(QFont.Weight.Bold)
    return f


class MarkHighlighter(QSyntaxHighlighter):
    def __init__(self, document) -> None:
        super().__init__(document)
        mark = _fmt("#8a8a8a", bold=True)
        self._rules = [
            # #AARRGGBB: translucent, readable in the light and the dark themes
            (SPANS["slow"], _fmt(background="#553d7bd9"), mark),
            (SPANS["fast"], _fmt(background="#55e8892b"), mark),
            (SPANS["loud"], _fmt(bold=True), mark),
        ]
        self._pause = _fmt("#ffffff", background="#8a8a8a", bold=True)
        self._stress = _fmt("#c0392b", bold=True)

    def highlightBlock(self, text: str) -> None:  # noqa: N802 (Qt API)
        if not any(ch in text for ch in "+#{[^"):
            return
        for regex, inner, mark in self._rules:
            for m in regex.finditer(text):
                self.setFormat(m.start(1), m.end(1) - m.start(1), inner)
                self.setFormat(m.start(), 1, mark)
                self.setFormat(m.end() - 1, 1, mark)
        for m in PAUSE.finditer(text):
            self.setFormat(m.start(), m.end() - m.start(), self._pause)
        for m in STRESS.finditer(text):
            self.setFormat(m.start(), 1, self._stress)
