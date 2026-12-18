from __future__ import annotations

from pathlib import Path

from ..models import Replacement, Segment
from .base import DocumentHandler


class TextHandler(DocumentHandler):
    """Düz metin (.txt/.md/.csv) — her satır bir segment."""

    extensions = (".txt", ".md", ".csv", ".log")

    def __init__(self, source: str | Path | bytes, *, is_text: bool = False, encoding: str = "utf-8") -> None:
        super().__init__()
        if is_text:
            text = str(source)
        elif isinstance(source, (bytes, bytearray)):
            text = bytes(source).decode(encoding)
        else:
            text = Path(source).read_text(encoding=encoding)
        self.encoding = encoding
        self._lines = text.split("\n")
        self._segments = [Segment(i, line, "line") for i, line in enumerate(self._lines)]

    def segments(self) -> list[Segment]:
        return self._segments

    def apply(self, replacements: list[Replacement]) -> None:
        by_seg: dict[int, list[Replacement]] = {}
        for r in replacements:
            by_seg.setdefault(r.span.segment, []).append(r)
        for i, reps in by_seg.items():
            line = self._lines[i]
            for r in sorted(reps, key=lambda r: r.span.start, reverse=True):
                line = line[: r.span.start] + r.replacement + line[r.span.end:]
            self._lines[i] = line

    @property
    def text(self) -> str:
        return "\n".join(self._lines)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.text, encoding=self.encoding)

    def to_bytes(self) -> bytes:
        return self.text.encode(self.encoding)
