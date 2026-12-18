from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from ..models import Replacement, Segment


class DocumentHandler(ABC):
    """Bir belge formatının metin segmentlerini çıkarıp geri yazan arayüz."""

    extensions: tuple[str, ...] = ()

    def __init__(self) -> None:
        self.warnings: list[str] = []

    @abstractmethod
    def segments(self) -> list[Segment]: ...

    @abstractmethod
    def apply(self, replacements: list[Replacement]) -> None: ...

    def scrub_metadata(self) -> None:  # noqa: B027
        """Yazar, son düzenleyen gibi meta verileri temizler (opsiyonel)."""

    @abstractmethod
    def save(self, path: str | Path) -> None: ...

    @abstractmethod
    def to_bytes(self) -> bytes: ...

    def close(self) -> None:  # noqa: B027
        pass
