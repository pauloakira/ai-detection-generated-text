"""File ingestion: PDF / DOCX / TXT / Markdown → normalised `Document`.

`DocumentExtractor` implements the domain `TextExtractor` port:
read format → classify blocks → keep prose + chapter boundaries → normalise,
remapping chapter offsets into the normalised text and keeping a map back to
the extracted text.
"""

from __future__ import annotations

from bisect import bisect_left
from pathlib import PurePath

from app.domain.document import Chapter, Document
from app.infrastructure.ingestion.blocks import assemble
from app.infrastructure.ingestion.readers import READERS, UnsupportedFormat
from app.infrastructure.preprocessing.normalizer import normalize_with_map

SUPPORTED_EXTENSIONS = tuple(sorted(READERS))


class DocumentExtractor:
    def extract(self, data: bytes, filename: str, normaliser_version: int = 1) -> Document:
        ext = PurePath(filename).suffix.lower()
        reader = READERS.get(ext)
        if reader is None:
            raise UnsupportedFormat(
                f"Unsupported file type '{ext or filename}'. "
                f"Use one of: {', '.join(SUPPORTED_EXTENSIONS)}"
            )
        try:
            blocks = reader(data)
        except UnsupportedFormat:
            raise
        except Exception as e:  # corrupt/encrypted files surface as a clean 4xx
            raise UnsupportedFormat(f"Could not read {ext} file: {e}") from e
        assembled = assemble(blocks)
        text, mapping = normalize_with_map(assembled.text, normaliser_version)
        inverse = _inverse(mapping, len(assembled.text))
        chapters = tuple(
            Chapter(index=i,
                    title=normalize_with_map(title, normaliser_version)[0] or f"Section {i + 1}",
                    start=inverse[start], end=inverse[end])
            for i, (title, start, end) in enumerate(assembled.chapters)
        )
        return Document(
            name=PurePath(filename).name,
            text=text,
            chapters=tuple(c for c in chapters if c.end > c.start),
            dropped=assembled.dropped,
            source_offsets=tuple(mapping),
        )


def _inverse(mapping: list[int], src_len: int) -> list[int]:
    """For each source offset, the first normalised offset whose source is at or
    after it. `mapping` is non-decreasing and ends with the sentinel `src_len`."""
    return [bisect_left(mapping, x) for x in range(src_len + 1)]


__all__ = ["DocumentExtractor", "SUPPORTED_EXTENSIONS", "UnsupportedFormat"]
