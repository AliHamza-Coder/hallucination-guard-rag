from __future__ import annotations

from pathlib import Path

from docx import Document as DocxDocument

_HEADING_PREFIX = "heading"


def extract_docx(path: Path) -> tuple[str, dict]:
    """Extract paragraphs and tables in document order as plain text.

    Headings gain a Markdown prefix so the chunker and the model keep the
    section structure. Tables are flattened row-wise, which is the most useful
    representation for retrieval.
    """
    document = DocxDocument(str(path))
    parts: list[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = paragraph.style.name if paragraph.style is not None else ""
        if style and style.lower().startswith(_HEADING_PREFIX):
            digits = "".join(character for character in style if character.isdigit())
            level = min(max(int(digits), 1), 6) if digits else 1
            parts.append(f"{'#' * level} {text}")
        else:
            parts.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))

    return "\n\n".join(parts), {
        "paragraphs": len(document.paragraphs),
        "tables": len(document.tables),
    }
