"""
Document ingestion: turn an uploaded file into a structured intermediate
form the chunking stage can work with.

Two families of documents, handled differently on purpose:

- "text" documents (pdf, docx, txt, pptx) — unstructured prose. Split into
  natural structural units (pages / slides) so a page or slide number can
  travel with each unit as metadata and survive into chunk metadata later.
- "table" documents (csv, xlsx) — structured rows, not prose. Chunking a
  spreadsheet by character count would slice through rows arbitrarily, so
  these are kept as rows-with-headers instead of being flattened to text.

Legacy binary Office formats (.doc, .xls, .ppt — pre-2007) are NOT
supported here: python-docx/openpyxl/python-pptx only read the modern
XML-based formats (.docx/.xlsx/.pptx). Reading the old binary formats
needs a different toolchain (e.g. LibreOffice conversion). Callers get a
clear error rather than a confusing zip/parse failure.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

import pandas as pd
from docx import Document as DocxDocument
from pptx import Presentation
from pypdf import PdfReader


@dataclass
class TextUnit:
    """One structural piece of prose — a page, a slide, or (for docx/txt) the whole file."""
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class TableSheet:
    """One sheet (xlsx) or the whole file (csv) as rows keyed by column name."""
    name: str
    columns: list[str]
    rows: list[dict]


@dataclass
class LoadedDocument:
    kind: Literal["text", "table"]
    file_type: str
    metadata: dict
    text_units: list[TextUnit] = field(default_factory=list)
    tables: list[TableSheet] = field(default_factory=list)


def load_pdf(path: str) -> LoadedDocument:
    reader = PdfReader(path)
    info = reader.metadata or {}
    units = [
        TextUnit(text=page.extract_text() or "", metadata={"page": i + 1})
        for i, page in enumerate(reader.pages)
    ]
    return LoadedDocument(
        kind="text",
        file_type="pdf",
        metadata={
            "page_count": len(reader.pages),
            "title": info.get("/Title"),
            "author": info.get("/Author"),
        },
        text_units=units,
    )


def load_docx(path: str) -> LoadedDocument:
    doc = DocxDocument(path)
    text = "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
    props = doc.core_properties
    return LoadedDocument(
        kind="text",
        file_type="docx",
        metadata={
            "paragraph_count": len(doc.paragraphs),
            "title": props.title or None,
            "author": props.author or None,
        },
        text_units=[TextUnit(text=text, metadata={})],
    )


def load_txt(path: str) -> LoadedDocument:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    return LoadedDocument(
        kind="text",
        file_type="txt",
        metadata={"char_count": len(text)},
        text_units=[TextUnit(text=text, metadata={})],
    )


def load_pptx(path: str) -> LoadedDocument:
    prs = Presentation(path)
    units = []
    for i, slide in enumerate(prs.slides):
        parts = [
            shape.text_frame.text
            for shape in slide.shapes
            if shape.has_text_frame and shape.text_frame.text.strip()
        ]
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
            parts.append(f"[Speaker notes] {slide.notes_slide.notes_text_frame.text}")
        units.append(TextUnit(text="\n".join(parts), metadata={"slide": i + 1}))
    return LoadedDocument(
        kind="text",
        file_type="pptx",
        metadata={"slide_count": len(units)},
        text_units=units,
    )


def load_xlsx(path: str) -> LoadedDocument:
    sheets = pd.read_excel(path, sheet_name=None, dtype=str, engine="openpyxl")
    tables = [
        TableSheet(
            name=name,
            columns=[str(c) for c in df.columns],
            rows=df.fillna("").to_dict(orient="records"),
        )
        for name, df in sheets.items()
    ]
    return LoadedDocument(
        kind="table",
        file_type="xlsx",
        metadata={"sheet_count": len(tables), "sheet_names": [t.name for t in tables]},
        tables=tables,
    )


def load_csv(path: str) -> LoadedDocument:
    df = pd.read_csv(path, dtype=str).fillna("")
    table = TableSheet(name="sheet1", columns=[str(c) for c in df.columns], rows=df.to_dict(orient="records"))
    return LoadedDocument(
        kind="table",
        file_type="csv",
        metadata={"row_count": len(df), "column_count": len(df.columns)},
        tables=[table],
    )


_LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_txt,
    ".pptx": load_pptx,
    ".xlsx": load_xlsx,
    ".csv": load_csv,
}

_UNSUPPORTED_LEGACY = {
    ".doc": "Word 97-2003 (.doc)",
    ".xls": "Excel 97-2003 (.xls)",
    ".ppt": "PowerPoint 97-2003 (.ppt)",
}


def load_document(path: str, filename: str | None = None) -> LoadedDocument:
    """Dispatch to the right loader based on file extension."""
    ext = os.path.splitext(filename or path)[1].lower()

    if ext in _UNSUPPORTED_LEGACY:
        raise ValueError(
            f"{_UNSUPPORTED_LEGACY[ext]} is not supported — re-save the file "
            f"as its modern XML-based equivalent (docx/xlsx/pptx) and re-upload."
        )

    loader = _LOADERS.get(ext)
    if loader is None:
        raise ValueError(f"Unsupported file type: '{ext}'")

    doc = loader(path)
    doc.metadata["source_filename"] = filename or os.path.basename(path)
    return doc
