"""File loaders for different document formats."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class LoadedDocument:
    """Raw text extracted from a file."""
    text: str
    source: str
    file_type: str
    metadata: dict = field(default_factory=dict)


def load_file(file_path: Path) -> LoadedDocument:
    """Load a file and extract its text content."""
    suffix = file_path.suffix.lower()
    source = str(file_path)

    if suffix == ".pdf":
        return _load_pdf(file_path, source)
    elif suffix == ".html":
        return _load_html(file_path, source)
    elif suffix == ".epub":
        return _load_epub(file_path, source)
    elif suffix == ".docx":
        return _load_docx(file_path, source)
    elif suffix in (".md", ".txt") or suffix in _CODE_EXTENSIONS:
        return _load_text(file_path, source, suffix)
    else:
        return _load_text(file_path, source, suffix)


_CODE_EXTENSIONS = {".py", ".js", ".ts", ".java", ".go", ".rs", ".c", ".cpp", ".h", ".rb", ".sh"}


def _load_text(file_path: Path, source: str, suffix: str) -> LoadedDocument:
    """Load plain text, markdown, or code files."""
    text = file_path.read_text(encoding="utf-8", errors="replace")
    file_type = "code" if suffix in _CODE_EXTENSIONS else suffix.lstrip(".")
    return LoadedDocument(text=text, source=source, file_type=file_type)


def _load_pdf(file_path: Path, source: str) -> LoadedDocument:
    """Load PDF files using pymupdf."""
    import fitz  # pymupdf

    doc = fitz.open(str(file_path))
    pages = []
    for page in doc:
        text = page.get_text()
        if text.strip():
            pages.append(text)
    doc.close()

    return LoadedDocument(
        text="\n\n".join(pages),
        source=source,
        file_type="pdf",
        metadata={"page_count": len(pages)},
    )


def _load_html(file_path: Path, source: str) -> LoadedDocument:
    """Load HTML files, extracting text content."""
    from bs4 import BeautifulSoup

    html = file_path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")

    # Remove script and style elements
    for element in soup(["script", "style"]):
        element.decompose()

    text = soup.get_text(separator="\n", strip=True)
    title = soup.title.string if soup.title else None

    return LoadedDocument(
        text=text,
        source=source,
        file_type="html",
        metadata={"title": title} if title else {},
    )


def _load_epub(file_path: Path, source: str) -> LoadedDocument:
    """Load EPUB files, extracting text content."""
    try:
        from ebooklib import epub
        from bs4 import BeautifulSoup

        book = epub.read_epub(str(file_path))
        content = []
        title = None

        # Try to get book title
        if book.get_metadata('DC', 'title'):
            title = book.get_metadata('DC', 'title')[0][0]

        # Extract text from all items
        for item in book.get_items():
            # Check if item is an HTML document (EpubHtml instance)
            if isinstance(item, epub.EpubHtml):
                html = item.get_content().decode('utf-8', errors='replace')
                soup = BeautifulSoup(html, 'html.parser')
                # Remove script and style elements
                for element in soup(['script', 'style']):
                    element.decompose()
                text = soup.get_text(separator='\n', strip=True)
                if text.strip():
                    content.append(text)

        return LoadedDocument(
            text="\n\n".join(content),
            source=source,
            file_type="epub",
            metadata={"title": title} if title else {},
        )
    except ImportError:
        # Fallback to text file processing if ebooklib is not available
        return _load_text(file_path, source, ".epub")


def _load_docx(file_path: Path, source: str) -> LoadedDocument:
    """Load DOCX files, extracting text content."""
    try:
        from docx import Document
        
        doc = Document(str(file_path))
        content = []
        
        # Extract text from paragraphs
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                content.append(text)
        
        # Extract text from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = []
                for cell in row.cells:
                    cell_text = cell.text.strip()
                    if cell_text:
                        row_text.append(cell_text)
                if row_text:
                    content.append(" | ".join(row_text))
        
        # Try to get document title from core properties
        title = None
        try:
            if doc.core_properties.title:
                title = doc.core_properties.title
        except Exception:
            pass
        
        return LoadedDocument(
            text="\n\n".join(content),
            source=source,
            file_type="docx",
            metadata={"title": title} if title else {},
        )
    except ImportError:
        # Fallback to text file processing if python-docx is not available
        return _load_text(file_path, source, ".docx")
