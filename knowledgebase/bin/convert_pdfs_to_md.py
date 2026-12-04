"""Convert all PDF files in a directory to Markdown, keeping the same basenames."""
import argparse
from pathlib import Path
import sys


def extract_pdf_to_markdown(pdf_path: Path) -> str:
    try:
        import pymupdf4llm

        return pymupdf4llm.to_markdown(str(pdf_path))
    except ImportError:
        pass

    try:
        import fitz  # PyMuPDF

        doc = fitz.open(str(pdf_path))
        pages = []
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            pages.append(f"<!-- Page {idx} -->\n\n{text}")
        doc.close()
        return "\n\n---\n\n".join(pages) + "\n"
    except ImportError:
        pass

    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            pages.append(f"<!-- Page {idx} -->\n\n{text}")
        return "\n\n---\n\n".join(pages) + "\n"
    except ImportError:
        pass

    raise RuntimeError(
        "No PDF library available (tried pymupdf4llm, fitz/PyMuPDF, pypdf)."
    )


def convert_directory(target_dir: Path, overwrite: bool = False) -> None:
    pdf_files = sorted(target_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {target_dir}")
        return

    print(f"Found {len(pdf_files)} PDF files in {target_dir}")
    for pdf_path in pdf_files:
        md_path = pdf_path.with_suffix(".md")
        if md_path.exists() and not overwrite:
            print(f"  [skip] {md_path.name} already exists")
            continue
        md_text = extract_pdf_to_markdown(pdf_path)
        md_path.write_text(md_text, encoding="utf-8")
        print(f"  [ok] {pdf_path.name} -> {md_path.name} ({len(md_text):,} chars)")


def inspect_directory(target_dir: Path) -> None:
    import importlib.util
    import json
    import shutil
    from pypdf import PdfReader

    mods = ["pymupdf4llm", "fitz", "pypdf", "pdfplumber", "pdfminer", "nbconvert", "docling", "markitdown"]
    print("Python PDF/doc libs:", {m: importlib.util.find_spec(m) is not None for m in mods})
    bins = ["pdftotext", "pdftohtml", "pandoc", "jupyter"]
    print("CLI tools:", {b: shutil.which(b) is not None for b in bins})

    for pdf_path in sorted(target_dir.glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        n_images = sum(len(p.images) for p in reader.pages)
        print(f"\n=== {pdf_path.name} ({len(reader.pages)} pages, {n_images} imgs) ===")
        # Inspect fonts on first 2 pages via visitor_text
        fonts = {}
        for p in reader.pages[:3]:
            def _v(text, cm, tm, font_dict, font_size):
                if text and text.strip():
                    fname = font_dict.get("/BaseFont", "unknown") if font_dict else "none"
                    key = (str(fname), round(float(font_size or 0), 1))
                    fonts[key] = fonts.get(key, 0) + len(text)
            p.extract_text(visitor_text=_v)
        for (fname, fsize), chars in sorted(fonts.items(), key=lambda x: -x[1])[:6]:
            print(f"  font={fname!r} size={fsize} chars={chars:,}")

    for nb_path in sorted(target_dir.glob("*.ipynb")):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cells = nb.get("cells", [])
        n_md = sum(1 for c in cells if c.get("cell_type") == "markdown")
        n_code = sum(1 for c in cells if c.get("cell_type") == "code")
        print(f"\n=== NOTEBOOK {nb_path.name}: {len(cells)} cells ({n_md} md, {n_code} code) ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert PDFs in a directory to Markdown.")
    parser.add_argument("directory", type=Path, help="Directory containing PDF files")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing .md files")
    parser.add_argument("--inspect", action="store_true", help="Inspect PDF fonts, pages, images, and notebooks")
    args = parser.parse_args()
    if args.inspect:
        inspect_directory(args.directory)
    else:
        convert_directory(args.directory, overwrite=args.overwrite)


if __name__ == "__main__":
    main()

