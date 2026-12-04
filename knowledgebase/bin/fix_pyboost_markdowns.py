"""
High-fidelity conversion and repair of knowledgebase/py-boost/ Markdown files:
  1. Vertopal notebook PDFs -> lossless Markdown directly from matching .ipynb sources.
  2. GitHub-printed Py-Boost Tutorial PDFs -> pdfminer layout/font/rect extraction with
     exact x0-based Python indentation recovery, chrome removal, ligature normalization,
     and AST syntax verification.
  3. Kaggle CAFA 6 solution writeup PDFs -> pdfminer layout/font/hyperlink extraction
     preserving paragraphs, headings, lists, and code blocks (eliminating word-per-line splits).
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re

from pdfminer.high_level import extract_pages
from pdfminer.layout import (
    LAParams,
    LTChar,
    LTContainer,
    LTCurve,
    LTRect,
    LTTextLine,
)
from pypdf import PdfReader

PYBOOST_DIR = Path(__file__).resolve().parents[1] / "knowledgebase" / "py-boost"

LIGATURE_MAP = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "ft",
    "\ufb06": "st",
    "\u00a0": " ",
    "\u200b": "",
    "\ufeff": "",
}


def normalize_text(text: str) -> str:
    for src, dst in LIGATURE_MAP.items():
        text = text.replace(src, dst)
    return text


def _strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", text)


def convert_ipynb_to_markdown(ipynb_path: Path, out_md_path: Path) -> dict:
    nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    parts: list[str] = []
    n_code = 0
    n_md = 0
    n_outputs = 0

    for cell in cells:
        ctype = cell.get("cell_type")
        source = "".join(cell.get("source", []))
        if ctype == "markdown":
            n_md += 1
            cleaned = normalize_text(source).strip()
            if cleaned:
                parts.append(cleaned)
        elif ctype == "code":
            n_code += 1
            code = normalize_text(source).rstrip()
            exec_count = cell.get("execution_count")
            header = f"**In [{exec_count if exec_count is not None else ' '}]:**\n\n"
            parts.append(f"{header}```python\n{code}\n```")

            out_chunks: list[str] = []
            for out in cell.get("outputs", []):
                otype = out.get("output_type")
                if otype == "stream":
                    txt = _strip_ansi("".join(out.get("text", []))).rstrip()
                    if txt:
                        out_chunks.append(txt)
                elif otype in {"execute_result", "display_data"}:
                    data = out.get("data", {})
                    if "text/plain" in data:
                        txt = _strip_ansi("".join(data["text/plain"])).rstrip()
                        if txt and not txt.startswith("<Figure "):
                            out_chunks.append(txt)
                    elif "image/png" in data:
                        out_chunks.append("[embedded plot/figure]")
                elif otype == "error":
                    ename = out.get("ename", "Error")
                    evalue = out.get("evalue", "")
                    out_chunks.append(f"{ename}: {evalue}")
            if out_chunks:
                n_outputs += 1
                combined_out = normalize_text("\n".join(out_chunks))
                parts.append(f"**Output:**\n\n```text\n{combined_out}\n```")

    md_text = "\n\n".join(parts) + "\n"
    out_md_path.write_text(md_text, encoding="utf-8")
    return {"md_cells": n_md, "code_cells": n_code, "output_blocks": n_outputs, "chars": len(md_text)}


def _extract_page_elements(pdf_path: Path, char_margin: float = 2.0, line_margin: float = 0.4):
    """
    Extract per-page structured lines AND candidate code-box rects from a PDF.
    """
    laparams = LAParams(
        char_margin=char_margin,
        line_margin=line_margin,
        word_margin=0.12,
        boxes_flow=None,
    )
    pages_data = []
    for page_idx, page_layout in enumerate(extract_pages(str(pdf_path), laparams=laparams), start=1):
        raw_lines: list[LTTextLine] = []
        code_rects: list[tuple[float, float, float, float]] = []

        def _collect(elem):
            if isinstance(elem, LTTextLine):
                raw_lines.append(elem)
                return
            if isinstance(elem, (LTRect, LTCurve)):
                color = getattr(elem, "non_stroking_color", None)
                # GitHub Jupyter input cell border/background rect sits around x0~103..108, width>500
                if (
                    95.0 <= elem.x0 <= 115.0
                    and elem.width >= 500.0
                    and elem.height >= 12.0
                    and isinstance(color, (tuple, list))
                    and len(color) == 3
                    and all(0.25 <= c <= 0.98 for c in color)
                ):
                    code_rects.append((elem.x0, elem.y0, elem.x1, elem.y1))
            if isinstance(elem, LTContainer):
                for child in elem:
                    _collect(child)

        _collect(page_layout)
        raw_lines.sort(key=lambda l: (-round(l.y0, 1), l.x0))

        structured = []
        for line in raw_lines:
            chars = [c for c in line if isinstance(c, LTChar)]
            if not chars:
                continue
            txt = normalize_text(line.get_text()).rstrip("\r\n")
            if not txt.strip():
                continue

            font_counts: dict[str, int] = {}
            sizes: list[float] = []
            mono_chars = 0
            bold_chars = 0
            italic_chars = 0
            first_nonspace_x0 = None
            mono_widths: list[float] = []

            for c in chars:
                ctext = c.get_text()
                fname = getattr(c, "fontname", "") or ""
                fsize = float(getattr(c, "size", 0.0) or 0.0)
                if ctext.strip():
                    if first_nonspace_x0 is None:
                        first_nonspace_x0 = c.x0
                    font_counts[fname] = font_counts.get(fname, 0) + 1
                    sizes.append(fsize)
                    fl = fname.lower()
                    if "mono" in fl or "courier" in fl:
                        mono_chars += 1
                        mono_widths.append(c.width)
                    if "bold" in fl:
                        bold_chars += 1
                    if "italic" in fl or "oblique" in fl:
                        italic_chars += 1

            if first_nonspace_x0 is None:
                continue
            dom_font = max(font_counts, key=font_counts.get)
            nonspace_total = sum(font_counts.values())
            median_size = sorted(sizes)[len(sizes) // 2]
            is_mono = (mono_chars / nonspace_total) >= 0.5
            is_bold = (bold_chars / nonspace_total) >= 0.5
            is_italic = (italic_chars / nonspace_total) >= 0.5
            char_w = sorted(mono_widths)[len(mono_widths) // 2] if mono_widths else 0.0

            cy = 0.5 * (line.y0 + line.y1)
            cx = first_nonspace_x0 + 1.0
            in_code_box = any(
                (rx0 - 2.0 <= cx <= rx1 + 2.0 and ry0 - 2.0 <= cy <= ry1 + 2.0)
                for (rx0, ry0, rx1, ry1) in code_rects
            )

            structured.append(
                {
                    "page": page_idx,
                    "page_height": float(page_layout.height),
                    "x0": float(first_nonspace_x0),
                    "raw_x0": float(line.x0),
                    "x1": float(line.x1),
                    "y0": float(line.y0),
                    "y1": float(line.y1),
                    "text": txt,
                    "font": dom_font,
                    "size": round(median_size, 1),
                    "is_mono": is_mono,
                    "is_bold": is_bold,
                    "is_italic": is_italic,
                    "char_width": char_w,
                    "in_code_box": in_code_box,
                }
            )
        pages_data.append((page_idx, float(page_layout.height), structured, code_rects))
    return pages_data


def _is_github_chrome_line(ln: dict) -> bool:
    txt = ln["text"].strip()
    page_h = ln["page_height"]
    # Browser print header / footer
    if ln["y0"] > page_h - 28.0 and ln["size"] <= 9.0:
        return True
    if ln["y0"] < 26.0 and ln["size"] <= 9.0:
        return True
    if re.match(r"^\d{2}/\d{2}/\d{4},\s*\d{2}:\d{2}", txt):
        return True
    if txt.startswith("https://github.com/sb-ai-lab/Py-Boost/blob/master/tutorials/"):
        return True
    if ln["page"] == 1:
        github_ui_patterns = [
            r"^sb-ai-lab\b",
            r"^Py-Boost\s*/\s*tutorials\s*/",
            r"^Type\s*/\s*to search$",
            r"^Code\s+Issues\b",
            r"^Insights$",
            r"^\d+\s+lines\s+\(\d+\s+loc\)",
            r"^Preview\s+Code\s+Blame",
            r"History$",
            r"^Pull requests\b",
            r"^Actions\b",
            r"^Security\b",
        ]
        for pat in github_ui_patterns:
            if re.search(pat, txt):
                return True
        # Commit banner line on page 1
        if "ago" in txt and ("History" in txt or re.search(r"\b[0-9a-f]{7}\b", txt)):
            return True
    return False


def _merge_horizontal_fragments(lines: list[dict], y_tol: float = 2.2) -> list[dict]:
    """Merge text fragments on the same baseline, preserving prompt separation (`In [N]:` vs code)."""
    if not lines:
        return []
    ordered = sorted(lines, key=lambda r: (-r["y0"], r["x0"]))
    groups: list[list[dict]] = []
    for item in ordered:
        if not groups:
            groups.append([item])
            continue
        ref = groups[-1][0]
        if abs(item["y0"] - ref["y0"]) <= y_tol and item["in_code_box"] == ref["in_code_box"]:
            # Do not merge `In [N]:` / `Out[N]:` left-margin prompts with main column
            if (ref["x0"] < 95.0 and item["x0"] >= 98.0) or (item["x0"] < 95.0 and ref["x0"] >= 98.0):
                groups.append([item])
            else:
                groups[-1].append(item)
        else:
            groups.append([item])

    merged: list[dict] = []
    for grp in groups:
        grp.sort(key=lambda r: r["x0"])
        if len(grp) == 1:
            merged.append(grp[0])
            continue
        pieces = []
        for idx, seg in enumerate(grp):
            s = seg["text"].strip() if not seg["in_code_box"] else seg["text"].rstrip()
            if idx == 0:
                pieces.append(s)
            else:
                prev = grp[idx - 1]
                gap = seg["x0"] - prev["x1"]
                if seg["in_code_box"]:
                    # Preserve monospace spacing inside code lines
                    cw = seg["char_width"] or prev["char_width"] or 5.85
                    n_sp = max(1, int(round(gap / cw))) if gap > 2.0 else 0
                    pieces.append((" " * n_sp) + s.lstrip())
                else:
                    if gap > 1.5 and not pieces[-1].endswith(" ") and not s.startswith((" ", ",", ".", ")", "]", ":", ";")):
                        pieces.append(" " + s)
                    else:
                        pieces.append(s)
        comb = dict(grp[0])
        comb["text"] = "".join(pieces)
        comb["x1"] = max(g["x1"] for g in grp)
        merged.append(comb)
    return merged


def _check_python_cell_ast(code_str: str) -> str | None:
    """Return syntax error message if Python cell (stripping IPython magics) fails ast.parse."""
    cleaned_lines = []
    for line in code_str.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("%%", "%", "!")):
            cleaned_lines.append("# " + line)
        else:
            cleaned_lines.append(line)
    candidate = "\n".join(cleaned_lines)
    if not candidate.strip():
        return None
    try:
        ast.parse(candidate)
        return None
    except SyntaxError as exc:
        return f"Line {exc.lineno}: {exc.msg} ({exc.text.strip() if exc.text else ''})"


def _recombine_page_break_pair(a: dict, b: dict, mono_cw: float) -> dict | None:
    """
    Detect when Chrome's PDF pagination split a single line across the bottom of page P
    and top of page P+1 (printing ascenders on page P and descenders on page P+1, or
    printing a clipped copy + full copy). If so, overlay non-space chars by horizontal
    column position and return the single repaired line; otherwise return None.
    """
    if a["page"] + 1 != b["page"]:
        return None
    if a["in_code_box"] != b["in_code_box"] or a["is_mono"] != b["is_mono"]:
        return None
    # Must sit near bottom edge of page P and top edge of page P+1
    if a["y0"] > 70.0 or b["y1"] < b["page_height"] - 95.0:
        return None

    ta = a["text"].strip()
    tb = b["text"].strip()
    if not ta or not tb:
        return None

    # Build character-grid representation using x0 and mono_cw (for mono) or token similarity
    if a["is_mono"]:
        cw = mono_cw or 5.85
        base_x = min(a["x0"], b["x0"])

        def _to_grid(ln: dict) -> dict[int, str]:
            # Re-derive exact char positions from the line's text and x0
            # Note: ln["text"] preserves internal spacing from _merge_horizontal_fragments
            offset = max(0, int(round((ln["x0"] - base_x) / cw)))
            s = ln["text"].lstrip()
            grid: dict[int, str] = {}
            for idx, ch in enumerate(s):
                if ch != " ":
                    grid[offset + idx] = ch
            return grid

        ga = _to_grid(a)
        gb = _to_grid(b)
        shared_cols = set(ga.keys()) & set(gb.keys())
        union_cols = set(ga.keys()) | set(gb.keys())
        if not union_cols:
            return None

        matches = sum(1 for col in shared_cols if ga[col] == gb[col])
        mismatches = len(shared_cols) - matches
        # Clipped duplicates have high agreement on shared columns OR complementary non-overlapping
        # columns (ascenders vs descenders) with nearly identical horizontal span
        span_overlap = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
        max_span = max(a["x1"] - a["x0"], b["x1"] - b["x0"], 1.0)
        is_clipped_dup = False
        if shared_cols and (matches / len(shared_cols)) >= 0.75 and (matches >= 3 or len(shared_cols) == len(ga) or len(shared_cols) == len(gb)):
            is_clipped_dup = True
        elif span_overlap / max_span >= 0.5 and mismatches <= 2 and (
            len(re.findall(r"[A-Za-z0-9]", tb)) <= len(tb.replace(" ", "")) * 0.5
            or len(re.findall(r"[A-Za-z0-9]", ta)) <= len(ta.replace(" ", "")) * 0.5
        ):
            is_clipped_dup = True

        if not is_clipped_dup:
            return None

        # Overlay: prefer whichever grid has a character; on conflict prefer the denser (fuller) line
        primary, secondary = (gb, ga) if len(gb) >= len(ga) else (ga, gb)
        merged_grid = dict(secondary)
        merged_grid.update(primary)
        max_col = max(merged_grid.keys())
        rebuilt = "".join(merged_grid.get(i, " ") for i in range(max_col + 1)).rstrip()

        # Keep indentation x0 of the fuller line (whose leading character wasn't clipped off)
        best_ln = b if len(gb) >= len(ga) else a
        repaired = dict(best_ln)
        repaired["x0"] = base_x
        repaired["text"] = rebuilt
        repaired["page"] = b["page"]
        repaired["y0"] = b["y0"]
        repaired["y1"] = b["y1"]
        return repaired

    # Non-mono (prose) duplicate line across page break
    if ta == tb or ta in tb or tb in ta:
        best_ln = b if len(tb) >= len(ta) else a
        return dict(best_ln)
    return None


def convert_github_tutorial_pdf(pdf_path: Path, out_md_path: Path) -> dict:
    """
    Convert a GitHub-printed Jupyter Notebook PDF (`Py-Boost_tutorials_Tutorial_*.pdf`)
    into clean Markdown with exact Python indentation, fenced code/output blocks,
    normalized ligatures, page-break de-clipping, and AST syntax validation.
    """
    pages_data = _extract_page_elements(pdf_path)

    # First pass: collect filtered lines across all pages and estimate code left margin & mono char width
    raw_all_lines: list[dict] = []
    code_x0s: list[float] = []
    mono_cws: list[float] = []

    for page_idx, page_h, raw_lines, _ in pages_data:
        filtered = [ln for ln in raw_lines if not _is_github_chrome_line(ln)]
        merged = _merge_horizontal_fragments(filtered)
        for ln in merged:
            raw_all_lines.append(ln)
            if ln["in_code_box"]:
                code_x0s.append(ln["x0"])
                if 4.5 <= ln["char_width"] <= 7.0:
                    mono_cws.append(ln["char_width"])

    base_code_x0 = min(code_x0s) if code_x0s else 111.9
    mono_cw = sorted(mono_cws)[len(mono_cws) // 2] if mono_cws else 5.85

    # Recombine lines clipped across Chrome PDF page breaks
    all_lines: list[dict] = []
    i = 0
    while i < len(raw_all_lines):
        if i + 1 < len(raw_all_lines):
            repaired = _recombine_page_break_pair(raw_all_lines[i], raw_all_lines[i + 1], mono_cw)
            if repaired is not None:
                all_lines.append(repaired)
                i += 2
                continue
        all_lines.append(raw_all_lines[i])
        i += 1

    # Group lines into semantic blocks: heading, prose, code_cell, output_block
    blocks: list[dict] = []
    pending_prompt: str | None = None

    for ln in all_lines:
        txt = ln["text"].strip()
        if not txt:
            continue

        # Detect In [N]: / Out[N]: left-margin prompts
        m_in = re.match(r"^In\s*\[\s*(\d*)\s*\]:$", txt)
        if m_in and ln["x0"] < 95.0:
            pending_prompt = f"In [{m_in.group(1) or ' '}]:"
            blocks.append({"type": "code", "prompt": pending_prompt, "lines": [], "last_page": ln["page"], "last_y": ln["y0"]})
            pending_prompt = None
            continue

        m_out = re.match(r"^Out\s*\[\s*(\d*)\s*\]:$", txt)
        if m_out and ln["x0"] < 95.0:
            blocks.append({"type": "output", "prompt": f"Out[{m_out.group(1) or ' '}]:", "lines": [], "last_page": ln["page"], "last_y": ln["y0"]})
            continue

        if ln["in_code_box"]:
            raw_indent = max(0, int(round((ln["x0"] - base_code_x0) / mono_cw)))
            code_line = (" " * raw_indent) + ln["text"].strip()

            if blocks and blocks[-1]["type"] == "code":
                same_page = blocks[-1]["last_page"] == ln["page"]
                if same_page and blocks[-1]["lines"] and (blocks[-1]["last_y"] - ln["y0"]) > 19.0:
                    blocks[-1]["lines"].append("")
                blocks[-1]["lines"].append(code_line)
                blocks[-1]["last_page"] = ln["page"]
                blocks[-1]["last_y"] = ln["y0"]
            else:
                blocks.append(
                    {
                        "type": "code",
                        "prompt": pending_prompt or "In [ ]:",
                        "lines": [code_line],
                        "last_page": ln["page"],
                        "last_y": ln["y0"],
                    }
                )
                pending_prompt = None
            continue

        # Outside code box: monospace output (stdout/table) or Markdown heading/prose
        if ln["is_mono"] and ln["size"] <= 10.5:
            out_x0 = 100.0
            out_indent = max(0, int(round((ln["x0"] - out_x0) / mono_cw))) if ln["x0"] > out_x0 + 4 else 0
            out_line = (" " * out_indent) + ln["text"].strip()
            if blocks and blocks[-1]["type"] == "output":
                blocks[-1]["lines"].append(out_line)
                blocks[-1]["last_page"] = ln["page"]
                blocks[-1]["last_y"] = ln["y0"]
            else:
                blocks.append(
                    {
                        "type": "output",
                        "prompt": "Output:",
                        "lines": [out_line],
                        "last_page": ln["page"],
                        "last_y": ln["y0"],
                    }
                )
            continue

        # Markdown heading vs bold note vs prose
        if ln["size"] >= 14.5:
            level = "#" if ln["size"] >= 17.5 else "##"
            if (
                blocks
                and blocks[-1]["type"] == "heading"
                and blocks[-1]["level"] == level
                and blocks[-1]["last_page"] == ln["page"]
                and (blocks[-1]["last_y"] - ln["y0"]) < 26.0
            ):
                blocks[-1]["text"] += " " + txt
                blocks[-1]["last_y"] = ln["y0"]
            else:
                blocks.append({"type": "heading", "level": level, "text": txt, "last_page": ln["page"], "last_y": ln["y0"]})
        elif ln["size"] >= 12.2:
            if (
                blocks
                and blocks[-1]["type"] == "heading"
                and blocks[-1]["level"] == "###"
                and blocks[-1]["last_page"] == ln["page"]
                and (blocks[-1]["last_y"] - ln["y0"]) < 20.0
            ):
                blocks[-1]["text"] += " " + txt
                blocks[-1]["last_y"] = ln["y0"]
            else:
                blocks.append({"type": "heading", "level": "###", "text": txt, "last_page": ln["page"], "last_y": ln["y0"]})
        else:
            is_bullet = txt.startswith(("•", "-", "*")) or (120.0 < ln["x0"] < 150.0)
            if is_bullet:
                clean_b = re.sub(r"^[•\-\*]\s*", "", txt)
                blocks.append({"type": "bullet", "text": clean_b, "last_page": ln["page"], "last_y": ln["y0"]})
            elif (
                blocks
                and blocks[-1]["type"] == "prose"
                and blocks[-1]["last_page"] == ln["page"]
                and (blocks[-1]["last_y"] - ln["y0"]) < 18.0
            ):
                blocks[-1]["text"] += " " + txt
                blocks[-1]["last_y"] = ln["y0"]
            else:
                blocks.append({"type": "prose", "text": txt, "last_page": ln["page"], "last_y": ln["y0"]})

    # Render Markdown and validate all code blocks with AST
    md_parts: list[str] = []
    ast_errors: list[tuple[str, str]] = []
    n_code = 0

    for blk in blocks:
        btype = blk["type"]
        if btype == "heading":
            md_parts.append(f"{blk['level']} {blk['text']}")
        elif btype == "prose":
            md_parts.append(blk["text"])
        elif btype == "bullet":
            md_parts.append(f"- {blk['text']}")
        elif btype == "code":
            n_code += 1
            code_body = "\n".join(blk["lines"]).strip("\n")
            err = _check_python_cell_ast(code_body)
            if err:
                ast_errors.append((blk["prompt"], err))
            md_parts.append(f"**{blk['prompt']}**\n\n```python\n{code_body}\n```")
        elif btype == "output":
            out_body = "\n".join(blk["lines"]).strip("\n")
            if out_body:
                md_parts.append(f"**{blk['prompt']}**\n\n```text\n{out_body}\n```")

    md_text = "\n\n".join(md_parts) + "\n"
    out_md_path.write_text(md_text, encoding="utf-8")
    return {
        "code_cells": n_code,
        "ast_errors": ast_errors,
        "chars": len(md_text),
        "base_code_x0": round(base_code_x0, 2),
        "mono_cw": round(mono_cw, 2),
    }


def _extract_pdf_links_by_page(pdf_path: Path) -> dict[int, list[tuple[tuple[float, float, float, float], str]]]:
    """Extract clickable URI link rects per 1-indexed page from PDF annotations."""
    reader = PdfReader(str(pdf_path))
    links_by_page: dict[int, list[tuple[tuple[float, float, float, float], str]]] = {}
    for page_idx, page in enumerate(reader.pages, start=1):
        annots = page.get("/Annots") or []
        page_links = []
        for annot_ref in annots:
            annot = annot_ref.get_object()
            if annot.get("/Subtype") != "/Link":
                continue
            action = annot.get("/A")
            if action and "/URI" in action:
                uri = str(action["/URI"])
                rect = annot.get("/Rect")
                if rect and len(rect) == 4:
                    page_links.append(((float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])), uri))
        links_by_page[page_idx] = page_links
    return links_by_page


def convert_kaggle_writeup_pdf(pdf_path: Path, out_md_path: Path) -> dict:
    """
    Convert a Kaggle writeup PDF (2nd / 3rd place CAFA 6 solutions) cleanly to Markdown:
      - Groups spans by horizontal baseline (eliminating word-per-line fragmentation)
      - Reconstructs headings, paragraphs, bullets/numbered lists, and monospace code blocks
      - Normalizes ligatures and double-spaces
      - Appends/annotates embedded figures & extracted hyperlinks
    """
    pages_data = _extract_page_elements(pdf_path, char_margin=2.5, line_margin=0.4)
    links_by_page = _extract_pdf_links_by_page(pdf_path)
    reader = PdfReader(str(pdf_path))
    images_by_page = {
        idx: len(list(page.images)) for idx, page in enumerate(reader.pages, start=1)
    }

    all_lines: list[dict] = []
    for page_idx, page_h, raw_lines, _ in pages_data:
        # Remove tiny browser print headers/footers if present
        filtered = [
            ln
            for ln in raw_lines
            if not (
                (ln["y0"] > page_h - 24.0 and ln["size"] <= 9.0)
                or (ln["y0"] < 24.0 and ln["size"] <= 9.0)
            )
        ]
        # Merge all fragments sharing the same horizontal baseline (within 3.0 pt)
        ordered = sorted(filtered, key=lambda r: (-r["y0"], r["x0"]))
        groups: list[list[dict]] = []
        for item in ordered:
            if not groups or abs(item["y0"] - groups[-1][0]["y0"]) > 3.2:
                groups.append([item])
            else:
                groups[-1].append(item)

        for grp in groups:
            grp.sort(key=lambda r: r["x0"])
            pieces: list[str] = []
            for idx, seg in enumerate(grp):
                s = re.sub(r" {2,}", " ", seg["text"]).strip()
                if not s:
                    continue
                if not pieces:
                    pieces.append(s)
                else:
                    prev = grp[idx - 1]
                    gap = seg["x0"] - prev["x1"]
                    if gap > 1.2 and not s.startswith((",", ".", ")", "]", ":", ";", "!", "?")):
                        pieces.append(" " + s)
                    else:
                        pieces.append(s)
            line_text = "".join(pieces).strip()
            if not line_text:
                continue
            # Clean stray spaces before punctuation caused by justified PDF layout
            line_text = re.sub(r"\s+([,.;:!?])", r"\1", line_text)
            line_text = re.sub(r" {2,}", " ", line_text)

            comb = dict(grp[0])
            comb["text"] = line_text
            comb["x1"] = max(g["x1"] for g in grp)
            comb["size"] = max(g["size"] for g in grp)
            comb["is_bold"] = all(g["is_bold"] for g in grp)
            comb["is_mono"] = all(g["is_mono"] for g in grp)
            all_lines.append(comb)

    # Estimate body font size (most frequent size)
    size_counts: dict[float, int] = {}
    for ln in all_lines:
        size_counts[ln["size"]] = size_counts.get(ln["size"], 0) + len(ln["text"])
    body_size = max(size_counts, key=size_counts.get) if size_counts else 14.0

    # Estimate left body margin (minimum common x0)
    x0_bins: dict[int, int] = {}
    for ln in all_lines:
        b = int(round(ln["x0"] / 4.0) * 4)
        x0_bins[b] = x0_bins.get(b, 0) + 1
    body_x0 = float(min(k for k, v in x0_bins.items() if v >= 3)) if x0_bins else 40.0

    # Group lines into semantic Markdown blocks
    blocks: list[dict] = []
    seen_pages_with_img: set[int] = set()

    for ln in all_lines:
        txt = ln["text"]
        p = ln["page"]

        # Record figure markers once per page where images exist (inserted in page order)
        if images_by_page.get(p, 0) > 0 and p not in seen_pages_with_img:
            seen_pages_with_img.add(p)

        # Heading detection
        is_heading = False
        level = "##"
        if ln["size"] >= body_size + 3.5:
            is_heading = True
            level = "#"
        elif ln["size"] >= body_size + 1.5:
            is_heading = True
            level = "##"
        elif ln["is_bold"] and ln["size"] >= body_size - 0.2 and len(txt) <= 110 and not txt.endswith((".", ",")):
            is_heading = True
            level = "###"

        if is_heading:
            if (
                blocks
                and blocks[-1]["type"] == "heading"
                and blocks[-1]["level"] == level
                and blocks[-1]["last_page"] == p
                and (blocks[-1]["last_y"] - ln["y0"]) <= ln["size"] * 1.65
            ):
                blocks[-1]["text"] += " " + txt
                blocks[-1]["last_y"] = ln["y0"]
            else:
                blocks.append({"type": "heading", "level": level, "text": txt, "last_page": p, "last_y": ln["y0"]})
            continue

        # Code block (pure monospace line)
        if ln["is_mono"]:
            if blocks and blocks[-1]["type"] == "code":
                blocks[-1]["lines"].append(txt)
                blocks[-1]["last_page"] = p
                blocks[-1]["last_y"] = ln["y0"]
            else:
                blocks.append({"type": "code", "lines": [txt], "last_page": p, "last_y": ln["y0"]})
            continue

        # Bullet / numbered list detection
        m_bullet = re.match(r"^[•●▪◦\-]\s+(.*)$", txt)
        m_num = re.match(r"^(\d+\.)\s+(.*)$", txt)
        if m_bullet:
            blocks.append({"type": "bullet", "prefix": "-", "text": m_bullet.group(1), "x0": ln["x0"], "last_page": p, "last_y": ln["y0"]})
            continue
        if m_num:
            blocks.append({"type": "bullet", "prefix": m_num.group(1), "text": m_num.group(2), "x0": ln["x0"], "last_page": p, "last_y": ln["y0"]})
            continue

        # Continuation of previous bullet or prose paragraph
        if blocks and blocks[-1]["type"] in {"prose", "bullet"}:
            same_page = blocks[-1]["last_page"] == p
            y_gap = (blocks[-1]["last_y"] - ln["y0"]) if same_page else 0.0
            # Join wrapped lines inside the same paragraph or across page break if previous line didn't end a paragraph
            should_join = False
            if same_page and y_gap <= body_size * 1.75:
                should_join = True
            elif not same_page and not blocks[-1]["text"].endswith((".", "!", "?", ":")):
                should_join = True

            if should_join:
                prev_txt = blocks[-1]["text"]
                if prev_txt.endswith("-") and not prev_txt.endswith(" -"):
                    blocks[-1]["text"] = prev_txt[:-1] + txt
                else:
                    blocks[-1]["text"] = prev_txt + " " + txt
                blocks[-1]["last_page"] = p
                blocks[-1]["last_y"] = ln["y0"]
                continue

        blocks.append({"type": "prose", "text": txt, "x0": ln["x0"], "last_page": p, "last_y": ln["y0"]})

    # Render Markdown
    md_parts: list[str] = []
    for blk in blocks:
        btype = blk["type"]
        if btype == "heading":
            md_parts.append(f"{blk['level']} {blk['text']}")
        elif btype == "prose":
            md_parts.append(blk["text"])
        elif btype == "bullet":
            md_parts.append(f"{blk['prefix']} {blk['text']}")
        elif btype == "code":
            md_parts.append("```text\n" + "\n".join(blk["lines"]) + "\n```")

    # Collect unique external hyperlinks referenced in PDF annotations that aren't already literal text
    full_body = "\n\n".join(md_parts)
    unique_uris: list[str] = []
    seen_u: set[str] = set()
    for p_idx in sorted(links_by_page):
        for _, uri in links_by_page[p_idx]:
            if uri not in seen_u and uri not in full_body:
                seen_u.add(uri)
                unique_uris.append(uri)

    if unique_uris:
        md_parts.append("## Referenced Links (from PDF annotations)\n\n" + "\n".join(f"- {u}" for u in unique_uris))

    md_text = "\n\n".join(md_parts) + "\n"
    out_md_path.write_text(md_text, encoding="utf-8")
    return {
        "blocks": len(blocks),
        "chars": len(md_text),
        "lines": md_text.count("\n"),
        "body_size": body_size,
        "extra_links": len(unique_uris),
        "pages_with_images": sorted(seen_pages_with_img),
    }


def main() -> None:
    # 1. Vertopal notebooks from exact .ipynb
    for nb_name, md_name in [
        ("pyboost-secret-grandmaster-s-tool.ipynb", "vertopal.com_pyboost-secret-grandmaster-s-tool.md"),
        ("pytorch-keras-etc-3-blend-cafa-metric-etc.ipynb", "vertopal.com_pytorch-keras-etc-3-blend-cafa-metric-etc.md"),
    ]:
        res = convert_ipynb_to_markdown(PYBOOST_DIR / nb_name, PYBOOST_DIR / md_name)
        print(f"[ipynb] {md_name}: {res}")

    # 2. GitHub Py-Boost Tutorials 1-4
    for pdf_path in sorted(PYBOOST_DIR.glob("Py-Boost_tutorials_Tutorial_*.pdf")):
        md_path = pdf_path.with_suffix(".md")
        res = convert_github_tutorial_pdf(pdf_path, md_path)
        print(
            f"[tutorial] {md_path.name}: {res['code_cells']} code cells, "
            f"{res['chars']:,} chars, ast_errors={len(res['ast_errors'])}"
        )
        for prompt, err in res["ast_errors"]:
            print(f"    AST ERROR in {prompt}: {err}")

    # 3. Kaggle CAFA 6 solution writeups
    for pdf_name in [
        "2nd solution of CAFA 6_ py-boost, GCN, and articles data.pdf",
        "3rd place solution.pdf",
    ]:
        pdf_path = PYBOOST_DIR / pdf_name
        md_path = pdf_path.with_suffix(".md")
        res = convert_kaggle_writeup_pdf(pdf_path, md_path)
        print(f"[writeup] {md_path.name}: {res}")


def verify_all_markdowns() -> None:
    target_mds = [p.with_suffix(".md") for p in sorted(PYBOOST_DIR.glob("*.pdf"))]
    lig_re = re.compile(r"[\ufb00-\ufb06\u00a0]")
    chrome_re = re.compile(r"04/07/2026,\s*21:3\d|blob/master/tutorials/.*\d+/\d+")
    py_block_re = re.compile(r"```python\n(.*?)\n```", re.DOTALL)
    dup_iter_re = re.compile(r"(\[\d{2}:\d{2}:\d{2}\]\s+Iter\s+\d+;[^\n]*)\n(\[\d{2}:\d{2}:\d{2}\]\s+Iter\s+\d+;[^\n]*)")

    for md_path in target_mds:
        text = md_path.read_text(encoding="utf-8")
        n_lig = len(lig_re.findall(text))
        n_chrome = len(chrome_re.findall(text))
        py_blocks = py_block_re.findall(text)
        ast_errs = []
        for idx, blk in enumerate(py_blocks, start=1):
            err = _check_python_cell_ast(blk)
            if err:
                ast_errs.append((idx, err))
        dup_iters = [
            (m.group(1), m.group(2))
            for m in dup_iter_re.finditer(text)
            if m.group(1)[:22] == m.group(2)[:22]
        ]
        print(
            f"[verify] {md_path.name}: {len(text):,} chars, {text.count(chr(10))} lines | "
            f"ligatures={n_lig}, chrome={n_chrome}, py_blocks={len(py_blocks)}, "
            f"ast_errs={len(ast_errs)}, dup_iter_lines={len(dup_iters)}"
        )
        for idx, err in ast_errs:
            print(f"    AST ERR block #{idx}: {err}")
        for a, b in dup_iters:
            print(f"    DUP ITER:\n      {a}\n      {b}")


if __name__ == "__main__":
    import sys
    if "--verify" in sys.argv:
        verify_all_markdowns()
    else:
        main()
