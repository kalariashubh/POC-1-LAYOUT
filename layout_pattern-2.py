"""
layout_pattern-2.py  –  v8  (label-visible extraction + full coverage + prefix-group union)
================================================================================
Extracts beam reinforcement details from structural PDF drawings
using GPT-4o Vision API.

How it works
------------
1.  All PDFs in the  input/  folder are discovered automatically.
2.  Each PDF page is rendered at high DPI.
3.  The page is split into an N×M grid of OVERLAPPING tiles.
4.  Every tile is sent individually to GPT-4o.
5.  Results from all tiles are MERGED by beam_id (cross-tile merge).
6.  One grid-overview debug image is saved per page.

Output layout
-------------
  input/
    drawing1.pdf
  output/
    drawing1/
      drawing1.json          ← extracted beam data
      drawing1_debug.png     ← grid overview (single-page PDF)
                               drawing1_p2_debug.png for page 2, etc.

Usage
-----
  pip install openai pymupdf pillow
  export OPENAI_API_KEY="sk-..."        # Windows: set OPENAI_API_KEY=sk-...

  python layout_pattern-2.py
  python layout_pattern-2.py --dpi 400
  python layout_pattern-2.py --tile-rows 6 --tile-cols 6
  python layout_pattern-2.py --overlap 80
"""

import os
import re
import sys
import json
import base64
import argparse
import textwrap
import io
from pathlib import Path
from typing import Optional

# ── third-party ───────────────────────────────────────────────────────────────
try:
    import fitz  # PyMuPDF
except ImportError:
    sys.exit("PyMuPDF not installed.  Run:  pip install pymupdf")

try:
    from openai import OpenAI
except ImportError:
    sys.exit("openai not installed.  Run:  pip install openai")

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    sys.exit("Pillow not installed.  Run:  pip install pillow")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
INPUT_DIR    = "input"    # folder to scan for PDFs
OUTPUT_DIR   = "output"   # root output folder

PDF_DPI      = 600
GPT_MODEL    = "gpt-4o"
MAX_TOKENS   = 8000
TEMPERATURE  = 0
TILE_ROWS    = 5
TILE_COLS    = 5
TILE_OVERLAP = 100   # pixels each side — keeps boundary beams fully visible
Image.MAX_IMAGE_PIXELS = None


# ─────────────────────────────────────────────────────────────────────────────
# EXTRACTION PROMPT
# ─────────────────────────────────────────────────────────────────────────────
EXTRACTION_PROMPT = textwrap.dedent("""
You are a senior structural engineer reading beam cross-section detail
drawings. This image is ONE SMALL TILE cropped from a larger drawing sheet.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHAT TO EXTRACT vs WHAT TO SKIP
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXTRACT a beam if: its LABEL (beam ID) is fully readable at the bottom.
  The label may look like:  B3b(200x600)  B14c  B58d-300X600
  If you can read the label completely → extract this beam.

SKIP a beam only if: the label itself is cut off or unreadable.

IMPORTANT: If the cross-section rectangle or some bars are partially
cut at the TOP or SIDES of the tile, that is fine — extract whatever
bars you CAN see. Do NOT skip the beam just because the top is cut.
Another overlapping tile will capture the missing bars, and the two
partial results will be merged together automatically.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
VERTICAL LAYOUT OF EVERY BEAM
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ╔══════════════════════════╗  ← TOP: cross-section rectangle
  ║  bar annotations drawn   ║    All bars (3-T12(B) etc.) are
  ║  INSIDE this rectangle   ║    inside or pointing into this box.
  ╚══════════════════════════╝
        ┌──────────────┐         ← MIDDLE: stirrup table (2-3 rows)
        │ dia  │spacing│           directly below the rectangle
        └──────────────┘
  B3b(200x600)                  ← BOTTOM: beam label (always lowest)

ABOVE-ONLY RULE:
  Everything belonging to a beam is ABOVE its label line.
  NOTHING below the label belongs to this beam.
  Text below a label is the stirrup/bars of the beam below — ignore it.

OWN-RECTANGLE RULE:
  A beam's bars are ONLY those inside ITS OWN rectangle.
  Do NOT read bars from a neighbouring rectangle (left or right).
  Rectangles have clear drawn borders — stay within them.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RULE 1 — BEAM ID
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
The label is the LOWEST text beneath a cross-section rectangle.
  B1a(200x750)   → beam_id = "B1a"
  B14c(200x600)  → beam_id = "B14c"
  B58d-600X600   → beam_id = "B58d"
  BK1, STB1, LB1 → beam_id exactly as written

  • Extract ONLY the part BEFORE the bracket "(" or hyphen "-".
  • NEVER include size numbers in the beam_id.
  • NEVER invent an ID you cannot clearly read.
  • Skip a beam ONLY when the label itself is unreadable/cut off.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RULE 2 — SIZE  (depth is ALWAYS null)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
depth = ALWAYS null.

A) Size in label:  B1a(200x750)  or  B58d-600X600
   → width = first number, length = second number

B) Size from mm annotations on rectangle sides (when not in label):
   → width = horizontal mm,  length = vertical mm

C) width and length are integers (mm) or null.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RULE 3 — REINFORCEMENT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Extract all bar annotations you can see INSIDE this beam's rectangle,
ABOVE the label. If some bars are cut at the tile top edge, extract
only what is visible — missing bars will come from the adjacent tile.

Bar labels in () are ALWAYS LETTERS: (A)(B)(C)(D)(E)(F)(G)(H)(TH)(EX)(X)(Y)
Never numbers like (09)(01).

PARSING:
P1 — Strip leading "+":  "+2-T12(C)" → "2-T12(C)"
P2 — Combined "+" bars — split and copy label to all parts:
     "2-16T+1-12T(TH)"  → ["2-16T(TH)", "1-12T(TH)"]
     "2-20T+1-16T(TH)"  → ["2-20T(TH)", "1-16T(TH)"]
P3 — Keep notation as-is: "3-T12(B)" and "3-12T(B)" both valid.
P4 — Strip these words entirely (keep only the bar part):
     BOTH FACE / BOTH FACES / EXTRA STPS / U-BEND
     "2-T10 BOTH FACE" → "2-T10"
     "2-T10(EXTRA STPS.)" → "2-T10"
P5 — Order: top bars → extra top → bottom bars → extra bottom → face bars.
P6 — Do NOT include the stirrup bar in reinforcement.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RULE 4 — STIRRUPS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Small table directly BELOW the rectangle, ABOVE the label:
  Row 1 → dia:     T8 / T10 / 2-8T / 2-10T
  Row 2 → spacing: 100 / 150 / 200 / 100 C/C
  Row 3 → zone:    ALL / REST / END  ← IGNORE completely

  dia     = Row 1 only.  e.g. ["T8"]
  spacing = Row 2 only as "<number> C/C".  e.g. ["100 C/C"]
            NEVER include zone words (ALL/REST/END/MID).

If the stirrup table is cut at the tile edge, extract what is visible;
leave the field as [] if nothing is readable.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUTPUT FORMAT — return ONLY valid JSON, no markdown, no extra text.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{
  "beams": [
    {
      "beam_id": "B3b",
      "size": { "width": 200, "depth": null, "length": 600 },
      "reinforcement": ["3-T12(B)", "2-T12(C)", "3-T12(A)"],
      "stirrups": { "dia": ["T8"], "spacing": ["100 C/C"] }
    }
  ]
}

Return {"beams": []} only when NO beam label is readable in this tile.

FINAL CHECKLIST:
  ✓ depth = null always.
  ✓ spacing = "NNN C/C" only — never ALL/REST/END/MID.
  ✓ Labels in () = letters only, never numbers.
  ✓ Extract beam if label readable — even if cross-section is partially cut.
  ✓ Bars ABOVE the label only, inside own rectangle only.
  ✓ Strip BOTH FACE / EXTRA STPS — keep only the bar notation.
  ✓ Never invent beam IDs.
""")


# ─────────────────────────────────────────────────────────────────────────────
# PDF PAGE → HIGH-RES PNG BYTES
# ─────────────────────────────────────────────────────────────────────────────

def render_page(pdf_path: str, page_num: int, dpi: int) -> bytes:
    doc = fitz.open(pdf_path)
    pix = doc[page_num].get_pixmap(
        matrix=fitz.Matrix(dpi / 72.0, dpi / 72.0), alpha=False
    )
    doc.close()
    return pix.tobytes("png")


# ─────────────────────────────────────────────────────────────────────────────
# TILE VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

_GRID_COLOURS = [
    (220,  50,  50, 180),   # red
    ( 50, 150, 220, 180),   # blue
    ( 50, 200,  80, 180),   # green
    (220, 160,  30, 180),   # amber
    (160,  50, 220, 180),   # purple
]


def save_grid_overview(png_bytes: bytes,
                       rows: int, cols: int, overlap: int,
                       out_path: Path) -> None:
    """
    Save the full-page image annotated with the tile grid.

    Each tile cell is drawn with:
      - A semi-transparent coloured rectangle showing the OVERLAP region
      - A solid coloured border showing the actual tile boundary
      - A label "r<R>c<C>" in the top-left corner of each cell
    """
    base = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    W, H = base.size

    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw    = ImageDraw.Draw(overlay)

    step_w = W / cols
    step_h = H / rows

    for r in range(rows):
        for c in range(cols):
            colour = _GRID_COLOURS[c % len(_GRID_COLOURS)]

            # Nominal (no-overlap) cell boundary
            nx0 = int(c * step_w)
            ny0 = int(r * step_h)
            nx1 = int((c + 1) * step_w)
            ny1 = int((r + 1) * step_h)

            # Actual (with-overlap) tile boundary
            ax0 = max(0, nx0 - overlap)
            ay0 = max(0, ny0 - overlap)
            ax1 = min(W, nx1 + overlap)
            ay1 = min(H, ny1 + overlap)

            # Semi-transparent fill for the overlap region only
            fill_colour = colour[:3] + (30,)
            draw.rectangle([ax0, ay0, ax1, ay1], fill=fill_colour)

            # Solid border for the actual tile boundary
            border_colour = colour[:3] + (200,)
            draw.rectangle([ax0, ay0, ax1 - 1, ay1 - 1],
                           outline=border_colour, width=3)

            # Dashed nominal boundary
            nominal_colour = colour[:3] + (120,)
            draw.rectangle([nx0, ny0, nx1 - 1, ny1 - 1],
                           outline=nominal_colour, width=1)

            # Label in the corner
            label = f" r{r}c{c} "
            try:
                font = ImageFont.truetype("arial.ttf", size=28)
            except Exception:
                font = ImageFont.load_default()

            bbox = draw.textbbox((ax0 + 6, ay0 + 6), label, font=font)
            draw.rectangle(bbox, fill=(0, 0, 0, 160))
            draw.text((ax0 + 6, ay0 + 6), label, fill=(255, 255, 255, 255),
                      font=font)

    composite = Image.alpha_composite(base, overlay).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    composite.save(str(out_path))
    print(f"    [GRID]  saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# TILING
# ─────────────────────────────────────────────────────────────────────────────

def tile_image(png_bytes: bytes,
               rows: int = TILE_ROWS,
               cols: int = TILE_COLS,
               overlap: int = TILE_OVERLAP) -> list:
    """
    Split a full-page PNG into an (rows × cols) grid of overlapping tiles.
    Each tile extends `overlap` pixels beyond its nominal boundary in every
    direction so no beam at a grid line is cut in half.
    Returns list of {"row": int, "col": int, "b64": str}
    """
    img  = Image.open(io.BytesIO(png_bytes))
    W, H = img.size

    step_w = W / cols
    step_h = H / rows

    tiles = []
    for r in range(rows):
        for c in range(cols):
            x0 = max(0, int(c * step_w) - overlap)
            y0 = max(0, int(r * step_h) - overlap)
            x1 = min(W, int((c + 1) * step_w) + overlap)
            y1 = min(H, int((r + 1) * step_h) + overlap)

            tile = img.crop((x0, y0, x1, y1))
            buf  = io.BytesIO()
            tile.save(buf, "PNG")
            b64  = base64.b64encode(buf.getvalue()).decode("utf-8")
            tiles.append({"row": r, "col": c, "b64": b64})

    return tiles


# ─────────────────────────────────────────────────────────────────────────────
# JSON REPAIR
# ─────────────────────────────────────────────────────────────────────────────

def _repair_truncated_json(raw: str) -> Optional[dict]:
    pos = raw.find('"beams"')
    if pos == -1:
        return None
    arr = raw.find('[', pos)
    if arr == -1:
        return None

    complete, i, n = [], arr + 1, len(raw)
    while i < n:
        while i < n and raw[i] in ' \t\n\r,':
            i += 1
        if i >= n or raw[i] != '{':
            break
        depth, start, in_str, esc, found = 0, i, False, False, False
        for j in range(i, n):
            ch = raw[j]
            if esc:                    esc = False;          continue
            if ch == '\\' and in_str:  esc = True;           continue
            if ch == '"':              in_str = not in_str;  continue
            if in_str:                 continue
            if   ch == '{':            depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    try:    complete.append(json.loads(raw[start:j + 1]))
                    except: pass
                    i, found = j + 1, True
                    break
        if not found:
            break

    return {"beams": complete} if complete else None


# ─────────────────────────────────────────────────────────────────────────────
# GPT-4o CALL
# ─────────────────────────────────────────────────────────────────────────────

def call_gpt_vision(client: OpenAI, b64_image: str) -> dict:
    response = client.chat.completions.create(
        model=GPT_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url":    f"data:image/png;base64,{b64_image}",
                        "detail": "high",
                    },
                },
                {"type": "text", "text": EXTRACTION_PROMPT},
            ],
        }],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
    )
    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        repaired = _repair_truncated_json(raw)
        if repaired:
            return repaired
        print(f"\n      [WARN] JSON error: {exc}  |  snippet: {raw[:200]}")
        return {"beams": []}


# ─────────────────────────────────────────────────────────────────────────────
# NORMALISATION
# ─────────────────────────────────────────────────────────────────────────────

_COMBINED_RE     = re.compile(r"(\d+[-–][T]?\d+T?)\+(\d+[-–][T]?\d+T?)(\([^)]*\))?", re.I)
_LEADING_PLUS_RE = re.compile(r"^\+")
_BARE_NUMBER_RE  = re.compile(r"^\d+$")
_ZONE_WORDS_RE   = re.compile(
    r"^(ALL|REST|END|MID|ZONE|END\s*ZONE|MID\s*ZONE|MIDDLE|INTERMEDIATE)$", re.I
)
_STRIP_SUFFIXES_RE = re.compile(
    r"\s*[\(\[]?\s*BOTH\s+FACES?\s*[\)\]]?"       # (BOTH FACE) / BOTH FACES
    r"|\s*[\(\[]?\s*EXTRA\s+STPS?\.?\s*[\)\]]?"   # (EXTRA STPS.)
    r"|\s*[\(\[]?\s*U[-\s]?BEND\s*[\)\]]?",       # (U-BEND)
    re.IGNORECASE,
)


def _clean_bar(bar: str) -> str:
    bar = _STRIP_SUFFIXES_RE.sub("", bar).strip()
    bar = re.sub(r"\(\s*\)\s*$", "", bar).strip()  # remove empty "()"
    return bar


def _split_combined_bars(raw: str) -> list:
    raw = _LEADING_PLUS_RE.sub("", raw.strip())
    m   = _COMBINED_RE.search(raw)
    if m:
        sfx = m.group(3) or ""
        return [f"{m.group(1)}{sfx}", f"{m.group(2)}{sfx}"]
    return [raw]


def _normalise_reinforcement_list(items: list) -> list:
    result = []
    for item in items:
        if not isinstance(item, str): continue
        item = item.strip()
        if not item: continue
        for bar in _split_combined_bars(item):
            bar = _clean_bar(bar.strip())
            if bar:
                result.append(bar)
    return result


def _normalise_stirrups_dict(stirrups: dict) -> dict:
    raw_dia, raw_spacing = stirrups.get("dia", []), stirrups.get("spacing", [])
    spacing_out = []
    for s in raw_spacing:
        s = str(s).strip()
        if _ZONE_WORDS_RE.match(s): continue
        if _BARE_NUMBER_RE.match(s):
            # FIX: drop spacings below 50mm — real stirrup spacing is never that small
            if int(s) < 50: continue
            spacing_out.append(f"{s} C/C"); continue
        if re.search(r"\d", s):
            if "C/C" not in s.upper(): s = f"{s} C/C"
            # FIX: extract numeric part and drop if < 50mm
            m = re.search(r'\d+', s)
            if m and int(m.group()) < 50: continue
            spacing_out.append(s)
    return {
        "dia":     [str(d).strip() for d in raw_dia if str(d).strip()],
        "spacing": spacing_out,
    }


def _normalise_size(size: dict) -> dict:
    def to_int(v):
        if v is None: return None
        try:    return int(float(str(v).replace(",", "").strip()))
        except: return None
    return {
        "width":  to_int(size.get("width")),
        "depth":  None,
        "length": to_int(size.get("length")),
    }


def normalise_beam(raw: dict) -> dict:
    stirrups      = _normalise_stirrups_dict(raw.get("stirrups", {}))
    reinforcement = _normalise_reinforcement_list(raw.get("reinforcement", []))

    # FIX: remove stirrup bars that leaked into the reinforcement list.
    # GPT sometimes includes the stirrup dia (e.g. "2-8T") as a bar — strip it.
    stirrup_dia_set = set(stirrups["dia"])
    reinforcement = [b for b in reinforcement if b not in stirrup_dia_set]

    return {
        "beam_id":       str(raw.get("beam_id", "")).strip(),
        "size":          _normalise_size(raw.get("size", {})),
        "reinforcement": reinforcement,
        "stirrups":      stirrups,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CROSS-TILE MERGE
# ─────────────────────────────────────────────────────────────────────────────

def _dedup_ordered(lst: list) -> list:
    seen, out = set(), []
    for item in lst:
        if item not in seen:
            seen.add(item); out.append(item)
    return out


def merge_beam_data(existing: dict, new: dict) -> None:
    """
    Merge `new` into `existing` in-place.
    Called when the same beam_id appears in multiple overlapping tiles.
    """
    for field in ("width", "length"):
        if existing["size"][field] is None and new["size"][field] is not None:
            existing["size"][field] = new["size"][field]

    existing_set = set(existing["reinforcement"])
    for bar in new["reinforcement"]:
        if bar and bar not in existing_set:
            existing["reinforcement"].append(bar)
            existing_set.add(bar)

    existing["stirrups"]["dia"] = _dedup_ordered(
        existing["stirrups"]["dia"] + new["stirrups"]["dia"]
    )
    existing["stirrups"]["spacing"] = _dedup_ordered(
        existing["stirrups"]["spacing"] + new["stirrups"]["spacing"]
    )


# ─────────────────────────────────────────────────────────────────────────────
# PER-PDF PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def process_pdf(pdf_path: str,
                client: OpenAI,
                tile_rows: int,
                tile_cols: int,
                pdf_out_dir: Path) -> list:

    pdf_stem = Path(pdf_path).stem
    print(f"\n{'─' * 65}")
    print(f"  PDF : {pdf_path}")
    print(f"  Out : {pdf_out_dir}")
    print(f"{'─' * 65}")

    doc   = fitz.open(pdf_path)
    n_pgs = len(doc)
    doc.close()

    beam_map: dict = {}

    for pg in range(n_pgs):
        print(f"\n  Page {pg + 1}/{n_pgs} — rendering at {PDF_DPI} DPI …")
        png_bytes = render_page(pdf_path, pg, PDF_DPI)

        # ── Grid overview debug image ───────────────────────────────────
        # Single-page PDF  → <stem>_debug.png
        # Multi-page PDF   → <stem>_p1_debug.png, <stem>_p2_debug.png, ...
        page_prefix = pdf_stem if n_pgs == 1 else f"{pdf_stem}_p{pg + 1}"
        debug_path  = pdf_out_dir / f"{page_prefix}_debug.png"
        save_grid_overview(png_bytes, tile_rows, tile_cols, TILE_OVERLAP, debug_path)

        # ── Tiling ─────────────────────────────────────────────────────
        tiles = tile_image(png_bytes, rows=tile_rows, cols=tile_cols,
                           overlap=TILE_OVERLAP)
        print(f"  Grid: {tile_rows} × {tile_cols} = {len(tiles)} tiles  "
              f"(overlap {TILE_OVERLAP}px each side)")

        for t in tiles:
            tag = f"r{t['row']}c{t['col']}"

            print(f"    [{tag}] → GPT-4o … ", end="", flush=True)
            result    = call_gpt_vision(client, t["b64"])
            raw_beams = result.get("beams", [])

            n_new, n_merged = 0, 0
            for raw in raw_beams:
                beam = normalise_beam(raw)
                bid  = beam["beam_id"]
                if not bid:
                    continue
                if bid not in beam_map:
                    beam_map[bid] = beam
                    n_new += 1
                else:
                    merge_beam_data(beam_map[bid], beam)
                    n_merged += 1

            ids = [normalise_beam(r)["beam_id"] for r in raw_beams
                   if normalise_beam(r)["beam_id"]]
            print(f"found {len(raw_beams)}  (+{n_new} new, {n_merged} merged)  {ids}")

    all_beams = list(beam_map.values())
    print(f"\n  Total unique beams: {len(all_beams)}")
    return all_beams


# ─────────────────────────────────────────────────────────────────────────────
# PREFIX-GROUP UNION
# Beams like B1a, B1b, B1c share the same numeric prefix "B1".
# After all tiles are processed, their reinforcement/stirrups are unioned
# so every member of the group ends up with the complete combined data.
# Each beam still keeps its own individual size.
# ─────────────────────────────────────────────────────────────────────────────

def _beam_group_prefix(beam_id: str) -> Optional[str]:
    """
    Return the group prefix if beam_id ends with a lowercase letter suffix,
    otherwise return None (beam is a standalone — not part of a letter group).

    Examples:
      "B1a"   → "B1"      (group with B1b, B1c, ...)
      "B14c"  → "B14"     (group with B14a, B14b, ...)
      "B51m"  → "B51"
      "B2"    → None       (ends in digit — standalone)
      "BK1"   → None       (ends in digit — standalone)
      "STB1"  → None
    """
    m = re.match(r'^([A-Za-z]+\d+)([a-z]+)$', beam_id)
    return m.group(1) if m else None


def apply_prefix_group_union(beam_map: dict) -> None:
    """
    For every group of beams sharing the same numeric prefix
    (e.g. B1a + B1b + B1c → prefix "B1"):

      1. Compute the UNION of reinforcement from all members.
      2. Write that union back into EVERY member's reinforcement list.
      3. Do the same for stirrups.dia and stirrups.spacing.
      4. Each beam keeps its OWN size (width / length unchanged).
    """
    from collections import defaultdict

    groups: dict = defaultdict(list)
    for bid in beam_map:
        prefix = _beam_group_prefix(bid)
        if prefix:
            groups[prefix].append(bid)

    for prefix, ids in groups.items():
        if len(ids) < 2:
            continue

        seen_r, union_r = set(), []
        for bid in ids:
            for bar in beam_map[bid]["reinforcement"]:
                if bar and bar not in seen_r:
                    seen_r.add(bar)
                    union_r.append(bar)

        seen_d, union_d = set(), []
        for bid in ids:
            for d in beam_map[bid]["stirrups"]["dia"]:
                if d and d not in seen_d:
                    seen_d.add(d)
                    union_d.append(d)

        seen_s, union_s = set(), []
        for bid in ids:
            for s in beam_map[bid]["stirrups"]["spacing"]:
                if s and s not in seen_s:
                    seen_s.add(s)
                    union_s.append(s)

        for bid in ids:
            beam_map[bid]["reinforcement"]       = list(union_r)
            beam_map[bid]["stirrups"]["dia"]     = list(union_d)
            beam_map[bid]["stirrups"]["spacing"] = list(union_s)

        print(f"  [UNION] prefix='{prefix}'  members={sorted(ids)}"
              f"  →  {len(union_r)} bars, dia={union_d}, spacing={union_s}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Extract beam details from all PDFs in input/ using GPT-4o "
                    "(grid tile approach).  Run with no arguments."
    )
    parser.add_argument(
        "--dpi", type=int, default=PDF_DPI,
        help=f"Render resolution in DPI (default: {PDF_DPI})"
    )
    parser.add_argument(
        "--tile-rows", type=int, default=TILE_ROWS,
        help=f"Number of tile rows (default: {TILE_ROWS})"
    )
    parser.add_argument(
        "--tile-cols", type=int, default=TILE_COLS,
        help=f"Number of tile columns (default: {TILE_COLS})"
    )
    parser.add_argument(
        "--overlap", type=int, default=TILE_OVERLAP,
        help=f"Overlap pixels per side (default: {TILE_OVERLAP})"
    )
    args = parser.parse_args()

    # ── API key ───────────────────────────────────────────────────────────
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        sys.exit(
            "\n[ERROR] OPENAI_API_KEY not set.\n"
            "        Linux/Mac : export OPENAI_API_KEY='sk-...'\n"
            "        Windows   : set OPENAI_API_KEY=sk-...\n"
        )
    client = OpenAI(api_key=api_key)

    # ── Discover PDFs in input/ ───────────────────────────────────────────
    input_dir = Path(INPUT_DIR)
    if not input_dir.is_dir():
        sys.exit(
            f"\n[ERROR] Input folder '{INPUT_DIR}/' not found.\n"
            f"        Create it and drop your PDF files inside.\n"
        )

    pdf_paths = sorted(input_dir.glob("*.pdf"))
    if not pdf_paths:
        sys.exit(
            f"\n[ERROR] No PDF files found in '{INPUT_DIR}/'.\n"
            f"        Drop your PDF files there and run again.\n"
        )

    print(f"\n[INFO] Found {len(pdf_paths)} PDF(s) in '{INPUT_DIR}/':")
    for p in pdf_paths:
        print(f"        {p.name}")

    # ── Process each PDF independently ───────────────────────────────────
    for pdf_path in pdf_paths:
        pdf_stem    = pdf_path.stem
        pdf_out_dir = Path(OUTPUT_DIR) / pdf_stem
        pdf_out_dir.mkdir(parents=True, exist_ok=True)

        beams = process_pdf(
            str(pdf_path), client,
            tile_rows   = args.tile_rows,
            tile_cols   = args.tile_cols,
            pdf_out_dir = pdf_out_dir,
        )

        # ── Build beam map for dedup + prefix-group union ─────────────
        global_map: dict = {}
        for beam in beams:
            bid = beam["beam_id"]
            if bid not in global_map:
                global_map[bid] = beam
            else:
                merge_beam_data(global_map[bid], beam)

        # ── Dedup each beam's own lists ───────────────────────────────
        for beam in global_map.values():
            beam["reinforcement"]       = _dedup_ordered(beam["reinforcement"])
            beam["stirrups"]["dia"]     = _dedup_ordered(beam["stirrups"]["dia"])
            beam["stirrups"]["spacing"] = _dedup_ordered(beam["stirrups"]["spacing"])

        # ── Prefix-group union: B1a + B1b → shared reinforcement ─────
        print(f"\n{'─' * 65}")
        print("  Applying prefix-group union (B1a+B1b → same reinforcement) …")
        apply_prefix_group_union(global_map)

        final_beams = list(global_map.values())

        # ── Write JSON output ─────────────────────────────────────────
        json_path = pdf_out_dir / f"{pdf_stem}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"beams": final_beams}, f, indent=2, ensure_ascii=False)

        print(f"\n{'═' * 65}")
        print(f"  ✅  {pdf_stem}")
        print(f"      Unique beams : {len(final_beams)}")
        print(f"      JSON         : {json_path.resolve()}")
        print(f"      Debug img    : {pdf_out_dir.resolve()}/")
        print(f"{'═' * 65}\n")

    print("\n✅  All PDFs processed.\n")


if __name__ == "__main__":
    main()