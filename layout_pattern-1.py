"""
layout_pattern-1.py
====================
Extracts beam reinforcement details from ALL PDFs in the ./input/ folder
using GPT-4o Vision API (horizontal stripes).

Output layout
-------------
  input/
    1.pdf
    layout1.pdf
    ...
  output/
    1/
      1.json          ← extracted beams
      1_debug.png     ← stripe overview image
    layout1/
      layout1.json
      layout1_debug.png
    ...

Run
---
  pip install openai pymupdf pillow
  set OPENAI_API_KEY=sk-...          (Windows)
  export OPENAI_API_KEY="sk-..."     (Mac / Linux)

  python layout_pattern-1.py
  python layout_pattern-1.py --stripes 7 --overlap 50 --dpi 600
  python layout_pattern-1.py --no-debug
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
INPUT_DIR   = Path("input")    # folder containing source PDFs
OUTPUT_DIR  = Path("output")   # root output folder

Image.MAX_IMAGE_PIXELS = None

PDF_DPI        = 600
GPT_MODEL      = "gpt-4o"
MAX_TOKENS     = 8000
TEMPERATURE    = 0

STRIPE_COUNT   = 7    # horizontal stripes per page
STRIPE_OVERLAP = 10   # px of BOTTOM overlap for all stripes except the last

# ─────────────────────────────────────────────────────────────────────────────
# EXTRACTION PROMPT
# ─────────────────────────────────────────────────────────────────────────────
EXTRACTION_PROMPT = textwrap.dedent("""
You are a senior structural engineer reading beam cross-section detail
drawings. This image is ONE HORIZONTAL STRIPE cropped from a larger
structural drawing sheet. It spans the FULL WIDTH of the original page
but shows only a portion of its height.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHAT TO EXTRACT vs WHAT TO SKIP
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXTRACT a beam if:  its LABEL (beam ID) is fully readable.
SKIP a beam only if: the label is cut off or unreadable.

If the cross-section rectangle or some bars are cut at the TOP or
BOTTOM edge of this stripe, that is fine — extract whatever you CAN
see. An adjacent overlapping stripe will capture the rest, and the two
partial results are merged automatically by the program.

NEVER skip a beam just because some bars are cut at the stripe edge.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
VERTICAL LAYOUT OF EVERY BEAM
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ╔══════════════════════════╗  ← cross-section rectangle (TOP)
  ║  bar annotations drawn   ║    3-T12(B), 2-T16(E), etc.
  ║  INSIDE this rectangle   ║    are inside or point into this box
  ╚══════════════════════════╝
        ┌──────────────┐         ← stirrup table (MIDDLE, 2-3 rows)
        │ dia  │spacing│
        └──────────────┘
  B3b(200x600)                  ← beam LABEL (always the LOWEST item)

ABOVE-ONLY RULE:
  Everything belonging to a beam is ABOVE its label.
  NOTHING below the label belongs to this beam.
  Text below a label = stirrup/bars of the NEXT beam row below.

OWN-RECTANGLE RULE:
  Each beam's bars are ONLY those inside ITS OWN rectangle.
  Do NOT read bars from the neighbouring rectangle to the left or right.
  Every rectangle has clear drawn borders.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RULE 1 — BEAM ID
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
The label is the LOWEST text beneath a cross-section rectangle:
  B1a(200x750)   → beam_id = "B1a"
  B14c(200x600)  → beam_id = "B14c"
  B58d-600X600   → beam_id = "B58d"
  BK1, STB1, LB1, B10, B11a, B11b → beam_id exactly as written

  • Extract ONLY the part BEFORE the bracket "(" or hyphen "-".
  • NEVER include size numbers in beam_id.
  • NEVER invent an ID you cannot clearly read.
  • Skip a beam ONLY when its label is cut off or unreadable.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RULE 2 — SIZE  (depth is ALWAYS null)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
depth = ALWAYS null.

A) Size in the label:  B1a(200x750)  or  B58d-600X600
   → width = first number,  length = second number

B) Size from mm annotations on rectangle sides (when not in label):
   → width = horizontal ,  length = vertical 

C) width and length are integers (mm) or null.

D) length is most probably the larger number (the longer dimension).
                                    
E) If size is not mentioned beside the beam label, then it will definitely be mentioned beside the drawing in small drawing with labelled as number:number format extract it from there.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RULE 3 — REINFORCEMENT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Extract all bar annotations visible INSIDE this beam's rectangle,
ABOVE the label. If bars are cut at the stripe top/bottom, extract
what is visible — the adjacent stripe supplies the rest.

Bar labels in () are ALWAYS LETTERS: (A)(B)(C)(D)(E)(F)(G)(H)(TH)(EX)(X)(Y)
Never numbers like (09) or (01).

PARSING:
P1 — Strip leading "+":  "+2-T12(C)" → "2-T12(C)", "+2-T12(D)" → "2-T12(D)"
P2 — Strip ending "+":   "3-T12(A)+" → "3-T12(A)"
P3 — Combined "+" bars — split and copy label to ALL parts:
     "2-16T+1-12T(TH)"  → ["2-16T", "1-12T"]
     "2-20T+1-16T(TH)"  → ["2-20T", "1-16T"]
     "3-T12+2-T16(EX)"  → ["3-T12", "2-T16"]
P4 — Keep notation as written: "3-T12(B)" and "3-12T(B)" both valid.
P5 — Strip these suffixes (keep only the bar part):
     "2-T10 BOTH FACE"        → "2-T10"
     "2-T10(BOTH FACE)"       → "2-T10"
     "2-T10(EXTRA STPS.)"     → "2-T10"
     Remove: BOTH FACE, BOTH FACES, EXTRA STPS, U-BEND
P6 — Order: top bars → extra top → bottom bars → extra bottom → face bars.
P7 — Do NOT include the stirrup bar in reinforcement.
P8 - Ignore the words like (CHIPYA) in the final json output.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RULE 4 — STIRRUPS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Small table directly BELOW the rectangle, ABOVE the label:
  Row 1 → dia:     T8 / T10 / 2-8T / 2-10T
  Row 2 → spacing: 100 / 150 / 200 / 100 C/C
  Row 3 → zone:    ALL / REST / END  ← IGNORE completely

  dia     = Row 1 values only.  e.g. ["T8"], ["2-8T", "2-8T"], etc.
  spacing = Row 2 formatted as "<number> C/C".  e.g. ["100 C/C"]
            NEVER include zone words (ALL/REST/END/MID).

Two-zone example:
  2-8T / 100 / REST  |  2-8T / 150 / ALL
  → dia: ["2-8T", "2-8T"],  spacing: ["100 C/C", "150 C/C"]

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUTPUT — return ONLY valid JSON, no markdown, no extra text.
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

Return {"beams": []} only when NO beam label is readable in this stripe.

CHECKLIST:
  ✓ depth = null always.
  ✓ spacing = "NNN C/C" only — never ALL/REST/END/MID.
  ✓ Labels in () = letters only, never numbers.
  ✓ Extract beam if label readable — even if cross-section partially cut.
  ✓ Bars ABOVE the label only, inside own rectangle only.
  ✓ Strip BOTH FACE / EXTRA STPS — keep only the bar notation.
  ✓ Never invent beam IDs.
  ✓ Don't skip a beam just because some bars are cut at the stripe edge.
  ✓ Don't extract data from other beams' rectangles.
  ✓ Don't extract data from other stripes (overlap handles that).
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
# HORIZONTAL STRIPE CREATION
# ─────────────────────────────────────────────────────────────────────────────

def make_stripes(png_bytes: bytes,
                 n_stripes: int = STRIPE_COUNT,
                 overlap: int   = STRIPE_OVERLAP) -> list:
    """
    Split a full-page PNG into N horizontal stripes (full width).
    All stripes except the last get `overlap` px of BOTTOM overlap.
    Last stripe has exact nominal bounds — no overlap.
    Returns list of {"stripe": int, "y0": int, "y1": int, "b64": str}
    """
    img  = Image.open(io.BytesIO(png_bytes))
    W, H = img.size
    step = H / n_stripes

    stripes = []
    for s in range(n_stripes):
        y0_nom  = int(s * step)
        y1_nom  = int((s + 1) * step)
        is_last = (s == n_stripes - 1)

        y0 = y0_nom
        y1 = y1_nom if is_last else min(H, y1_nom + overlap)

        stripe = img.crop((0, y0, W, y1))
        buf    = io.BytesIO()
        stripe.save(buf, "PNG")
        b64    = base64.b64encode(buf.getvalue()).decode("utf-8")
        stripes.append({"stripe": s, "y0": y0, "y1": y1, "b64": b64})

    return stripes


# ─────────────────────────────────────────────────────────────────────────────
# STRIPE DEBUG IMAGE  (single overview PNG per page)
# ─────────────────────────────────────────────────────────────────────────────

_STRIPE_COLOURS = [
    (220,  50,  50),
    ( 50, 150, 220),
    ( 30, 180,  80),
    (220, 140,  30),
    (160,  50, 220),
    ( 20, 190, 190),
]


def save_debug_image(png_bytes: bytes,
                     n_stripes: int,
                     overlap: int,
                     out_path: Path) -> None:
    """
    Save a single annotated PNG showing stripe boundaries and overlap zones.
    Saved directly to out_path (no sub-folder created).
    """
    base    = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    W, H    = base.size
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw    = ImageDraw.Draw(overlay)
    step    = H / n_stripes

    try:
        font = ImageFont.truetype("arial.ttf", size=32)
    except Exception:
        font = ImageFont.load_default()

    for s in range(n_stripes):
        col     = _STRIPE_COLOURS[s % len(_STRIPE_COLOURS)]
        y0_nom  = int(s * step)
        y1_nom  = int((s + 1) * step)
        is_last = (s == n_stripes - 1)
        y1_act  = y1_nom if is_last else min(H, y1_nom + overlap)

        # Light fill over the main zone
        draw.rectangle([0, y0_nom, W, y1_nom], fill=col + (12,))

        # Darker fill + label for the bottom overlap zone
        if not is_last and y1_act > y1_nom:
            draw.rectangle([0, y1_nom, W, y1_act], fill=col + (55,))
            draw.line([(0, y1_act), (W, y1_act)], fill=col + (130,), width=2)
            draw.text((8, y1_nom + 2),
                      f"  overlap {overlap}px ",
                      fill=col + (220,), font=font)

        # Solid nominal boundary line
        draw.line([(0, y0_nom), (W, y0_nom)], fill=col + (220,), width=3)

        # Stripe label
        label = f"  stripe {s}{'  [last]' if is_last else ''}  "
        bbox  = draw.textbbox((6, y0_nom + 6), label, font=font)
        draw.rectangle(bbox, fill=(0, 0, 0, 160))
        draw.text((6, y0_nom + 6), label, fill=(255, 255, 255, 255), font=font)

    composite = Image.alpha_composite(base, overlay).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    composite.save(str(out_path))
    print(f"    [DEBUG IMG] saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# JSON REPAIR
# ─────────────────────────────────────────────────────────────────────────────

def _repair_truncated_json(raw: str) -> Optional[dict]:
    pos = raw.find('"beams"')
    if pos == -1: return None
    arr = raw.find('[', pos)
    if arr == -1: return None

    complete, i, n = [], arr + 1, len(raw)
    while i < n:
        while i < n and raw[i] in ' \t\n\r,': i += 1
        if i >= n or raw[i] != '{': break
        depth, start, in_str, esc, found = 0, i, False, False, False
        for j in range(i, n):
            ch = raw[j]
            if esc:                   esc = False;         continue
            if ch == '\\' and in_str: esc = True;          continue
            if ch == '"':             in_str = not in_str; continue
            if in_str:                continue
            if   ch == '{':           depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    try:    complete.append(json.loads(raw[start:j + 1]))
                    except: pass
                    i, found = j + 1, True
                    break
        if not found: break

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

_COMBINED_RE       = re.compile(r"(\d+[-–][T]?\d+T?)\+(\d+[-–][T]?\d+T?)(\([^)]*\))?", re.I)
_LEADING_PLUS_RE   = re.compile(r"^\+")
_TRAILING_PLUS_RE  = re.compile(r"\+$")
_BARE_NUMBER_RE    = re.compile(r"^\d+$")
_ZONE_WORDS_RE     = re.compile(
    r"^(ALL|REST|END|MID|ZONE|END\s*ZONE|MID\s*ZONE|MIDDLE|INTERMEDIATE)$", re.I
)
_STRIP_SUFFIXES_RE = re.compile(
    r"\s*[\(\[]?\s*BOTH\s+FACES?\s*[\)\]]?"
    r"|\s*[\(\[]?\s*EXTRA\s+STPS?\.?\s*[\)\]]?"
    r"|\s*[\(\[]?\s*U[-\s]?BEND\s*[\)\]]?",
    re.IGNORECASE,
)


def _clean_bar(bar: str) -> str:
    bar = _TRAILING_PLUS_RE.sub("", bar).strip()
    bar = _STRIP_SUFFIXES_RE.sub("", bar).strip()
    bar = re.sub(r"\(\s*\)\s*$", "", bar).strip()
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
            spacing_out.append(f"{s} C/C"); continue
        if re.search(r"\d", s):
            if "C/C" not in s.upper(): s = f"{s} C/C"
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
    return {
        "beam_id":       str(raw.get("beam_id", "")).strip(),
        "size":          _normalise_size(raw.get("size", {})),
        "reinforcement": _normalise_reinforcement_list(raw.get("reinforcement", [])),
        "stirrups":      _normalise_stirrups_dict(raw.get("stirrups", {})),
    }


# ─────────────────────────────────────────────────────────────────────────────
# MERGE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _dedup_ordered(lst: list) -> list:
    seen, out = set(), []
    for item in lst:
        if item not in seen:
            seen.add(item); out.append(item)
    return out


def merge_beam_data(existing: dict, new: dict) -> None:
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
# PREFIX-GROUP UNION
# ─────────────────────────────────────────────────────────────────────────────

def _beam_group_prefix(beam_id: str) -> Optional[str]:
    m = re.match(r'^([A-Za-z]+\d+)([a-z]+)$', beam_id)
    return m.group(1) if m else None


def apply_prefix_group_union(beam_map: dict) -> None:
    from collections import defaultdict
    groups = defaultdict(list)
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
                    seen_r.add(bar); union_r.append(bar)

        seen_d, union_d = set(), []
        for bid in ids:
            for d in beam_map[bid]["stirrups"]["dia"]:
                if d and d not in seen_d:
                    seen_d.add(d); union_d.append(d)

        seen_s, union_s = set(), []
        for bid in ids:
            for s in beam_map[bid]["stirrups"]["spacing"]:
                if s and s not in seen_s:
                    seen_s.add(s); union_s.append(s)

        for bid in ids:
            beam_map[bid]["reinforcement"]       = list(union_r)
            beam_map[bid]["stirrups"]["dia"]     = list(union_d)
            beam_map[bid]["stirrups"]["spacing"] = list(union_s)

        print(f"  [UNION] prefix='{prefix}'  members={sorted(ids)}"
              f"  →  {len(union_r)} bars, dia={union_d}, spacing={union_s}")


# ─────────────────────────────────────────────────────────────────────────────
# PER-PDF PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def process_pdf(pdf_path: Path,
                client: OpenAI,
                n_stripes: int,
                dpi: int,
                pdf_out_dir: Path,
                save_debug: bool) -> list:
    """
    Process one PDF.
    pdf_out_dir = output/<stem>/   — JSON and debug PNG are written here.
    """
    stem = pdf_path.stem
    pdf_out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'─' * 65}")
    print(f"  PDF  : {pdf_path}")
    print(f"  Out  : {pdf_out_dir}/")
    print(f"{'─' * 65}")

    doc   = fitz.open(str(pdf_path))
    n_pgs = len(doc)
    doc.close()

    beam_map: dict = {}

    for pg in range(n_pgs):
        print(f"\n  Page {pg + 1}/{n_pgs} — rendering at {dpi} DPI …")
        png_bytes = render_page(str(pdf_path), pg, dpi)

        # ── Save debug image for page 1 (multi-page: append page number) ─
        if save_debug:
            if n_pgs == 1:
                debug_name = f"{stem}_debug.png"
            else:
                debug_name = f"{stem}_page{pg + 1}_debug.png"
            save_debug_image(
                png_bytes, n_stripes, STRIPE_OVERLAP,
                pdf_out_dir / debug_name,
            )

        # ── Create stripes and call GPT-4o ────────────────────────────────
        stripes = make_stripes(png_bytes, n_stripes=n_stripes,
                               overlap=STRIPE_OVERLAP)
        print(f"  {n_stripes} stripes  "
              f"(all except last: {STRIPE_OVERLAP}px bottom overlap | last: no overlap)")

        for st in stripes:
            sid     = st["stripe"]
            tag     = f"stripe_{sid}"
            is_last = (sid == n_stripes - 1)

            marker = f"[{tag}{'·last' if is_last else ''}]"
            print(f"    {marker} y={st['y0']}–{st['y1']}px → GPT-4o … ",
                  end="", flush=True)

            result    = call_gpt_vision(client, st["b64"])
            raw_beams = result.get("beams", [])

            n_new, n_merged = 0, 0
            for raw in raw_beams:
                beam = normalise_beam(raw)
                bid  = beam["beam_id"]
                if not bid: continue
                if bid not in beam_map:
                    beam_map[bid] = beam
                    n_new += 1
                else:
                    merge_beam_data(beam_map[bid], beam)
                    n_merged += 1

            ids = [normalise_beam(r)["beam_id"] for r in raw_beams
                   if normalise_beam(r)["beam_id"]]
            print(f"found {len(raw_beams)}  "
                  f"(+{n_new} new, {n_merged} merged)  {ids}")

    return list(beam_map.values())


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Extract beam details from all PDFs in ./input/ "
                    "and write results to ./output/<pdf-name>/."
    )
    parser.add_argument("--dpi",      type=int, default=PDF_DPI,
                        help=f"Render DPI (default: {PDF_DPI}).")
    parser.add_argument("--stripes",  type=int, default=STRIPE_COUNT,
                        help=f"Stripes per page (default: {STRIPE_COUNT}).")
    parser.add_argument("--overlap",  type=int, default=STRIPE_OVERLAP,
                        help=f"Bottom overlap px, except last stripe "
                             f"(default: {STRIPE_OVERLAP}).")
    parser.add_argument("--no-debug", action="store_true",
                        help="Skip saving debug PNG images.")
    args = parser.parse_args()

    save_debug = not args.no_debug

    # ── Validate input folder ─────────────────────────────────────────────
    if not INPUT_DIR.exists():
        sys.exit(f"[ERROR] Input folder not found: {INPUT_DIR.resolve()}\n"
                 f"        Create it and place your PDF files inside.")

    pdf_files = sorted(INPUT_DIR.glob("*.pdf"))
    if not pdf_files:
        sys.exit(f"[ERROR] No PDF files found in {INPUT_DIR.resolve()}")

    print(f"\n[INFO] Found {len(pdf_files)} PDF(s) in {INPUT_DIR.resolve()}/")
    for p in pdf_files:
        print(f"         • {p.name}")

    # ── API key ───────────────────────────────────────────────────────────
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        sys.exit(
            "\n[ERROR] OPENAI_API_KEY not set.\n"
            "        Linux/Mac : export OPENAI_API_KEY='sk-...'\n"
            "        Windows   : set OPENAI_API_KEY=sk-...\n"
        )
    client = OpenAI(api_key=api_key)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Process each PDF independently ────────────────────────────────────
    for pdf_path in pdf_files:
        stem        = pdf_path.stem
        pdf_out_dir = OUTPUT_DIR / stem          # e.g. output/layout1/

        beams = process_pdf(
            pdf_path    = pdf_path,
            client      = client,
            n_stripes   = args.stripes,
            dpi         = args.dpi,
            pdf_out_dir = pdf_out_dir,
            save_debug  = save_debug,
        )

        # Dedup and prefix-group union
        beam_map = {b["beam_id"]: b for b in beams}

        for beam in beam_map.values():
            beam["reinforcement"]       = _dedup_ordered(beam["reinforcement"])
            beam["stirrups"]["dia"]     = _dedup_ordered(beam["stirrups"]["dia"])
            beam["stirrups"]["spacing"] = _dedup_ordered(beam["stirrups"]["spacing"])

        print(f"\n{'─' * 65}")
        print(f"  Applying prefix-group union for {stem} …")
        apply_prefix_group_union(beam_map)

        all_beams = list(beam_map.values())

        # Write JSON:  output/<stem>/<stem>.json
        json_path = pdf_out_dir / f"{stem}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"beams": all_beams}, f, indent=2, ensure_ascii=False)

        print(f"\n{'═' * 65}")
        print(f"  ✅  {stem}  done!")
        print(f"      Beams extracted : {len(all_beams)}")
        print(f"      JSON            : {json_path.resolve()}")
        if save_debug:
            print(f"      Debug image(s)  : {pdf_out_dir.resolve()}/")
        print(f"{'═' * 65}\n")

    print("\n[ALL DONE]\n")


if __name__ == "__main__":
    main()