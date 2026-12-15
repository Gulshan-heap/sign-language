"""Estimate the page on which every heading of the report starts, for the static Table of Contents.

Neither Word nor LibreOffice is available to render the .docx, and Google Docs cannot fill Word's contents fields,
so build_report.js writes layout.json (every paragraph, image and table row with its font size, spacing and width)
and this script lays it out on A4 pages with Times New Roman metrics, the way a word processor does:
greedy line breaking, "keep with next" for headings and figures, widow/orphan control, rows that cannot split,
repeated table header rows, and explicit page breaks before chapters and sections.

Writes pages.json ({heading text: page label}); build_report.js reads it on the next run.
Usage:  python report/paginate.py   (then run build_report.js again)
"""
import json
import sys
from pathlib import Path

from PIL import ImageFont

HERE = Path(__file__).resolve().parent
FONTS = {False: "C:/Windows/Fonts/times.ttf", True: "C:/Windows/Fonts/timesbd.ttf"}
EM = 200                      # measure at 200 px per em, then scale
LINE = 1.15                   # Times New Roman single line height, in em
_font = {b: ImageFont.truetype(f, EM) for b, f in FONTS.items()}
_cache = {}


def width_tw(word, size, bold):
    """Width of a string in twips; size in half-points."""
    key = (word, bold)
    if key not in _cache:
        _cache[key] = _font[bold].getlength(word) / EM
    return _cache[key] * size / 2 * 20


def n_lines(text, size, bold, avail):
    if not text.strip():
        return 1
    space = width_tw(" ", size, bold)
    lines, cur = 1, 0.0
    for word in text.split():
        w = width_tw(word, size, bold)
        if cur and cur + space + w > avail:
            lines += 1
            cur = w
        else:
            cur = cur + space + w if cur else w
    return lines


def line_h(p):
    return p["size"] / 2 * 20 * LINE * p["line"] / 240


def para_parts(p):
    """(space before, list of line heights, space after) for one paragraph."""
    if p.get("img"):
        return p["before"], [p["img"] + 0.25 * line_h(p)], p["after"] + p.get("extra", 0)
    n = n_lines(p["text"], p["size"], p.get("bold", False), p["w"])
    return p["before"], [line_h(p)] * n, p["after"] + p.get("extra", 0)


def para_h(p):
    b, ls, a = para_parts(p)
    return b + sum(ls) + a


def row_h(row):
    return max(c["pad"][0] + c["pad"][1] + sum(para_h(q) for q in c["paras"]) for c in row) + 15   # + borders


class Pager:
    def __init__(self, page_h):
        self.H = page_h
        self.section = 0
        self.page = 0           # page number within the current section
        self.y = 0.0
        self.total = 0
        self.marks = {}

    def new_page(self):
        self.page += 1
        self.total += 1
        self.y = 0.0

    def new_section(self):
        self.section += 1
        self.page = 0
        self.new_page()

    def free(self):
        return self.H - self.y


def min_start(item):
    """Height that must fit at the bottom of a page for an item to start there (its first 2 lines, a row, an image)."""
    if item["k"] == "p":
        b, ls, a = para_parts(item)
        return b + sum(ls[:2]) + (a if len(ls) <= 2 else 0)
    rows = item["rows"]
    return row_h(rows[0]) + (row_h(rows[1]) if item["repeatHeader"] and len(rows) > 1 else 0)


def keep_group(items, i):
    """Height of a keep-with-next chain starting at items[i]: whole keepNext paragraphs + the start of the next item."""
    h, j = 0.0, i
    while j < len(items) and items[j]["k"] == "p" and items[j].get("keepNext"):
        h += para_h(items[j])
        j += 1
    if j < len(items) and items[j]["k"] != "section":
        h += min_start(items[j])
    return h


def paginate(items, page_h):
    pg = Pager(page_h)
    for i, it in enumerate(items):
        if it["k"] == "section":
            pg.new_section()
            continue
        if it["k"] == "p":
            if it.get("pb") and pg.y > 0:
                pg.new_page()
            if it.get("keepNext") and pg.y > 0 and keep_group(items, i) > pg.free() and keep_group(items, i) <= pg.H:
                pg.new_page()
            if it.get("mark"):
                pg.marks[it["mark"]] = (pg.section, pg.page)
            b, ls, a = para_parts(it)
            if pg.y > 0:
                pg.y += b
            # widow / orphan control: at least 2 lines on each side of a break
            k = 0
            while k < len(ls):
                fit = 0
                room = pg.free()
                while k + fit < len(ls) and sum(ls[k:k + fit + 1]) <= room:
                    fit += 1
                left = len(ls) - k - fit
                if left == 0:
                    pg.y += sum(ls[k:])
                    k = len(ls)
                    break
                if left == 1:              # never leave a single line for the next page
                    fit -= 1
                if fit < 2 and pg.y > 0:   # nor a single line at the bottom of this one
                    pg.new_page()
                    continue
                fit = max(fit, 1)          # top of a page: place at least one line (or a large image)
                pg.y += sum(ls[k:k + fit])
                k += fit
                pg.new_page()
            pg.y += a
        elif it["k"] == "table":
            rows = it["rows"]
            head = row_h(rows[0]) if it["repeatHeader"] else 0
            for r_i, row in enumerate(rows):
                h = row_h(row)
                if h > pg.free() and pg.y > 0:
                    pg.new_page()
                    if it["repeatHeader"] and r_i > 0:
                        pg.y += head
                pg.y += h
    return pg


ROMAN = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]


def roman(n):
    out = ""
    for v, s in ROMAN:
        while n >= v:
            out += s
            n -= v
    return out


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "layout.json"
    d = json.loads(src.read_text(encoding="utf-8"))
    pg = paginate(d["items"], d["pageH"])
    pages = {m: (roman(p) if s == 2 else p) for m, (s, p) in pg.marks.items()}
    (HERE / "pages.json").write_text(json.dumps(pages, indent=1, ensure_ascii=False), encoding="utf-8")
    front = max((p for s, p in pg.marks.values() if s == 2), default=0)
    print(f"estimated {pg.total} pages in all; main text and back matter: {pg.page} pages; "
          f"front matter starts its last heading on page {roman(front)}")
    for m, p in pages.items():
        if not m[:1].isdigit():
            print(f"  {p:>4}  {m}")


if __name__ == "__main__":
    main()
