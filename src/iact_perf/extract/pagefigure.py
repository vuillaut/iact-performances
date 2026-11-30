"""Read figures that a publisher drew into the page itself.

Some journals re-typeset the figures of a paper: the original plot (often a
ROOT canvas) is redrawn into the content stream of the article page, with the
page's colour space (CMYK), markers as filled paths (circles as Bezier
curves), and tick labels either as text or as filled glyph outlines with no
text at all. This module reads such a page:

1. :func:`page_content` and :func:`page_texts` read one page of a PDF in
   memory (with ``pypdf``); texts come with their page position and size.
2. :func:`read_paths` turns the content stream into painted paths in page
   coordinates (pt): every ``cm`` is applied, colours are kept as written
   (``("cmyk", c, m, y, k)``, ``("rgb", r, g, b)``, ``("gray", g)``), Bezier
   control points are kept as vertices and the path is flagged ``curved``.
3. :func:`glyphs` splits filled outlines into glyphs (an outer contour plus
   the holes inside it) and :func:`words` groups glyphs into words. The
   module does not read outlined text: the extraction script types the
   labels as printed, and :class:`Alphabet` checks that the typing is
   consistent, i.e. that the same drawn glyph is never typed as two different
   characters. A label list shifted by one step changes the number of glyphs
   of some word or breaks that consistency; a list shifted by one decade on a
   log axis (only the exponents change) may not: check the calibration
   against a number of the text.
4. :func:`frame_ticks` finds the tick marks drawn inward from a frame edge,
   :func:`fit_axis` calibrates an axis on labelled ticks; the fit must
   reproduce every labelled tick to :data:`TICK_TOLERANCE`.
5. :func:`markers` returns the small filled paths of one colour (the data
   points), with their centre and a shape signature, and :func:`bars` the
   vertical or horizontal strokes (error bars) through a point.

Anything unexpected raises an error. The calibration still needs an
independent check, see ``AGENTS.md``.
"""

from __future__ import annotations

import contextlib
import io
import logging
import math
import re
from dataclasses import dataclass, field

import numpy as np

Color = tuple
Point = tuple[float, float]

#: Largest distance (pt) between a labelled tick and the axis fit.
TICK_TOLERANCE = 0.05
#: Largest distance (pt) of a tick to the ideal tick grid in :func:`check_ticks`.
#: The redrawn figures keep the jitter of the original plot, drawn on a device
#: grid: up to 0.06 pt in the Science Book figures this was written for.
GRID_TOLERANCE = 0.07
#: Two glyph outlines are the same glyph if no vertex differs by more than this
#: fraction of the glyph height (the redrawing rounds coordinates to 0.01 pt).
GLYPH_TOLERANCE = 0.02

TOKEN = re.compile(
    rb"(?P<str>\((?:\\.|[^\\)])*\))|(?P<hex><[0-9A-Fa-f\s]*>)|(?P<arr>[\[\]])"
    rb"|(?P<dict><<|>>)|(?P<name>/[^\s/\[\]()<>{}%]+)"
    rb"|(?P<num>[-+]?(?:\d+\.?\d*|\.\d+))|(?P<op>[A-Za-z'\"*]+[01]?)"
)

PAINT_OPS = {"S", "s", "f", "F", "f*", "B", "B*", "b", "b*", "n"}
STROKE_OPS = {"S", "s", "B", "B*", "b", "b*"}


# =========================================================================== page


def _reader(pdf: bytes):
    import pypdf

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    return pypdf.PdfReader(io.BytesIO(pdf))


def page_content(pdf: bytes, page: int) -> bytes:
    """Decoded content stream of page ``page`` (1-based) of ``pdf``."""
    return _reader(pdf).pages[page - 1].get_contents().get_data()


@dataclass
class Text:
    x: float  #: page position of the text origin (pt)
    y: float
    text: str
    size: float  #: font size on the page (pt)
    rotated: bool


def page_texts(pdf: bytes, page: int) -> list[Text]:
    """Texts of page ``page`` (1-based), decoded by pypdf, with their page position."""
    out: list[Text] = []

    def visit(text, cm, tm, font, size):
        if not text.strip():
            return
        a, b, c, d, e, f = _mul(tuple(tm), tuple(cm))
        out.append(Text(e, f, text, size * math.hypot(a, b), abs(b) > 1e-6 or a < 0))

    _reader(pdf).pages[page - 1].extract_text(visitor_text=visit)
    return out


# =========================================================================== paths


def _mul(m1, m2):
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + b1 * c2,
        a1 * b2 + b1 * d2,
        c1 * a2 + d1 * c2,
        c1 * b2 + d1 * d2,
        e1 * a2 + f1 * c2 + e2,
        e1 * b2 + f1 * d2 + f2,
    )


def _apply(m, x, y) -> Point:
    a, b, c, d, e, f = m
    return a * x + c * y + e, b * x + d * y + f


@dataclass
class Path:
    """A painted path in page coordinates (pt)."""

    subpaths: list[list[Point]]
    paint: str  #: the painting operator (S, f, f*, ...)
    stroke: Color
    fill: Color
    width: float  #: stroke width on the page (pt)
    dashed: bool
    curved: bool  #: has Bezier segments (their control points are vertices)

    @property
    def stroked(self) -> bool:
        return self.paint in STROKE_OPS

    @property
    def color(self) -> Color:
        """The stroke colour of a stroked path, the fill colour otherwise."""
        return self.stroke if self.stroked else self.fill

    @property
    def points(self) -> list[Point]:
        return [p for s in self.subpaths for p in s]

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return _bbox(self.points)

    @property
    def centre(self) -> Point:
        x0, y0, x1, y1 = self.bbox
        return (x0 + x1) / 2, (y0 + y1) / 2


def _bbox(pts) -> tuple[float, float, float, float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _color(op: str, nums: list[float]) -> Color:
    if op in ("K", "k"):
        return ("cmyk", *(round(v, 4) for v in nums[-4:]))
    if op in ("RG", "rg"):
        return ("rgb", *(round(v, 4) for v in nums[-3:]))
    if op in ("G", "g"):
        return ("gray", round(nums[-1], 4))
    return ("cs", *(round(v, 4) for v in nums))  # SC/sc: in the current colour space


def read_paths(content: bytes, skip_xobjects: bool = False) -> list[Path]:
    """Painted paths of a content stream, in page coordinates.

    Clipping paths are not returned. Raises on inline images, and on XObjects
    (``Do``) unless ``skip_xobjects``: this reader does not follow them, so
    use it only when the XObjects are known to be images outside the figure.
    """
    return read_page(content, skip_xobjects)[0]


@dataclass(frozen=True)
class TextMark:
    """Where a text-showing operator starts drawing, and its fill colour."""

    x: float
    y: float
    fill: Color


def text_color(text: Text, marks: list[TextMark], tol: float = 0.05) -> Color:
    """Fill colour of a text of :func:`page_texts`, from the mark at its origin."""
    near = [m for m in marks if abs(m.x - text.x) < tol and abs(m.y - text.y) < tol]
    colors = {m.fill for m in near}
    if len(colors) != 1:
        raise ValueError(f"text {text.text!r} at ({text.x:.2f}, {text.y:.2f}): colours {colors}")
    return colors.pop()


def read_page(content: bytes, skip_xobjects: bool = False) -> tuple[list[Path], list[TextMark]]:
    """Painted paths and text marks of a content stream, in page coordinates.

    See :func:`read_paths` for ``skip_xobjects``.
    """
    ident = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    black = ("gray", 0.0)
    st = {"ctm": ident, "stroke": black, "fill": black, "width": 1.0, "dashed": False}
    stack: list[dict] = []
    paths: list[Path] = []
    marks: list[TextMark] = []
    tm = lm = ident
    cur: list[Point] = []
    subs: list[list[Point]] = []
    curved = False
    operands: list[tuple[str, bytes]] = []
    for m in TOKEN.finditer(content):
        kind, tok = m.lastgroup, m.group(0)
        if kind != "op":
            operands.append((kind, tok))
            continue
        op = tok.decode("latin1")
        nums = []
        for k, v in operands:
            if k == "num":
                with contextlib.suppress(ValueError):
                    nums.append(float(v))
        operands = []
        if op == "Do" and skip_xobjects:
            continue
        if op in ("BI", "Do"):
            raise ValueError(f"operator {op} in the page: not handled by this reader")
        if op == "q":
            stack.append(dict(st))
        elif op == "Q":
            if not stack:
                raise ValueError("unbalanced Q in the content stream")
            st = stack.pop()
        elif op == "cm":
            st["ctm"] = _mul(tuple(nums[-6:]), st["ctm"])
        elif op == "w":
            st["width"] = nums[-1]  # in user space: scaled by the CTM at painting time
        elif op == "d":
            st["dashed"] = len(nums) > 1  # [a b ...] phase
        elif op in ("K", "RG", "G", "SC", "SCN"):
            st["stroke"] = _color(op, nums)
        elif op in ("k", "rg", "g", "sc", "scn"):
            st["fill"] = _color(op, nums)
        elif op == "m":
            if cur:
                subs.append(cur)
            cur = [_apply(st["ctm"], nums[-2], nums[-1])]
        elif op == "l":
            cur.append(_apply(st["ctm"], nums[-2], nums[-1]))
        elif op in ("c", "v", "y"):
            pts = nums[-6:] if op == "c" else nums[-4:]
            for i in range(0, len(pts), 2):
                cur.append(_apply(st["ctm"], pts[i], pts[i + 1]))
            curved = True
        elif op == "h":
            if cur:
                cur.append(cur[0])
        elif op == "re":
            x, y, w, h = nums[-4:]
            if cur:
                subs.append(cur)
            cur = [
                _apply(st["ctm"], *p)
                for p in ((x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y))
            ]
        elif op in PAINT_OPS:
            if cur:
                subs.append(cur)
            if op != "n" and subs:
                a, b, c, d = st["ctm"][:4]
                width = st["width"] * math.sqrt(abs(a * d - b * c))
                paths.append(Path(subs, op, st["stroke"], st["fill"], width, st["dashed"], curved))
            cur, subs, curved = [], [], False
        elif op == "BT":
            tm = lm = ident
        elif op == "Tm":
            tm = lm = tuple(nums[-6:])
        elif op in ("Td", "TD"):
            tm = lm = _mul((1.0, 0.0, 0.0, 1.0, nums[-2], nums[-1]), lm)
        elif op in ("Tj", "TJ", "'", '"'):
            x, y = _mul(tm, st["ctm"])[4:]
            marks.append(TextMark(x, y, st["fill"]))
    return paths, marks


# =========================================================================== glyphs


@dataclass
class Glyph:
    """One outlined character: an outer contour and the holes inside it."""

    contours: list[list[Point]]
    bbox: tuple[float, float, float, float]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    def same_shape(self, other: Glyph) -> bool:
        """Same outline up to a translation, within :data:`GLYPH_TOLERANCE`."""
        if [len(c) for c in self.contours] != [len(c) for c in other.contours]:
            return False
        tol = GLYPH_TOLERANCE * max(self.height, other.height, 1e-9)
        if abs(self.height - other.height) > tol or abs(self.width - other.width) > tol:
            return False
        ax, ay = self.bbox[:2]
        bx, by = other.bbox[:2]
        for ca, cb in zip(self.contours, other.contours, strict=True):
            for (x1, y1), (x2, y2) in zip(ca, cb, strict=True):
                if abs((x1 - ax) - (x2 - bx)) > tol or abs((y1 - ay) - (y2 - by)) > tol:
                    return False
        return True


def _inside(inner, outer) -> bool:
    return (
        outer[0] <= inner[0]
        and outer[1] <= inner[1]
        and inner[2] <= outer[2]
        and inner[3] <= outer[3]
        and (inner[2] - inner[0]) * (inner[3] - inner[1])
        < (outer[2] - outer[0]) * (outer[3] - outer[1])
    )


def glyphs(paths: list[Path], region, color: Color) -> list[Glyph]:
    """Glyphs of the filled paths of ``color`` that lie in ``region`` (x0, y0, x1, y1).

    A contour whose box lies inside the box of another contour of the same
    path is a hole of it (the counter of an ``o`` or a ``4``). Outer contours
    of the same path stacked on each other (x ranges overlapping by more than
    half the narrower one) are one glyph: the two strokes of a ``≤`` or ``=``.
    """
    out: list[Glyph] = []
    for p in paths:
        if p.stroked or p.fill != color:
            continue
        boxes = [_bbox(s) for s in p.subpaths]
        holes = {
            i
            for i, b in enumerate(boxes)
            if any(j != i and _inside(b, boxes[j]) for j in range(len(boxes)))
        }
        groups: list[list[int]] = []
        for i in sorted(
            (i for i in range(len(boxes)) if i not in holes), key=lambda i: boxes[i][0]
        ):
            for grp in groups:
                if any(_stacked(boxes[i], boxes[j]) for j in grp):
                    grp.append(i)
                    break
            else:
                groups.append([i])
        for grp in groups:
            b = _bbox([q for i in grp for q in (boxes[i][:2], boxes[i][2:])])
            if not _within(b, region):
                continue
            contours = [p.subpaths[i] for i in grp] + [
                p.subpaths[j]
                for j in sorted(holes)
                if any(_inside(boxes[j], boxes[i]) for i in grp)
            ]
            out.append(Glyph(contours, b))
    return out


def _stacked(a, b) -> bool:
    overlap = min(a[2], b[2]) - max(a[0], b[0])
    return overlap > 0.5 * min(a[2] - a[0], b[2] - b[0])


def _within(b, region) -> bool:
    return region[0] <= b[0] and region[1] <= b[1] and b[2] <= region[2] and b[3] <= region[3]


@dataclass
class Word:
    glyphs: list[Glyph]

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return _bbox([(g.bbox[0], g.bbox[1]) for g in self.glyphs] +
                     [(g.bbox[2], g.bbox[3]) for g in self.glyphs])  # fmt: skip

    @property
    def centre(self) -> Point:
        x0, y0, x1, y1 = self.bbox
        return (x0 + x1) / 2, (y0 + y1) / 2


def _rows(gl: list[Glyph]) -> list[list[Glyph]]:
    """Glyphs grouped into rows of overlapping y ranges (a superscript overlaps
    its base), bottom to top, each row left to right."""
    rows: list[list[Glyph]] = []
    for g in sorted(gl, key=lambda g: g.bbox[1]):
        for row in rows:
            if g.bbox[1] < max(h.bbox[3] for h in row) and g.bbox[3] > min(h.bbox[1] for h in row):
                row.append(g)
                break
        else:
            rows.append([g])
    rows.sort(key=lambda r: min(h.bbox[1] for h in r))
    return [sorted(r, key=lambda g: g.bbox[0]) for r in rows]


def label_words(gl: list[Glyph], labels: list[str], along: str) -> list[Word]:
    """Split the tick-label glyphs of one axis into one word per typed label.

    ``labels`` are the labels as printed, in increasing position (left to
    right for ``along="x"``, bottom to top for ``along="y"``). On an x axis the
    glyphs form one row, cut into words by the number of characters of each
    label; on a y axis each label is a row. Raises if the counts differ.
    """
    if along == "x":
        rows = _rows(gl)
        if len(rows) != 1:
            raise ValueError(f"x tick labels on {len(rows)} rows, expected one")
        row = rows[0]
        counts = [len(symbols(s)) for s in labels]
        if sum(counts) != len(row):
            raise ValueError(f"{len(row)} glyphs under the axis, the labels have {sum(counts)}")
        out, i = [], 0
        for n in counts:
            out.append(Word(row[i : i + n]))
            i += n
        return out
    if along == "y":
        rows = _rows(gl)
        if len(rows) != len(labels):
            raise ValueError(f"{len(rows)} rows of glyphs beside the axis, {len(labels)} labels")
        return [Word(r) for r in rows]
    raise ValueError(f"along must be 'x' or 'y', not {along!r}")


def read_labels(
    gl: list[Glyph], labels: list[str], along: str, alphabet: Alphabet
) -> list[tuple[float, str]]:
    """Typed labels with the position of their centre along the axis.

    The glyphs are split with :func:`label_words` and checked with
    ``alphabet``. The centre is that of the whole word, superscripts included
    (ROOT centres ``10^{n}`` labels that way).
    """
    out = []
    for word, label in zip(label_words(gl, labels, along), labels, strict=True):
        alphabet.assign(word, label)
        out.append((word.centre[0] if along == "x" else word.centre[1], label))
    return out


def symbols(label: str) -> list[str]:
    """The characters of a typed label; ``^x`` is a superscript ``x`` (one symbol)."""
    out, i = [], 0
    while i < len(label):
        if label[i] == "^" and i + 1 < len(label):
            out.append(label[i : i + 2])
            i += 2
        else:
            if not label[i].isspace():
                out.append(label[i])
            i += 1
    return out


def label_value(label: str) -> float:
    """Number of a typed tick label: ``"1.5"``, ``"10^6"`` (10 to the 6), ``"10^-2"``
    (superscripts typed one ``^`` per character: ``"10^-^2"`` is also accepted)."""
    s = label.replace(" ", "")
    if "^" in s:
        base, exp = s.split("^", 1)
        return float(base) ** int(exp.replace("^", ""))
    return float(s)


@dataclass
class Alphabet:
    """Typed characters and the glyphs they were typed for.

    Each call to :meth:`assign` pairs the glyphs of a word (left to right,
    superscripts in their place) with the symbols of a typed label. A glyph
    shape typed as two different symbols raises: the typing is inconsistent.
    One symbol may have several shapes (several fonts or sizes).
    """

    shapes: list[tuple[Glyph, str]] = field(default_factory=list)

    def assign(self, word: Word, label: str) -> None:
        syms = symbols(label)
        if len(syms) != len(word.glyphs):
            raise ValueError(
                f"label {label!r} has {len(syms)} characters, the drawn word at "
                f"{_fmt(word.centre)} has {len(word.glyphs)} glyphs"
            )
        for g, s in zip(word.glyphs, syms, strict=True):
            for known, ks in self.shapes:
                if known.same_shape(g):
                    if ks != s:
                        raise ValueError(
                            f"glyph at {_fmt(g.bbox[:2])} typed {s!r}, the same glyph "
                            f"at {_fmt(known.bbox[:2])} was typed {ks!r}"
                        )
                    break
            else:
                self.shapes.append((g, s))

    def symbols_with_shapes(self) -> dict[str, int]:
        """Number of distinct shapes per symbol."""
        out: dict[str, int] = {}
        for _, s in self.shapes:
            out[s] = out.get(s, 0) + 1
        return out


def _fmt(p) -> str:
    return "(" + ", ".join(f"{v:.2f}" for v in p) + ")"


# =========================================================================== axes


@dataclass(frozen=True)
class Tick:
    position: float  #: x (on a horizontal edge) or y (on a vertical edge), pt
    length: float


def frame_ticks(
    paths: list[Path], frame, edge: str, color: Color, max_length: float = 10.0
) -> list[Tick]:
    """Tick marks drawn from a frame edge into the frame.

    ``frame`` is (x0, y0, x1, y1); ``edge`` is ``bottom``, ``top``, ``left``
    or ``right``. A tick is a straight stroked segment of ``color``,
    perpendicular to the edge, with one end on it (to 0.05 pt) and the other
    inside the frame, shorter than ``max_length``.
    """
    x0, y0, x1, y1 = frame
    out = []
    for p in paths:
        if not p.stroked or p.color != color:
            continue
        for s in p.subpaths:
            if len(s) != 2:
                continue
            (ax, ay), (bx, by) = s
            if edge in ("bottom", "top"):
                base = y0 if edge == "bottom" else y1
                if abs(ax - bx) > 0.01:
                    continue
                ends = sorted((ay, by), key=lambda v: abs(v - base))
                inward = (ends[1] - base) * (1 if edge == "bottom" else -1)
                if (
                    abs(ends[0] - base) < 0.05
                    and 0 < inward < max_length
                    and x0 - 0.05 <= ax <= x1 + 0.05
                ):
                    out.append(Tick(ax, inward))
            else:
                base = x0 if edge == "left" else x1
                if abs(ay - by) > 0.01:
                    continue
                ends = sorted((ax, bx), key=lambda v: abs(v - base))
                inward = (ends[1] - base) * (1 if edge == "left" else -1)
                if (
                    abs(ends[0] - base) < 0.05
                    and 0 < inward < max_length
                    and y0 - 0.05 <= ay <= y1 + 0.05
                ):
                    out.append(Tick(ay, inward))
    return sorted(set(out), key=lambda t: t.position)


@dataclass(frozen=True)
class Axis:
    """``f(value) = a + b * position``, ``f`` = log10 or identity."""

    log: bool
    a: float
    b: float
    n_ticks: int
    max_residual: float  #: pt

    def __call__(self, position) -> np.ndarray:
        f = self.a + self.b * np.asarray(position, dtype=float)
        return 10**f if self.log else f

    def position(self, value) -> np.ndarray:
        v = np.asarray(value, dtype=float)
        return ((np.log10(v) if self.log else v) - self.a) / self.b


def power_labels(texts: list[Text], region) -> list[tuple[float, float, float]]:
    """Tick labels ``10``, ``10^n`` written as text, in ``region`` (x0, y0, x1, y1).

    A label is a text ``10`` followed by an exponent written in smaller
    characters, to its right and above its baseline, possibly in several
    pieces (``-``, ``1``, ``1``); a ``10`` without exponent is 10. Returns
    (x, y, value) with x, y the approximate centre of the ``10`` (from its
    origin and size: Helvetica digits are 0.556 em wide, about 0.7 em high),
    good enough to pair a label with its tick, not to calibrate.
    """
    inside = [t for t in texts if region[0] <= t.x <= region[2] and region[1] <= t.y <= region[3]]
    bases = [t for t in inside if t.text.strip() == "10"]
    out = []
    for b in bases:
        pieces = [
            t
            for t in inside
            if t is not b
            and t.size < 0.85 * b.size
            and b.x < t.x < b.x + 2.5 * b.size
            and b.y < t.y < b.y + 0.8 * b.size
        ]
        exponent = "".join(t.text for t in sorted(pieces, key=lambda t: t.x)).replace(" ", "")
        exponent = exponent.replace("−", "-") or "1"
        if not re.fullmatch(r"-?\d+", exponent):
            raise ValueError(f"exponent {exponent!r} of the label at ({b.x:.2f}, {b.y:.2f})")
        out.append((b.x + 0.556 * b.size, b.y + 0.35 * b.size, 10.0 ** int(exponent)))
    if not out:
        raise ValueError(f"no '10' labels in {region}")
    return out


def fit_axis(pairs: list[tuple[float, float]], log: bool, tol: float = TICK_TOLERANCE) -> Axis:
    """Fit an axis on (tick position, label value) pairs; every tick must fit
    to ``tol`` pt."""
    if len(pairs) < 2:
        raise ValueError("an axis needs at least two labelled ticks")
    pos = np.array([p for p, _ in pairs], dtype=float)
    val = np.array([v for _, v in pairs], dtype=float)
    f = np.log10(val) if log else val
    b, a = np.polyfit(pos, f, 1)
    resid = np.abs((f - a) / b - pos)
    if resid.max() > tol:
        raise ValueError(
            f"labelled ticks not on one {'log' if log else 'linear'} axis: "
            f"residuals {np.round(resid, 3).tolist()} pt"
        )
    return Axis(log, float(a), float(b), len(pairs), float(resid.max()))


def label_ticks(
    labels: list[tuple[float, float]],
    ticks: list[Tick],
    tolerance: float = 0.5,
    major_only: bool = False,
) -> list[tuple[float, float]]:
    """Pair label positions (centre along the axis, value) with the nearest tick.

    Each label must have a tick within ``tolerance`` pt, and two labels may not
    share a tick. With ``major_only``, only the longest ticks are candidates,
    and every one of them must get a label (for log axes whose minor ticks
    crowd next to the decades). Returns (tick position, value) pairs.
    """
    if not ticks:
        raise ValueError("no tick marks found")
    if major_only:
        longest = max(t.length for t in ticks)
        ticks = [t for t in ticks if t.length > longest - 0.1]
        if len(ticks) != len(labels):
            raise ValueError(f"{len(ticks)} major ticks, {len(labels)} labels")
    used = set()
    out = []
    for centre, value in labels:
        t = min(ticks, key=lambda t: abs(t.position - centre))
        if abs(t.position - centre) > tolerance:
            raise ValueError(f"label {value} at {centre:.2f} has no tick within {tolerance} pt")
        if t.position in used:
            raise ValueError(f"two labels on the tick at {t.position:.2f}")
        used.add(t.position)
        out.append((t.position, value))
    return out


def check_ticks(
    axis: Axis, ticks: list[Tick], step: float | None = None, tol: float = GRID_TOLERANCE
) -> int:
    """Check that every tick lies on the tick grid of ``axis``; return the count.

    On a log axis the grid is ``k * 10^n`` (k = 1..9); on a linear axis it is
    the multiples of ``step``. A tick off the grid by more than ``tol`` pt
    raises. With only two labelled ticks, the fit itself checks nothing: this
    is the check of the calibration on the unlabelled ticks.
    """
    if len(ticks) < 3:
        raise ValueError(f"only {len(ticks)} ticks to check")
    for t in ticks:
        v = float(axis(t.position))
        if axis.log:
            decade = 10 ** math.floor(math.log10(v) + 1e-9)
            grid = [k * decade for k in range(1, 11)]
        else:
            if step is None:
                raise ValueError("a linear axis needs the tick step")
            grid = [round(v / step) * step]
        nearest = min(grid, key=lambda g: abs(axis.position(g) - t.position))
        if abs(axis.position(nearest) - t.position) > tol:
            raise ValueError(f"tick at {t.position:.3f} (value {v:.5g}) is off the tick grid")
    return len(ticks)


# =========================================================================== data


@dataclass(frozen=True)
class Marker:
    x: float
    y: float
    signature: tuple  #: (number of vertices, curved, orientation) of the outline
    path_index: int


def _orientation(p: Path) -> str:
    """``up``/``down`` for a triangle (where its apex is), ``-`` otherwise."""
    pts = p.subpaths[0]
    if pts[0] == pts[-1]:
        pts = pts[:-1]
    if len(pts) != 3 or p.curved:
        return "-"
    cy = (p.bbox[1] + p.bbox[3]) / 2
    mean = sum(q[1] for q in pts) / 3
    return "up" if mean < cy else "down"


def signature(p: Path) -> tuple:
    pts = p.subpaths[0]
    n = len(pts) - (1 if pts[0] == pts[-1] else 0)
    return (n, p.curved, _orientation(p))


def markers(
    paths: list[Path], color: Color, size: tuple[float, float], region=None, tol: float = 0.02
) -> list[Marker]:
    """Filled paths of ``color`` whose box is ``size`` (w, h) to ``tol`` pt:
    the markers of one series. ``region`` (x0, y0, x1, y1) keeps those whose
    centre lies in it (edges included)."""
    out = []
    for i, p in enumerate(paths):
        if p.stroked or p.fill != color or len(p.subpaths) != 1:
            continue
        x0, y0, x1, y1 = p.bbox
        if abs(x1 - x0 - size[0]) > tol or abs(y1 - y0 - size[1]) > tol:
            continue
        cx, cy = p.centre
        if region is not None and not (
            region[0] <= cx <= region[2] and region[1] <= cy <= region[3]
        ):
            continue
        out.append(Marker(cx, cy, signature(p), i))
    return out


def bars(
    paths: list[Path], color: Color, x: float, vertical: bool = True, tol: float = 0.02
) -> list[tuple[float, float]]:
    """Straight stroked segments of ``color`` along the line ``x = x`` (vertical)
    or ``y = x`` (horizontal), as (low, high) ends: the error bars through a point."""
    out = []
    for p in paths:
        if not p.stroked or p.color != color:
            continue
        for s in p.subpaths:
            if len(s) != 2:
                continue
            (ax, ay), (bx, by) = s
            if vertical and abs(ax - x) < tol and abs(bx - x) < tol and abs(ay - by) > 1e-6:
                out.append((min(ay, by), max(ay, by)))
            if not vertical and abs(ay - x) < tol and abs(by - x) < tol and abs(ax - bx) > 1e-6:
                out.append((min(ax, bx), max(ax, bx)))
    return sorted(out)


def round_sig(values, digits: int = 4) -> np.ndarray:
    """Round to ``digits`` significant digits."""
    return np.array([float(f"{v:.{digits}g}") if np.isfinite(v) else v for v in values])
