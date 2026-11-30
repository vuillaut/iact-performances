"""The page-figure reader, on synthetic content streams written the way a
publisher redraws a figure into a page (cm everywhere, CMYK, Bezier markers,
outlined glyphs). No real figure is committed."""

import gzip

import numpy as np
import pytest

from iact_perf.extract import arxiv
from iact_perf.extract import pagefigure as pf

RED = ("cmyk", 0.0, 0.9, 0.8, 0.0)
BLACK = ("cmyk", 0.0, 0.0, 0.0, 1.0)


def test_read_paths_applies_the_ctm_at_painting_time():
    content = b"""
    q 2 0 0 2 10 20 cm 0.5 w 0 0.9 0.8 0 K
      0 0 m 5 0 l S
    Q
    q 1 0 0 1 100 100 cm 0 0.9 0.8 0 k
      1 0 m 1 0.55 0.55 1 0 1 c -0.55 1 -1 0.55 -1 0 c
      -1 -0.55 -0.55 -1 0 -1 c 0.55 -1 1 -0.55 1 0 c f*
    Q
    """
    line, circle = pf.read_paths(content)
    assert line.stroked and line.color == RED
    assert line.subpaths == [[(10.0, 20.0), (20.0, 20.0)]]
    assert line.width == pytest.approx(1.0)  # 0.5 in user space, scaled by 2
    assert not circle.stroked and circle.fill == RED and circle.curved
    assert circle.bbox == pytest.approx((99.0, 99.0, 101.0, 101.0))
    assert circle.centre == pytest.approx((100.0, 100.0))


def test_xobjects_raise_unless_skipped():
    content = b"q /Im1 Do Q 0 0 m 1 1 l S"
    with pytest.raises(ValueError, match="Do"):
        pf.read_paths(content)
    assert len(pf.read_paths(content, skip_xobjects=True)) == 1


def test_text_marks_carry_the_fill_colour():
    content = b"0 0.9 0.8 0 k BT 1 0 0 1 50 60 Tm /F1 4 Tf (LHAASO) Tj ET"
    _, marks = pf.read_page(content)
    text = pf.Text(50.0, 60.0, "LHAASO", 4.0, False)
    assert pf.text_color(text, marks) == RED
    with pytest.raises(ValueError, match="colours"):
        pf.text_color(pf.Text(0.0, 0.0, "x", 4.0, False), marks)


# --------------------------------------------------------------------------- glyphs


def box(x, y, w, h):
    return f"{x} {y} m {x + w} {y} l {x + w} {y + h} l {x} {y + h} l h "


def glyph_path(*contours: str) -> bytes:
    return ("0 0 0 1 k " + "".join(contours) + "f\n").encode()


# A tiny "font": each character is a set of boxes relative to its origin.
FONT = {
    "1": [(0.6, 0, 0.4, 4)],
    "0": [(0, 0, 2, 4), (0.5, 0.5, 1, 3)],  # outer contour and a hole
    ".": [(0, 0, 0.4, 0.4)],
    "5": [(0, 0, 2, 2), (0, 2, 0.4, 2), (0, 3.6, 2, 0.4)],
    "=": [(0, 1, 2, 0.4), (0, 2.2, 2, 0.4)],  # two stacked strokes
}


def write(text: str, x: float, y: float, advance: float = 2.5) -> str:
    out = ""
    for ch in text:
        for bx, by, w, h in FONT[ch]:
            out += box(x + bx, y + by, w, h)
        x += advance
    return out


def test_glyphs_holes_and_stacked_strokes():
    paths = pf.read_paths(glyph_path(write("0=1", 0, 0)))
    gl = pf.glyphs(paths, (-1, -1, 20, 20), BLACK)
    assert len(gl) == 3
    zero, eq, one = sorted(gl, key=lambda g: g.bbox[0])
    assert len(zero.contours) == 2 and len(eq.contours) == 2 and len(one.contours) == 1


def test_read_labels_checks_counts_and_consistency():
    # x labels "1", "1.5", "10"
    content = glyph_path(write("1", 9, 0), write("1.5", 27.5, 0), write("10", 48.75, 0))
    gl = pf.glyphs(pf.read_paths(content), (-5, -1, 80, 10), BLACK)
    alphabet = pf.Alphabet()
    read = pf.read_labels(gl, ["1", "1.5", "10"], "x", alphabet)
    assert [s for _, s in read] == ["1", "1.5", "10"]
    assert [c for c, _ in read] == pytest.approx([9.8, 31.3, 51.3])  # word box centres
    # one character too many
    with pytest.raises(ValueError, match="glyphs under the axis"):
        pf.read_labels(gl, ["1", "1.5", "100"], "x", pf.Alphabet())
    # same count, but the glyph typed "1" first is typed "5" later
    with pytest.raises(ValueError, match="typed"):
        pf.read_labels(gl, ["1", "1.1", "50"], "x", pf.Alphabet())


def test_label_value_and_symbols():
    assert pf.label_value("10^6") == 1e6
    assert pf.label_value("10^-^2") == pytest.approx(0.01)
    assert pf.label_value("1.5") == 1.5
    assert pf.symbols("10^6") == ["1", "0", "^6"]


# --------------------------------------------------------------------------- axes


def frame_and_ticks() -> bytes:
    """Frame (0, 0)-(100, 50); x ticks every 10 (long every 20), y log ticks
    for 1..100 over 0..50 (25 pt per decade)."""
    s = "0 0 0 1 K " + box(0, 0, 100, 50) + "S\n"
    for x in range(0, 101, 10):
        s += f"{x} 0 m {x} {4 if x % 20 == 0 else 2} l S\n"
    for d in (0, 1):
        for k in range(1, 10):
            y = 25 * (d + np.log10(k))
            s += f"0 {y:.4f} m {5 if k == 1 else 2.5} {y:.4f} l S\n"
    s += "0 50 m 5 50 l S\n"
    return s.encode()


def test_ticks_fit_and_grid_check():
    paths = pf.read_paths(frame_and_ticks())
    frame = (0.0, 0.0, 100.0, 50.0)
    tx = pf.frame_ticks(paths, frame, "bottom", BLACK)
    ty = pf.frame_ticks(paths, frame, "left", BLACK)
    assert len(tx) == 11 and len(ty) == 19
    ax = pf.fit_axis(pf.label_ticks([(0.2, 0.0), (40.1, 2.0), (79.9, 4.0)], tx), False)
    assert ax(np.array([50.0])) == pytest.approx([2.5])
    assert pf.check_ticks(ax, tx, step=0.5) == 11
    # labels at the decades; minor ticks are closer to a label than its major tick
    ay = pf.fit_axis(
        pf.label_ticks([(0.3, 1.0), (24.0, 10.0), (49.5, 100.0)], ty, 1.5, major_only=True), True
    )
    assert ay(25.0) == pytest.approx(10.0)
    assert pf.check_ticks(ay, ty) == 19
    with pytest.raises(ValueError, match="not on one"):
        pf.fit_axis([(0.0, 0.0), (10.0, 1.0), (21.0, 2.0)], False)
    with pytest.raises(ValueError, match="off the tick grid"):
        pf.check_ticks(ax, [*tx, pf.Tick(55.0, 2.0)], step=0.5)
    with pytest.raises(ValueError, match="only"):
        pf.check_ticks(ax, tx[:2], step=0.5)
    with pytest.raises(ValueError, match="no tick"):
        pf.label_ticks([(5.0, 1.0)], tx)
    with pytest.raises(ValueError, match="no tick marks"):
        pf.label_ticks([(5.0, 1.0)], [])


def test_power_labels():
    texts = [
        pf.Text(10.0, 0.0, "10", 4.0, False),
        pf.Text(40.0, 0.0, "10", 4.0, False),
        pf.Text(44.5, 2.0, "-", 2.8, False),
        pf.Text(45.6, 2.0, "1", 2.8, False),
        pf.Text(46.7, 2.0, "2", 2.8, False),
    ]
    labels = sorted(pf.power_labels(texts, (0, -5, 60, 10)))
    assert [v for *_, v in labels] == [10.0, 1e-12]
    with pytest.raises(ValueError, match="no '10'"):
        pf.power_labels(texts, (100, 100, 200, 200))


# --------------------------------------------------------------------------- data


def test_markers_signatures_and_bars():
    content = (
        b"0 0.9 0.8 0 k 10 10 m 11 10 l 10.5 11 l h f*\n"  # triangle up, centre (10.5, 10.5)
        b"20 11 m 21 11 l 20.5 10 l h f*\n"  # triangle down
        b"0.2 w 0 0.9 0.8 0 K 10.5 11.2 m 10.5 14 l S 10.5 9.8 m 10.5 8 l S\n"
    )
    paths = pf.read_paths(content)
    ms = pf.markers(paths, RED, (1.0, 1.0))
    assert [m.signature for m in ms] == [(3, False, "up"), (3, False, "down")]
    assert (ms[0].x, ms[0].y) == pytest.approx((10.5, 10.5))
    assert pf.markers(paths, RED, (1.0, 1.0), region=(15, 0, 30, 30))[0].x == pytest.approx(20.5)
    assert pf.bars(paths, RED, 10.5) == [(8.0, 9.8), (11.2, 14.0)]
    assert pf.bars(paths, RED, 20.5) == []


def test_round_sig():
    assert pf.round_sig([123456.0, 0.0012345, np.nan], 3)[:2].tolist() == [123000.0, 0.00123]


# --------------------------------------------------------------------------- arxiv


def test_single_file_pdf_eprint(tmp_path):
    """A PDF-only arXiv submission: listed as main.pdf, readable, no LaTeX."""
    path = tmp_path / "arxiv" / "0000.00000v1.eprint"
    path.parent.mkdir()
    pdf = b"%PDF-1.3\n%fake\n"
    path.write_bytes(gzip.compress(pdf))
    assert arxiv.list_files("0000.00000v1", tmp_path) == ["main.pdf"]
    assert arxiv.read_file("0000.00000v1", "main.pdf", tmp_path) == pdf
    with pytest.raises(KeyError):
        arxiv.read_file("0000.00000v1", "main.tex", tmp_path)
    assert arxiv.read_tex_files(path) == {}


def test_single_file_tex_eprint(tmp_path):
    path = tmp_path / "arxiv" / "0000.00001v1.eprint"
    path.parent.mkdir()
    path.write_bytes(gzip.compress(b"\\documentclass{article}"))
    assert arxiv.list_files("0000.00001v1", tmp_path) == ["main.tex"]
    assert arxiv.get_tex("0000.00001v1", cache_dir=tmp_path).startswith("\\documentclass")
