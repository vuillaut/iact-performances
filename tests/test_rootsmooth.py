"""The reader of ROOT smooth curves (option "C"), on a synthetic figure.

No real figure is committed. The figure is drawn here as ROOT would: the graph
is cut at points outside the y range (TGraphPainter::PaintGraph), each segment
is smoothed with the ported TGraphPainter::Smooth and clipped with the ported
TPad::PaintPolyLine, and the runs are written in a page the way TPDF does.
The real figures are checked by the reproduction of their source
(``pytest -m network``), where the port redraws ROOT's own output.
"""

import numpy as np
import pytest

from iact_perf.extract.rootsmooth import (
    Certificate,
    SmoothFigure,
    check_knots,
    checkable_vertices,
    clip_polyline,
    shared_knots,
    smooth,
    verify,
)

# frame in pt and in pad coordinates (log10 E/TeV from 0.05 to 3 TeV, log10 A from 3 to 5.7)
X0, Y0, X1, Y1 = 68.0, 32.0, 510.0, 293.0
XL, XR = np.log10(0.05), np.log10(3.0)
YB, YT = 3.0, 5.7
PAD_FRAME = (XL, YB, XR, YT)
GRID = np.log10([0.03, 0.05, 0.08, 0.125, 0.2, 0.3, 0.5, 0.8, 1.25, 2.0, 3.0, 5.0])
RED, BLUE = (0.86, 0.16, 0.1), (0.14, 0.2, 0.33)


# Smooth trends with an irregular part, as real performance curves have: on a curve
# as smooth as a parabola, a knot added on the curve changes the drawing too little
# for check_knots to reject it (it then raises, which is the right answer).
def curve_a(x):  # enters the frame from below
    return 4.9 - 1.2 * (x - 0.4) ** 2 + 0.1 * np.sin(17 * x)


def curve_b(x):  # starts inside the frame at 125 GeV
    return 4.6 - 0.9 * (x - 0.3) ** 2 + 0.1 * np.cos(14 * x)


def to_dev(p):
    p = np.asarray(p, dtype=float)
    return np.stack([X0 + (p[:, 0] - XL) / (XR - XL) * (X1 - X0),
                     Y0 + (p[:, 1] - YB) / (YT - YB) * (Y1 - Y0)], 1)  # fmt: skip


def paint_graph(xs, ys):
    """Runs drawn by ROOT for a graph with option C: segments cut at points outside y."""
    runs, seg = [], []
    for x, y in zip(xs, ys, strict=True):
        seg.append((x, y))
        if y < YB or y > YT:
            if len(seg) > 2:
                runs += clip_polyline(smooth([p[0] for p in seg], [p[1] for p in seg]), PAD_FRAME)
            seg = [(x, y)]
    if len(seg) > 1:
        runs += clip_polyline(smooth([p[0] for p in seg], [p[1] for p in seg]), PAD_FRAME)
    return runs


def graph(name):
    if name == "a":
        xs = GRID
        return xs, curve_a(xs)
    xs = GRID[np.log10(0.125) - 1e-9 <= GRID]
    return xs, curve_b(xs)


def device_runs(name):
    return [[tuple(np.round(q, 3)) for q in to_dev(r)] for r in paint_graph(*graph(name))]


def stroke(pts, rgb, dashed=False):
    r, g, b = rgb
    d = "[ 3 3] 0 d " if dashed else "[] 0 d "
    path = " ".join(f"{x:.3f} {y:.3f} {'m' if i == 0 else 'l'}" for i, (x, y) in enumerate(pts))
    return f"{r} {g} {b} RG 2.25 w {d}{path} S\n"


def text(x, y, s, size=12, rotated=False):
    m = "0 1 -1 0" if rotated else "1 0 0 1"
    return f"q {m} {x:.3f} {y:.3f} cm BT /F6 {size} Tf ({s}) Tj ET Q\n"


def xd(loge):
    return float(to_dev([[loge, YB]])[0, 0])


def yd(logv):
    return float(to_dev([[XL, logv]])[0, 1])


def page_pdf() -> bytes:
    c = ["1 0 0 1 346 255 cm 0 1 -1 0 0 0 cm 0.75 w 0 0 0 RG\n"]
    c.append(f"{X0} {Y0} {X1 - X0} {Y1 - Y0} re S\n")
    # x ticks: majors at 0.1 and 1 TeV, minors at k x 10^n
    for e in [0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 2, 3]:
        h = 8.0 if e in (0.1, 1) else 4.0
        c.append(stroke([(xd(np.log10(e)), Y0 + h), (xd(np.log10(e)), Y0)], (0, 0, 0)))
    c.append(text(xd(-1) - 10, Y0 - 16, "10") + text(xd(-1) + 2, Y0 - 10, "-", 8))
    c.append(text(xd(-1) + 6, Y0 - 10, "1", 8) + text(xd(0) - 3, Y0 - 16, "1"))
    # y ticks: majors at 1e4 and 1e5
    for v in [k * 10.0**n for n in (3, 4, 5) for k in range(1, 10)]:
        if 1e3 < v < 10**YT:
            h = 14.0 if v in (1e4, 1e5) else 7.0
            c.append(stroke([(X0 + h, yd(np.log10(v))), (X0, yd(np.log10(v)))], (0, 0, 0)))
    for n in (4, 5):
        c.append(text(X0 - 22, yd(n) - 5, "10") + text(X0 - 9, yd(n) + 1, str(n), 8))
    c.append(text(X1 - 100, Y0 - 28, "True Energy [TeV]"))
    c.append(text(X0 - 40, Y1 - 100, "Effective Area [m2]", rotated=True))
    for name, rgb in (("a", RED), ("b", BLUE)):
        for r in device_runs(name):
            c.append(stroke(r, rgb, dashed=name == "b"))
    # legend
    for i, (label, rgb) in enumerate((("Curve A", RED), ("Curve B", BLUE))):
        y = Y0 + 60 - 20 * i
        c.append(stroke([(X0 + 200, y + 5), (X0 + 240, y + 5)], rgb, dashed=label == "Curve B"))
        c.append(text(X0 + 250, y, label))
    content = "".join(c).encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R "
        b"/Resources << /Font << /F6 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Creator (ROOT Version 5.34/26) >>",
    ]
    out = b"%PDF-1.4\n"
    for i, o in enumerate(objs, start=1):
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    return out + b"trailer\n<< /Root 1 0 R /Info 6 0 R >>\n%%EOF\n"


@pytest.fixture(scope="module")
def figure():
    return SmoothFigure(page_pdf())


def certificate(name):
    xs, ys = graph(name)
    if name == "a":  # segment from the last point below the frame to the end
        first = int(np.flatnonzero(ys < YB).max())
        xs, ys = xs[first:], ys[first:]
        before = ((xs[0], ys[0]),)
    else:
        before = ()
    after = ((xs[-1], ys[-1]),)  # 5 TeV, beyond the frame
    return Certificate(before, after, (xs.min(), xs.max(), ys.min(), ys.max()))


def visible_knots(name):
    xs, ys = graph(name)
    keep = (ys >= YB) & (xs <= XR + 1e-9)
    return [(x, y) for x, y in zip(xs[keep], ys[keep], strict=True)]


# --------------------------------------------------------------------------- port


def test_smooth_passes_through_the_knots():
    xs, ys = GRID, curve_a(GRID)
    pts = np.array(smooth(list(xs), list(ys)))
    assert len(pts) > 2 * len(xs)  # sample points between the knots
    assert np.all(np.diff(pts[:, 0]) > 0)
    for x, y in zip(xs, ys, strict=True):
        assert np.min(np.hypot(pts[:, 0] - x, pts[:, 1] - y)) < 1e-12
    assert np.allclose(pts[0], (xs[0], ys[0])) and np.allclose(pts[-1], (xs[-1], ys[-1]))


def test_smooth_two_knots_is_a_line_and_needs_increasing_x():
    assert smooth([0.0, 1.0], [0.0, 2.0]) == [(0.0, 0.0), (1.0, 2.0)]
    with pytest.raises(ValueError, match="increase"):
        smooth([0.0, 0.0, 1.0], [0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="contain"):
        smooth([0.0, 1.0, 2.0], [0.0, 1.0, 0.0], ranges=(0.5, 2.0, 0.0, 1.0))


def test_clip_enters_through_a_short_run_and_repeats_a_vertex_on_the_edge():
    runs = paint_graph(*graph("a"))
    assert len(runs) == 2 and len(runs[0]) == 2  # the piece that enters the frame
    assert abs(runs[0][0][1] - YB) < 1e-12  # starts on the bottom edge
    assert np.allclose(runs[0][1], runs[1][0])
    # the 3 TeV knot is on the right edge: the next segment leaves the frame there
    assert np.allclose(runs[1][-1], runs[1][-2]) and abs(runs[1][-1][0] - XR) < 1e-12


# --------------------------------------------------------------------------- figure


def test_figure_axes_titles_and_legend(figure):
    assert figure.frame == (X0, Y0, X1, Y1)
    assert figure.x_title == "True Energy [TeV]" and figure.y_title == "Effective Area [m2]"
    lo, hi = figure.to_pad([(X0, Y0), (X1, Y1)])
    assert np.allclose([lo[0], hi[0], lo[1], hi[1]], [XL, XR, YB, YT], atol=1e-5)
    legend = dict((text, style) for style, text in figure.legend())
    assert set(legend) == {"Curve A", "Curve B"}
    assert legend["Curve A"] == (RED, 2.25, False) and legend["Curve B"] == (BLUE, 2.25, True)


def test_knots_found_verified_and_unique(figure):
    legend = {text: style for style, text in figure.legend()}
    runs = {"a": figure.curve_runs(legend["Curve A"]), "b": figure.curve_runs(legend["Curve B"])}
    assert [len(r) for r in runs["a"]] == [len(r) for r in device_runs("a")]
    knots = shared_knots(runs)
    for name in ("a", "b"):
        pad = figure.to_pad(np.array(runs[name][-1]))
        got = [tuple(pad[i]) for i in knots[name]]
        assert np.allclose(got, visible_knots(name), atol=1e-4)
        cert = certificate(name)
        v = verify(got, cert, runs[name], figure.pad_frame, figure.to_device)
        # the file rounds to 1e-3 pt; redrawn from rounded knots, samples move a little more
        assert v.max_distance < 0.02 and v.n_vertices == sum(len(r) for r in runs[name])
        kidx = knots[name]
        inner = checkable_vertices(kidx, cert)
        assert inner and min(inner) > kidx[1 if cert.before else 0] and max(inner) < kidx[-2]
        if name == "b":
            # on curve B, sample points 0.02-0.03 decade after a knot can be made knots
            # without changing the drawing: the check cannot decide, and says so
            with pytest.raises(ValueError, match="also reproduce"):
                check_knots(kidx, pad, cert, runs[name], figure.pad_frame, figure.to_device,
                            candidates=inner, reject=0.02, maxiter=200)  # fmt: skip
            continue
        # on curve A every variant misses, by more than ten times the knots' residual
        check = check_knots(kidx, pad, cert, runs[name], figure.pad_frame, figure.to_device,
                            candidates=inner, reject=0.02, maxiter=200)  # fmt: skip
        assert check.n_variants == len(kidx) - 2 + len(inner)
        assert check.closest > 10 * v.max_distance


def test_wrong_certificate_or_knots_fail(figure):
    legend = {text: style for style, text in figure.legend()}
    runs = figure.curve_runs(legend["Curve B"])
    pad = figure.to_pad(np.array(runs[-1]))
    kidx = shared_knots({"b": runs, "a": figure.curve_runs(legend["Curve A"])})["b"]
    knots = [tuple(pad[i]) for i in kidx]
    cert = certificate("b")
    wrong = Certificate(cert.before, ((cert.after[0][0], cert.after[0][1] - 0.3),), cert.ranges)
    with pytest.raises(ValueError, match="off by|vertices"):
        verify(knots, wrong, runs, figure.pad_frame, figure.to_device)
    # a knot left out: adding it back is a neighbouring knot set that reproduces the file
    missing = kidx[3]
    fewer = [k for k in kidx if k != missing]
    with pytest.raises(ValueError, match="also reproduce"):
        check_knots(fewer, pad, cert, runs, figure.pad_frame, figure.to_device,
                    candidates=[missing], maxiter=400)  # fmt: skip
    with pytest.raises(ValueError, match="no knot set"):
        check_knots(kidx[:2], pad, cert, runs, figure.pad_frame, figure.to_device)
