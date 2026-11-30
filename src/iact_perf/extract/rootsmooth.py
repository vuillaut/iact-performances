"""Read the data points of ROOT graphs drawn as smooth curves (option ``"C"``).

A ``TGraph`` drawn with option ``"C"`` has no markers: ROOT draws a smooth curve
*through* the data points with ``TGraphPainter::Smooth`` (McConalogue's
algorithm, from the CERN routine TVIPTE) and writes it as a polyline. The
polyline holds the data points (the *knots*) and, between them, sample
points of a parametric cubic. This module tells the two apart by running
ROOT again: a Python port of ROOT 5.34 ``TGraphPainter::Smooth``,
``TGraph::Zero`` and ``TPad::PaintPolyLine`` / ``TPad::Clip`` redraws a curve
from candidate knots, and the knots are accepted only if the redrawn polyline
is the polyline of the file, vertex by vertex.

How ROOT draws such a graph (``TGraphPainter::PaintGraph``):

- Coordinates are pad coordinates: ``log10`` of the value on a log axis.
- The graph is cut into segments at every point outside the y range of the
  pad; that point ends one segment and starts the next. Points outside the x
  range are kept. Each segment is smoothed on its own, in coordinates scaled
  by ``20 / (x range)`` and ``1 / (y range)`` of the segment's points (for
  monotonic x), with an accuracy ``delta = 0.00055`` in those units.
- The polyline is clipped at the frame; a run is written each time it leaves
  the frame, and a vertex that lies on the frame edge comes out twice.

So a curve that leaves the frame has knots the reader cannot see (*hidden*
knots). They change the tangents at the ends and the scale of the segment.
They are not published values: :class:`Certificate` gives them, with the
ranges of the segment, as the parameters of the check; :func:`verify` redraws
the curve and :func:`check_knots` shows that no knot set that differs by one
vertex also reproduces the file.

:class:`SmoothFigure` reads the page (paths and texts with their transforms,
RGB and ``/Cs`` colours, text through the font ``/ToUnicode`` maps), finds the
frame, calibrates log axes on their labelled ticks and returns the polylines
by stroke. It handles figures written by ROOT's TPDF and the same figures
re-exported by macOS Quartz (e.g. from a slide). Anything unexpected raises.
The axis calibration still needs an independent check, see ``AGENTS.md``.
"""

from __future__ import annotations

import contextlib
import math
import re
import zlib
from dataclasses import dataclass

import numpy as np

from .rootgraph import _check_log_minor_ticks
from .vector import TOKEN, Color, round_color

BLACK: Color = (0.0, 0.0, 0.0)
#: Accuracy of the curve in ``TGraphPainter::Smooth`` (scaled units).
DELTA = 0.00055
#: Largest distance (pt) between a redrawn vertex and the vertex of the file.
TOLERANCE = 0.02
#: Largest deviation (pt) of a labelled tick from the fitted axis.
TICK_TOLERANCE = 0.05
#: Tolerance (pt) on device coordinates.
EPS = 0.01

_MAXIT = 20
_CC = 0.8209285
_ERR = 0.1209835


# =========================================================================== ROOT port


class _Zero:
    """``TGraph::Zero`` (ROOT 5.34): zero of a function by bracketing and secants.

    The state is static in ROOT; ``yb`` is a local reset at every call, as in
    ROOT (it matters for the next estimate after a bracket revision).
    """

    def __init__(self) -> None:
        self.a = self.b = self.ya = self.ytest = self.y1 = self.x1 = self.h = 0.0
        self.j1 = self.it = self.j3 = self.j2 = 0

    def __call__(self, k, az, bz, e2, x, y):  # returns (k, x, y)
        yb = 0.0
        if k <= 0:
            self.a, self.b = az, bz
            self.j1 = 1
            self.it = 1
            return self.j1, self.a, y
        if abs(y) <= e2:
            return 2, x, y
        if self.j1 == 1:
            self.ya = y
            self.j1 = 2
            return k, self.b, y
        if self.j1 == 2 and self.ya * y >= 0:
            self.x1, self.y1 = self.a, self.ya
            self.j1 = 3
            self.h = self.b - self.a
            self.j2 = 1
            x2 = self.a + 0.5 * self.h
            self.j3 = 1
            return self._next(k, x, x2, y)
        label = "L120" if self.j1 == 2 else "L100"
        while True:
            if label == "L100":
                if self.j1 > 3:
                    label = "L170"
                    continue
                if self.ya * y >= 0:
                    if self.j3 >= self.j2:
                        self.h *= 0.5
                        self.j2 *= 2
                        self.a, self.ya = self.x1, self.y1
                        x2 = self.a + 0.5 * self.h
                        self.j3 = 1
                    else:
                        self.a, self.ya = x, y
                        x2 = x + self.h
                        self.j3 += 1
                    return self._next(k, x, x2, y)
                label = "L120"
            elif label == "L120":
                self.b = x
                yb = y
                self.j1 = 4
                label = "L130"
            elif label == "L130":
                if abs(self.ya) > abs(yb):
                    self.x1, self.y1 = self.a, self.ya
                    x, y = self.b, yb
                else:
                    self.x1, self.y1 = self.b, yb
                    x, y = self.a, self.ya
                label = "L150"
            elif label == "L150":
                x2 = x - y * (x - self.x1) / (y - self.y1)
                self.x1, self.y1 = x, y
                self.ytest = 0.5 * min(abs(self.ya), abs(yb))
                if (x2 - self.a) * (x2 - self.b) < 0:
                    return self._next(k, x, x2, y)
                label = "L160"
            elif label == "L160":
                x2 = 0.5 * (self.a + self.b)
                self.ytest = 0
                if (x2 - self.a) * (x2 - self.b) >= 0:
                    return 2, x, y
                return self._next(k, x, x2, y)
            elif label == "L170":
                if self.j1 != 4:
                    return k, x, y
                if self.ya * y < 0:
                    self.b = x
                    yb = y
                else:
                    self.a, self.ya = x, y
                if self.ytest <= 0:
                    label = "L130"
                elif abs(y) - self.ytest <= 0:
                    label = "L150"
                else:
                    label = "L160"

    def _next(self, k, x, x2, y):
        self.it += 1
        if self.it >= _MAXIT:
            return self.j1, x, y
        return k, x2, y


def _arc(xo, yo, xe, ye, co, so, ct, st, zero: _Zero, delta: float) -> list[tuple[float, float]]:
    """Points ``Smooth`` emits for one arc, in scaled coordinates (end point included)."""
    dx, dy = xe - xo, ye - yo
    c = dx * dx + dy * dy
    a, b = co + ct, so + st
    r = dx * a + dy * b
    t = c * 6 / (math.sqrt(r * r + 2 * (7 - co * ct - so * st) * c) + r)
    xa = (a * t - 2 * dx) / t**3
    xb = (3 * dx - (co + a) * t) / t**2
    ya = (b * t - 2 * dy) / t**3
    yb = (3 * dy - (so + b) * t) / t**2
    # close to a straight line: one segment
    if 0.75 * max(abs(dx * so - dy * co), abs(dx * st - dy * ct)) <= delta:
        return [(xe, ye)]
    out: list[tuple[float, float]] = []
    xt, yt, tj = xo, yo, 0.0
    u1 = ya * xb - yb * xa
    u2 = yb * co - xb * so
    u3 = so * xa - ya * co
    kp, sb, zc = 0, 0.0, 0.0
    while True:  # one short vector per pass (label L180 of ROOT)
        s = t - tj
        iw = -2
        p1 = 2 * u1 * tj - u3
        p2 = (u1 * tj - u3) * 3 * tj + u2
        p3 = 3 * tj * ya + yb
        p4 = (p3 + yb) * tj + so
        p5 = 3 * tj * xa + xb
        p6 = (p5 + xb) * tj + co
        label = "L190"
        while True:
            if label == "L190":
                iw -= 2
                label = "L200"
            elif label == "L200":
                a = (s * ya + p3) * s + p4
                b = (s * xa + p5) * s + p6
                w1 = -s * (s * u1 + p1)
                w2 = s * s * u1 - p2
                w3 = 1.5 * w1 + w2
                wsign = abs(w1) if w3 > 0 else -abs(w1)
                sth = 0.5 + wsign / (3.4 * abs(w1) + 5.2 * abs(w3))
                z = s * sth * (s - s * sth) * (w1 * sth + w1 + w2)
                z = z * z / ((a * a + b * b) * (delta * delta))
                z = (z + 2.642937) * z / ((0.3715652 * z + 3.063444) * z + 0.2441889) - _CC
                label = "L250" if iw > 0 else ("L240" if z > _ERR else "L220")
            elif label == "L210":
                iw -= 2
                label = "L220"
            elif label == "L220":
                label = "L190" if iw + 2 == 0 else ("L290" if iw + 2 > 0 else "L230")
            elif label == "L230":  # last part of the arc
                out.append((xe, ye))
                return out
            elif label == "L240":
                kp, zc, sb = 0, z, s
                label = "L250"
            elif label == "L250":
                kp, s, z = zero(kp, 0.0, sb, _ERR, s, z)
                if kp == 2:
                    label = "L210"
                elif kp > 2:
                    label = "L230"  # ROOT: "Attempt to plot outside plot limits"
                elif iw > 0:
                    label = "L200"
                elif iw < 0:
                    z, iw = -_CC, 0
                else:
                    z, iw = zc, 1
            elif label == "L290":
                xt += s * b
                yt += s * a
                tj += s
                out.append((xt, yt))
                break


def _unit(x: float, y: float) -> tuple[float, float]:
    n = math.hypot(x, y)
    return x / n, y / n


def smooth(xs, ys, ranges=None, delta: float = DELTA) -> list[tuple[float, float]]:
    """The polyline ``TGraphPainter::Smooth`` draws for one segment (pad coordinates).

    ``xs`` must increase (an open curve without cusps). ``ranges`` is
    ``(xmin, xmax, ymin, ymax)`` of the segment when it has knots that are not
    given (they set the scale); by default the range of the given knots.
    """
    n = len(xs)
    if n < 2 or len(ys) != n:
        raise ValueError("need at least two knots with x and y")
    if any(xs[i + 1] <= xs[i] for i in range(n - 1)):
        raise ValueError("knot x must increase")
    sxmin, sxmax, symin, symax = (
        ranges if ranges is not None else (min(xs), max(xs), min(ys), max(ys))
    )
    # knots read from a file carry its rounding (1e-3 pt is ~1e-5 in log10 units)
    eps = 1e-5
    if sxmin > min(xs) + eps or sxmax < max(xs) - eps or symin > min(ys) + eps:
        raise ValueError(f"ranges {ranges} do not contain the knots")
    if symax < max(ys) - eps:
        raise ValueError(f"ranges {ranges} do not contain the knots")
    # x monotonic: one "change of sign" in x, so ROOT's ratio_signs is 20
    xratio = 20 / (sxmax - sxmin)
    yratio = 1 / (symax - symin) if symax > symin else 1.0
    X = [(x - sxmin) * xratio for x in xs]
    Y = [(y - symin) * yratio for y in ys]
    pts = [(X[0], Y[0])]
    if n == 2:
        pts.append((X[1], Y[1]))
    else:

        def at(k):  # direction terms at knot k from knots k-1, k, k+1
            dx1, dy1 = X[k] - X[k - 1], Y[k] - Y[k - 1]
            dx2, dy2 = X[k + 1] - X[k], Y[k + 1] - Y[k]
            dk1, dk2 = dx1 * dx1 + dy1 * dy1, dx2 * dx2 + dy2 * dy2
            return dx1 * dk2 + dx2 * dk1, dy1 * dk2 + dy2 * dk1, dx1, dy1, dx2, dy2

        tan = [(0.0, 0.0)] * n
        for k in range(1, n - 1):
            ctu, stu, *_ = at(k)
            tan[k] = _unit(ctu, stu)
        ctu, stu, dx1, dy1, dx2, dy2 = at(1)
        w3 = 2 * (dx1 * dy2 - dx2 * dy1)
        tan[0] = _unit(ctu + w3 * dy1, stu - w3 * dx1)
        ctu, stu, dx1, dy1, dx2, dy2 = at(n - 2)
        w3 = 2 * (dx1 * dy2 - dx2 * dy1)
        tan[-1] = _unit(ctu - w3 * dy2, stu + w3 * dx2)
        zero = _Zero()
        for k in range(1, n):
            pts += _arc(X[k - 1], Y[k - 1], X[k], Y[k], *tan[k - 1], *tan[k], zero, delta)
    return [(sxmin + x / xratio, symin + y / yratio) for x, y in pts]


def _code(x, y, frame) -> int:
    xl, yb, xr, yt = frame
    return (x < xl) | (x > xr) << 1 | (y < yb) << 2 | (y > yt) << 3


def _clip(x: list[float], y: list[float], frame) -> int:
    """``TPad::Clip`` (Cohen-Sutherland) on a 2-point segment, in place: 0 inside,
    1 clipped, 2 outside."""
    xl, yb, xr, yt = frame
    for i in range(2):
        if abs(xl - x[i]) <= abs(xr - xl) / 10000:
            x[i] = xl
        if abs(xr - x[i]) <= abs(xr - xl) / 10000:
            x[i] = xr
        if abs(yb - y[i]) <= abs(yt - yb) / 10000:
            y[i] = yb
        if abs(yt - y[i]) <= abs(yt - yb) / 10000:
            y[i] = yt
    c1, c2 = _code(x[0], y[0], frame), _code(x[1], y[1], frame)
    clipped = 0
    while c1 + c2:
        clipped = 1
        if c1 & c2:
            return 2
        ic = c1 or c2
        if ic & 1:
            xt, yt_ = xl, y[0] + (y[1] - y[0]) * (xl - x[0]) / (x[1] - x[0])
        if ic & 2:
            xt, yt_ = xr, y[0] + (y[1] - y[0]) * (xr - x[0]) / (x[1] - x[0])
        if ic & 4:
            xt, yt_ = x[0] + (x[1] - x[0]) * (yb - y[0]) / (y[1] - y[0]), yb
        if ic & 8:
            xt, yt_ = x[0] + (x[1] - x[0]) * (yt - y[0]) / (y[1] - y[0]), yt
        if ic == c1:
            x[0], y[0] = xt, yt_
            c1 = _code(xt, yt_, frame)
        else:
            x[1], y[1] = xt, yt_
            c2 = _code(xt, yt_, frame)
    return clipped


def clip_polyline(points, frame) -> list[list[tuple[float, float]]]:
    """The runs ``TPad::PaintPolyLine`` writes for a polyline clipped at ``frame``
    (``(xmin, ymin, xmax, ymax)``, pad coordinates)."""
    x = [p[0] for p in points]
    y = [p[1] for p in points]
    n = len(x)
    runs = []
    i1, npt = -1, 1
    for i in range(n - 1):
        saved = (x[i], y[i], x[i + 1], y[i + 1])
        sx, sy = [x[i], x[i + 1]], [y[i], y[i + 1]]
        iclip = _clip(sx, sy, frame)
        if iclip == 2:
            i1 = -1
            continue
        x[i], x[i + 1] = sx
        y[i], y[i + 1] = sy
        npt += 1
        if i1 < 0:
            i1 = i
        if iclip == 0 and i < n - 2:
            continue
        runs.append([(x[k], y[k]) for k in range(i1, i1 + npt)])
        if iclip:
            x[i], y[i], x[i + 1], y[i + 1] = saved
        i1, npt = -1, 1
    return runs


# =========================================================================== certificate


@dataclass(frozen=True)
class Certificate:
    """Hidden knots and segment ranges with which ROOT redraws a curve of the file.

    ``before`` and ``after`` are hidden knots (pad coordinates) drawn before the
    first and after the last visible knot; ``ranges`` is ``(xmin, xmax, ymin,
    ymax)`` of the smoothed segment, which may extend beyond the given knots
    when the graph has more hidden points. None of these is a published value:
    they are the parameters of the check.
    """

    before: tuple[tuple[float, float], ...]
    after: tuple[tuple[float, float], ...]
    ranges: tuple[float, float, float, float]


@dataclass
class Verification:
    max_distance: float  # pt, largest distance between a redrawn vertex and the file's
    n_vertices: int  # vertices of the file reproduced
    n_runs: int


def redraw(knots, cert: Certificate, frame) -> list[list[tuple[float, float]]]:
    """Runs drawn by ROOT for the visible ``knots`` (pad coordinates) and ``cert``."""
    allk = list(cert.before) + [tuple(k) for k in knots] + list(cert.after)
    xs = [k[0] for k in allk]
    ys = [k[1] for k in allk]
    return clip_polyline(smooth(xs, ys, cert.ranges), frame)


def _distance(drawn, file_runs, to_device) -> tuple[int, float]:
    """(number of vertices that do not pair up, largest distance in pt)."""
    if len(drawn) != len(file_runs):
        return 1000 * abs(len(drawn) - len(file_runs)) or 1000, math.inf
    bad = sum(abs(len(a) - len(b)) for a, b in zip(drawn, file_runs, strict=True))
    if bad:
        return bad, math.inf
    worst = 0.0
    for a, b in zip(drawn, file_runs, strict=True):
        d = np.hypot(*(to_device(np.asarray(a)) - np.asarray(b)).T)
        worst = max(worst, float(d.max()))
    return 0, worst


def verify(knots, cert: Certificate, file_runs, frame, to_device, tol: float = TOLERANCE):
    """Redraw the curve and compare with the runs of the file (device pt). Raises if
    the number of runs or vertices differ, or if a vertex is off by more than ``tol``."""
    drawn = redraw(knots, cert, frame)
    bad, worst = _distance(drawn, file_runs, to_device)
    if bad:
        shape_d = [len(r) for r in drawn]
        shape_f = [len(r) for r in file_runs]
        raise ValueError(f"redrawn runs {shape_d} vertices, file {shape_f}")
    if worst > tol:
        raise ValueError(f"redrawn curve off by {worst:.4f} pt (tolerance {tol} pt)")
    return Verification(worst, sum(len(r) for r in file_runs), len(file_runs))


def _soft(knots, cert, file_runs, frame, to_device) -> float:
    """Smooth objective for refits: squared distance of every file vertex to the
    nearest redrawn vertex, plus the difference in vertex counts."""
    try:
        drawn = redraw(knots, cert, frame)
    except (ValueError, ZeroDivisionError, OverflowError):
        return 1e9
    if not drawn:
        return 1e9
    a = np.vstack([to_device(np.asarray(r)) for r in drawn])
    b = np.vstack([np.asarray(r) for r in file_runs])
    d = np.min(np.hypot(b[:, None, 0] - a[None, :, 0], b[:, None, 1] - a[None, :, 1]), axis=1)
    return float(np.sum(d**2)) + abs(len(a) - len(b))


def refine(knots, cert: Certificate, file_runs, frame, to_device, maxiter: int = 1500):
    """Adjust the certificate by Nelder-Mead from ``cert``; returns the best one found.

    Free: both coordinates of the hidden knots before, the y of the hidden
    knots after (their x stay), and how far the ranges extend beyond the
    knots (more hidden points). Without a hidden knot before, the segment
    starts at ``cert.ranges[0]``.
    """
    from scipy.optimize import minimize

    def unpack(p):
        before = [(p[2 * j], p[2 * j + 1]) for j in range(len(cert.before))]
        i = 2 * len(before)
        after = [(a[0], p[i + j]) for j, a in enumerate(cert.after)]
        i += len(after)
        allk = before + [tuple(k) for k in knots] + after
        allx = [k[0] for k in allk]
        ally = [k[1] for k in allk]
        xmin = min(b[0] for b in before) if before else cert.ranges[0]
        ranges = (
            min(xmin, min(allx)),
            max(allx) + abs(p[i]),
            min(ally) - abs(p[i + 1]),
            max(ally) + abs(p[i + 2]),
        )
        return Certificate(tuple(before), tuple(after), ranges)

    allk = list(cert.before) + [tuple(k) for k in knots] + list(cert.after)
    p0 = [c for b in cert.before for c in b] + [a[1] for a in cert.after]
    p0 += [
        cert.ranges[1] - max(k[0] for k in allk),
        min(k[1] for k in allk) - cert.ranges[2],
        cert.ranges[3] - max(k[1] for k in allk),
    ]
    res = minimize(
        lambda p: _soft(knots, unpack(p), file_runs, frame, to_device),
        np.array(p0, float),
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": maxiter},
    )
    return unpack(res.x)


#: Two vertices at the same device x within this (pt) are at the same energy.
SAME_X = 0.0005


def shared_knots(curves: dict[str, list[list[tuple[float, float]]]]) -> dict[str, list[int]]:
    """Candidate knots of curves computed on a common energy grid.

    ``curves`` maps a name to the runs of a curve (device coordinates, as
    :meth:`SmoothFigure.curve_runs` returns them). The candidates are indices
    into the last run, the one that holds the curve:

    - its first vertex, if the curve does not enter the frame through a
      clipped run (a polyline starts at its first knot);
    - every vertex whose x is the x of a vertex of another curve within
      :data:`SAME_X`: ROOT writes the same device x for the same energy, while
      the sample points of two curves never coincide;
    - its last vertex, when it is repeated (a knot on the frame edge, see the
      module docstring); the repeated copy is not a knot.

    This is a hypothesis: :func:`verify` and :func:`check_knots` test it.
    """
    if len(curves) < 2:
        raise ValueError("shared knots need at least two curves")
    xs = {n: np.array(runs[-1])[:, 0] for n, runs in curves.items()}
    out = {}
    for name, runs in curves.items():
        v = np.array(runs[-1])
        others = np.concatenate([xs[m] for m in xs if m != name])
        last = len(v) - 1
        repeated = np.allclose(v[last], v[last - 1], atol=1e-9)
        idx = []
        for i in range(len(v)):
            if repeated and i == last:
                continue
            first = i == 0 and len(runs) == 1
            if first or np.min(np.abs(others - v[i, 0])) < SAME_X:
                idx.append(i)
        if len(idx) < 3:
            raise ValueError(f"{name}: only {len(idx)} candidate knots")
        out[name] = idx
    return out


def checkable_vertices(knots_idx, cert: Certificate) -> list[int]:
    """Vertices (indices into the curve's run) that :func:`check_knots` can test:
    the non-knot vertices of the arcs whose tangents do not depend on a hidden knot."""
    k = list(knots_idx)
    lo = k[1] if cert.before else k[0]
    hi = k[-2] if cert.after else k[-1]
    return [i for i in range(lo + 1, hi) if i not in k]


@dataclass
class KnotCheck:
    n_variants: int  # knot sets tried
    closest: float  # pt, best residual of a variant (inf if none had the right vertex count)


def check_knots(
    knots_idx,
    vertices_pad,
    cert: Certificate,
    file_runs,
    frame,
    to_device,
    candidates=None,
    reject: float = 0.1,
    maxiter: int = 600,
) -> KnotCheck:
    """Show that the knot set is the right one among its neighbours.

    For every knot set that differs from ``knots_idx`` by one vertex (an
    interior knot dropped, or a vertex of ``candidates`` added), refit the
    certificate and require that the redrawn curve misses the file by more
    than ``reject`` pt. Raises if a variant reproduces the file, or if there
    is no variant to try.

    Next to a hidden knot the test cannot decide: the hidden knot is free and
    absorbs the change. This holds for the arc from a hidden knot to the first
    visible knot and for every arc with an end whose tangent depends on a
    hidden knot (from the first to the second visible knot after a hidden
    knot, from the second-to-last to the last before one). Leave the vertices
    of those arcs out of ``candidates`` (see :func:`checkable_vertices`).

    Elsewhere the power of the test depends on the curve. On a smooth curve, a
    sample point close to a knot can often be made a knot without changing
    the drawing; the test then raises, and the knot set is not proven (see
    ``tests/test_rootsmooth.py``). Report ``closest`` next to the redraw
    residual: it is the margin the data gave.
    """
    knots_idx = list(knots_idx)
    candidates = [i for i in (candidates or []) if i not in knots_idx]
    variants = [[k for k in knots_idx if k != d] for d in knots_idx[1:-1]]
    variants += [sorted(knots_idx + [c]) for c in candidates]
    if not variants:
        raise ValueError("no knot set to compare with")
    closest = math.inf
    for idx in variants:
        knots = [tuple(vertices_pad[i]) for i in idx]
        c = refine(knots, cert, file_runs, frame, to_device, maxiter=maxiter)
        bad, worst = _distance(redraw(knots, c, frame), file_runs, to_device)
        if not bad:
            closest = min(closest, worst)
            if worst < reject:
                got = np.round([k[0] for k in knots], 3).tolist()
                raise ValueError(f"knots at x={got} also reproduce the file ({worst:.4f} pt)")
    return KnotCheck(len(variants), closest)


# =========================================================================== page reader


@dataclass
class Stroke:
    """A stroked path in page coordinates (pt)."""

    pts: list[tuple[float, float]]
    color: Color
    width: float
    dashed: bool

    @property
    def style(self) -> tuple:
        return (self.color, round(self.width, 2), self.dashed)


@dataclass
class Text:
    x: float
    y: float
    text: str
    rotated: bool
    size: float


@dataclass
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float
    color: Color
    stroked: bool


def _objects(pdf: bytes) -> dict[int, bytes]:
    return {
        int(m.group(1)): m.group(2) for m in re.finditer(rb"(\d+) 0 obj\s*(.*?)endobj", pdf, re.S)
    }


def _stream(obj: bytes) -> bytes:
    m = re.search(rb"stream\r?\n(.*?)endstream", obj, re.S)
    if m is None:
        raise ValueError("object has no stream")
    data = m.group(1)
    if b"FlateDecode" in obj[: obj.find(b"stream")]:
        return zlib.decompressobj().decompress(data)
    return data


def page_content(pdf: bytes) -> bytes:
    """The content stream of the single page of ``pdf``."""
    objs = _objects(pdf)
    pages = [o for o in objs.values() if re.search(rb"/Type\s*/Page\b(?!s)", o)]
    if len(pages) != 1:
        raise ValueError(f"{len(pages)} pages, expected one")
    refs = re.findall(rb"/Contents\s*\[?\s*((?:\d+ 0 R\s*)+)", pages[0])
    if not refs:
        raise ValueError("page without /Contents")
    nums = [int(n) for n in re.findall(rb"(\d+) 0 R", refs[0])]
    return b"\n".join(_stream(objs[n]) for n in nums)


def _to_unicode(pdf: bytes) -> dict[str, dict[int, str]]:
    """Font resource name -> {code: text} from the fonts' ``/ToUnicode`` CMaps."""
    objs = _objects(pdf)
    out: dict[str, dict[int, str]] = {}
    for d in re.findall(rb"/Font\s*<<(.*?)>>", pdf, re.S):
        for name, ref in re.findall(rb"/([\w.+-]+)\s+(\d+) 0 R", d):
            font = objs.get(int(ref), b"")
            tu = re.search(rb"/ToUnicode\s+(\d+) 0 R", font)
            if not tu:
                continue
            cmap = _stream(objs[int(tu.group(1))])
            table: dict[int, str] = {}
            for block in re.findall(rb"beginbfchar(.*?)endbfchar", cmap, re.S):
                for src, dst in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block):
                    table[int(src, 16)] = chr(int(dst, 16))
            for block in re.findall(rb"beginbfrange(.*?)endbfrange", cmap, re.S):
                for a, b, dst in re.findall(
                    rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block
                ):
                    for i, code in enumerate(range(int(a, 16), int(b, 16) + 1)):
                        table[code] = chr(int(dst, 16) + i)
            out[name.decode()] = table
    return out


def _literal(raw: bytes) -> bytes:
    out = bytearray()
    i = 0
    while i < len(raw):
        c = raw[i]
        if c == 0x5C and i + 1 < len(raw):
            n = raw[i + 1]
            if 0x30 <= n <= 0x37:
                j = i + 1
                while j < min(i + 4, len(raw)) and 0x30 <= raw[j] <= 0x37:
                    j += 1
                out.append(int(raw[i + 1 : j], 8) & 0xFF)
                i = j
                continue
            out.append({0x6E: 10, 0x72: 13, 0x74: 9, 0x62: 8, 0x66: 12}.get(n, n))
            i += 2
            continue
        out.append(c)
        i += 1
    return bytes(out)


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


def _apply(m, x, y):
    a, b, c, d, e, f = m
    return a * x + c * y + e, b * x + d * y + f


#: ROOT's TPDF places the figure on its page with these ``cm`` at the top of the stream.
_TPDF_PLACEMENT = re.compile(rb"^\s*(?:(?:[-+]?(?:\d+\.?\d*|\.\d+)\s+){6}cm\s*)+")


def read_page(pdf: bytes) -> tuple[list[Stroke], list[Rect], list[Text]]:
    """Stroked paths, rectangles and texts of the page, in page coordinates.

    For a figure written by ROOT's TPDF (its producer says ROOT), the leading
    placement ``cm`` (a rotation to landscape) is dropped, so that x is the
    abscissa of the figure.
    """
    content = page_content(pdf)
    if re.search(rb"/Creator\s*\(ROOT", pdf):
        content = _TPDF_PLACEMENT.sub(b"", content, count=1)
    unicode = _to_unicode(pdf)
    ident = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    st = {"ctm": ident, "rgb": BLACK, "width": 1.0, "dashed": False, "font": "", "size": 1.0}
    stack: list[dict] = []
    strokes: list[Stroke] = []
    rects: list[Rect] = []
    texts: list[Text] = []
    path: list[tuple[float, float]] = []
    subpaths: list[list[tuple[float, float]]] = []
    pending_rects: list[tuple[float, float, float, float]] = []
    tm = ident
    in_text = False
    operands: list[bytes] = []
    for m in TOKEN.finditer(content):
        kind, tok = m.lastgroup, m.group(0)
        if kind != "op":
            operands.append(tok)
            continue
        op = tok.decode("latin1")
        nums = []
        for o in operands:
            if o[:1] not in (b"(", b"/", b"[", b"]"):
                with contextlib.suppress(ValueError):
                    nums.append(float(o))
        if op == "q":
            stack.append(dict(st))
        elif op == "Q":
            if stack:
                st = stack.pop()
        elif op == "cm":
            st["ctm"] = _mul(tuple(nums[-6:]), st["ctm"])
        elif op == "w":
            st["width"] = nums[-1]
        elif op in ("RG", "SC", "SCN") and len(nums) >= 3:
            st["rgb"] = tuple(nums[-3:])
        elif op in ("RG", "SC", "SCN", "G") and len(nums) == 1:
            st["rgb"] = (nums[-1],) * 3
        elif op == "d":
            st["dashed"] = len(nums) > 1  # [a b ...] phase
        elif op == "m":
            if path:
                subpaths.append(path)
            path = [_apply(st["ctm"], nums[-2], nums[-1])]
        elif op == "l":
            path.append(_apply(st["ctm"], nums[-2], nums[-1]))
        elif op == "c":
            raise ValueError("Bezier curve in the page: not a ROOT polyline figure")
        elif op == "h":
            if path:
                path.append(path[0])
        elif op == "re":
            x, y, w, h = nums[-4:]
            pending_rects.append((x, y, w, h))
        elif op in ("S", "s", "f", "f*", "F", "B", "B*", "b", "b*", "n"):
            if path:
                subpaths.append(path)
            if op in ("S", "s"):
                for sp in subpaths:
                    if len(sp) >= 2:
                        strokes.append(
                            Stroke(sp, round_color(st["rgb"]), st["width"], st["dashed"])
                        )
            for x, y, w, h in pending_rects:
                (xa, ya), (xb, yb) = _apply(st["ctm"], x, y), _apply(st["ctm"], x + w, y + h)
                rects.append(
                    Rect(
                        min(xa, xb),
                        min(ya, yb),
                        max(xa, xb),
                        max(ya, yb),
                        round_color(st["rgb"]),
                        op in ("S", "s", "B", "B*", "b", "b*"),
                    )
                )
            path, subpaths, pending_rects = [], [], []
        elif op == "BT":
            in_text = True
            tm = ident
        elif op == "ET":
            in_text = False
        elif op == "Tf":
            names = [o for o in operands if o[:1] == b"/"]
            if names:
                st["font"] = names[-1][1:].decode("latin1")
            if nums:
                st["size"] = nums[-1]
        elif op == "Tm":
            tm = tuple(nums[-6:])
        elif op == "Td":
            tm = _mul((1.0, 0.0, 0.0, 1.0, nums[-2], nums[-1]), tm)
        elif op in ("Tj", "TJ") and in_text:
            raw = b"".join(_literal(o[1:-1]) for o in operands if o[:1] == b"(")
            table = unicode.get(st["font"])
            s = "".join(table.get(c, chr(c)) for c in raw) if table else raw.decode("latin1")
            s = s.replace("−", "-").replace("\xad", "-")
            full = _mul(tm, st["ctm"])
            a, b, c, d, e, f = full
            texts.append(Text(e, f, s, abs(b) > 1e-9 or a < 0, st["size"] * math.hypot(a, b)))
        operands = []
    return strokes, rects, texts


# =========================================================================== figure


@dataclass
class LogAxis:
    """``log10(value) = a + b * device``, calibrated on the labelled major ticks."""

    a: float
    b: float
    residual: float  # pt
    n_ticks: int

    def log10(self, device) -> np.ndarray:
        return self.a + self.b * np.asarray(device, dtype=float)

    def device(self, log10_value) -> np.ndarray:
        return (np.asarray(log10_value, dtype=float) - self.a) / self.b


class SmoothFigure:
    """A single-frame ROOT figure with log axes and curves drawn with option ``"C"``."""

    def __init__(self, pdf: bytes):
        self.strokes, self.rects, self.texts = read_page(pdf)
        self.frame = self._frame()
        x0, y0, x1, y1 = self.frame
        self.x = self._axis(vertical_ticks=True)
        self.y = self._axis(vertical_ticks=False)
        self.x_title = "".join(
            t.text for t in sorted(self._below(), key=lambda t: t.x) if not _is_label_piece(t.text)
        ).strip()
        self.y_title = "".join(
            t.text
            for t in sorted((t for t in self.texts if t.rotated and t.x < x0), key=lambda t: t.y)
        ).strip()

    # -- frame and axes

    def _ticks_on(self, frame, vertical: bool) -> dict[float, float]:
        """{position: length} of the tick marks on the bottom (x) or left (y) side.

        A tick is a short black segment that starts on the frame side and is
        perpendicular to it; zero-length segments (Quartz writes some) are not.
        """
        x0, y0, x1, y1 = frame
        out = {}
        for s in self.strokes:
            if s.color != BLACK or len(s.pts) != 2:
                continue
            (xa, ya), (xb, yb) = s.pts
            length = abs(xa - xb) + abs(ya - yb)
            if length < 0.5:
                continue
            on_x = (vertical and abs(xa - xb) < EPS and x0 - EPS <= xa <= x1 + EPS
                    and abs(min(ya, yb) - y0) < EPS and length < (y1 - y0) / 10)  # fmt: skip
            on_y = (not vertical and abs(ya - yb) < EPS and y0 - EPS <= ya <= y1 + EPS
                    and abs(min(xa, xb) - x0) < EPS and length < (x1 - x0) / 10)  # fmt: skip
            if on_x:
                out[round(xa, 3)] = length
            if on_y:
                out[round(ya, 3)] = length
        return out

    def _frame(self):
        frames = []
        for r in self.rects:
            if not r.stroked or r.color != BLACK:
                continue
            f = (r.x0, r.y0, r.x1, r.y1)
            if len(self._ticks_on(f, True)) >= 2 and len(self._ticks_on(f, False)) >= 2:
                frames.append(f)
        frames = sorted(set(tuple(round(v, 3) for v in f) for f in frames))
        if len(frames) != 1:
            raise ValueError(f"{len(frames)} frames with tick marks, expected one")
        return frames[0]

    def _below(self):
        x0, y0, x1, y1 = self.frame
        return [
            t
            for t in self.texts
            if not t.rotated and y0 - 60 < t.y < y0 and x0 - 20 < t.x < x1 + 40
        ]

    def _axis(self, vertical_ticks: bool) -> LogAxis:
        x0, y0, x1, y1 = self.frame
        ticks = self._ticks_on(self.frame, vertical_ticks)
        longest = max(ticks.values())
        major = sorted(p for p, ln in ticks.items() if ln >= 0.9 * longest)
        minor = sorted(p for p in ticks if p not in major)
        if vertical_ticks:
            pool = [t for t in self._below() if _is_label_piece(t.text)]
        else:
            pool = [
                t for t in self.texts
                if not t.rotated and x0 - 60 < t.x < x0 and y0 - 15 < t.y < y1 + 15
                and _is_label_piece(t.text)
            ]  # fmt: skip
        labels = _log_labels(pool, along_x=vertical_ticks)
        if len(labels) != len(major):
            raise ValueError(f"{len(labels)} labels {labels} for {len(major)} major ticks {major}")
        pairs = list(zip(major, [v for _, v in labels], strict=True))
        for (tick, _), (pos, _) in zip(pairs, labels, strict=True):
            if abs(pos - tick) > 25:
                raise ValueError(f"label at {pos} is not next to its tick at {tick}")
        dev = np.array([p for p, _ in pairs])
        val = np.array([v for _, v in pairs])
        if len(pairs) < 2:
            raise ValueError(f"need two labelled ticks, got {pairs}")
        b, a = np.polyfit(dev, val, 1)
        if b <= 0:
            raise ValueError("axis calibration is inverted or degenerate")
        residual = float(np.max(np.abs(val - (a + b * dev))) / b)
        if residual > TICK_TOLERANCE:
            raise ValueError(f"tick labels are not on a line: residual {residual} pt")
        # two labels fit any line: the minor ticks (k x 10^n) check the scale
        _check_log_minor_ticks(float(a), float(b), minor, need=4 if len(pairs) == 2 else 0)
        return LogAxis(float(a), float(b), residual, len(pairs))

    # -- conversions

    def to_pad(self, pts) -> np.ndarray:
        p = np.asarray(pts, dtype=float)
        return np.stack([self.x.log10(p[:, 0]), self.y.log10(p[:, 1])], 1)

    def to_device(self, pad) -> np.ndarray:
        p = np.asarray(pad, dtype=float)
        return np.stack([self.x.device(p[:, 0]), self.y.device(p[:, 1])], 1)

    @property
    def pad_frame(self) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = self.frame
        lo, hi = self.to_pad([(x0, y0), (x1, y1)])
        return (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))

    # -- content

    def inside(self, x: float, y: float) -> bool:
        x0, y0, x1, y1 = self.frame
        return x0 - EPS <= x <= x1 + EPS and y0 - EPS <= y <= y1 + EPS

    def curve_runs(self, style: tuple, min_vertices: int = 5) -> list[list[tuple[float, float]]]:
        """The runs of one curve: the strokes of ``style`` with at least
        ``min_vertices`` vertices, plus the short runs that join them at the frame
        (a curve entering the frame is written as a 2-vertex run first).

        Raises if a vertex is outside the frame, if the runs do not chain, or if
        there is none.
        """
        mine = [s for s in self.strokes if s.style == style and all(self.inside(*q) for q in s.pts)]
        long_ = [i for i, s in enumerate(mine) if len(s.pts) >= min_vertices]
        if not long_:
            raise ValueError(f"no curve drawn with style {style}")
        if len(long_) != 1:
            raise ValueError(f"{len(long_)} long strokes with style {style}, expected one curve")
        i = long_[0]
        runs = [mine[i].pts]
        # runs that end where the curve starts (entering the frame), drawn just before it
        j = i - 1
        while (
            j >= 0 and len(mine[j].pts) == 2 and np.allclose(mine[j].pts[-1], runs[0][0], atol=1e-6)
        ):
            runs.insert(0, mine[j].pts)
            j -= 1
        for s in mine:
            if any(s.pts is r for r in runs):
                continue
            if len(s.pts) >= 3:
                raise ValueError(
                    f"stroke of style {style} with {len(s.pts)} vertices is not part of the curve"
                )
        return [list(map(tuple, r)) for r in runs]

    def legend(self) -> list[tuple[tuple, str]]:
        """(style, text) of the legend entries: a short horizontal stroke inside the
        frame with a text just right of it at the same height. Raises if none."""
        out = []
        for t in self.texts:
            if t.rotated or not self.inside(t.x, t.y):
                continue
            near = [
                s for s in self.strokes
                if len(s.pts) == 2 and abs(s.pts[0][1] - s.pts[1][1]) < EPS
                and 0 < t.x - max(s.pts[0][0], s.pts[1][0]) < 15
                and -2 < s.pts[0][1] - t.y < 10
                and abs(s.pts[0][0] - s.pts[1][0]) > 10
            ]  # fmt: skip
            if len(near) > 1:
                raise ValueError(f"legend text {t.text!r} has {len(near)} line samples")
            if near:
                out.append((near[0].style, t.text.strip()))
        if not out:
            raise ValueError("no legend found in the figure")
        return out


def _is_label_piece(s: str) -> bool:
    return bool(re.fullmatch(r"\s*-?\d+\s*|\s*-\s*", s))


def _log_labels(texts: list[Text], along_x: bool) -> list[tuple[float, float]]:
    """Labels of a log axis: [(position, log10 value)], sorted by position.

    A label is ``10`` with its exponent as superscript pieces (``-``, digits) up
    and right of it, or a plain number (``1``, ``10``) with no superscript.
    """
    items = sorted(texts, key=lambda t: (t.x, t.y))
    used: set[int] = set()
    out = []
    bases = []
    for i, t in enumerate(items):
        if t.text.strip() != "10":
            continue
        sup = [
            j for j, u in enumerate(items)
            if j != i and 2 < u.y - t.y < 12 and 0 < u.x - t.x < 30 and u.size < t.size
        ]  # fmt: skip
        if sup:
            bases.append((i, sup))
    for i, sup in bases:
        t = items[i]
        pieces = "".join(items[j].text.strip() for j in sorted(sup, key=lambda j: items[j].x))
        if not re.fullmatch(r"-?\d+", pieces):
            raise ValueError(f"exponent of the label at ({t.x}, {t.y}) is {pieces!r}")
        used.update([i, *sup])
        out.append(((t.x if along_x else t.y), float(pieces)))
    for i, t in enumerate(items):
        if i in used:
            continue
        s = t.text.strip()
        if re.fullmatch(r"\d+", s) and float(s) > 0:
            out.append(((t.x if along_x else t.y), math.log10(float(s))))
        elif s:
            raise ValueError(f"unexpected label piece {s!r} at ({t.x}, {t.y})")
    return sorted(out)


def round_sig(values, digits: int = 4) -> np.ndarray:
    """Round to ``digits`` significant digits."""
    return np.array([float(f"{v:.{digits}g}") for v in np.atleast_1d(values)])
