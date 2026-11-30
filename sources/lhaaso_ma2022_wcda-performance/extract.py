"""Extract the records of lhaaso_ma2022_wcda-performance.

    python sources/lhaaso_ma2022_wcda-performance/extract.py

Figure 26 of Chapter 1 of the LHAASO Science Book (Ma et al. 2022), read from
the arXiv PDF of the book (1905.02773v4, page 16). The publisher redrew the
ROOT figure into the page: markers are filled paths, tick labels are glyph
outlines with no text. :mod:`iact_perf.extract.pagefigure` reads the paths;
the tick labels and legend texts are typed below as printed and checked
against the glyphs (the same glyph is never typed as two characters, and each
label must sit on a tick).
"""

from __future__ import annotations

from pathlib import Path

import astropy.units as u
import numpy as np

from iact_perf.extract import arxiv
from iact_perf.extract import pagefigure as pf
from iact_perf.records import write_record
from iact_perf.schema import SCHEMA_VERSION, RecordMeta

HERE = Path(__file__).parent
ARXIV = "1905.02773v4"
PAGE = 16
FIG6_PAGE = 79  # Chapter 3, Fig. 6: WCDA effective areas again, with text tick labels
LOCATION = "Chapter 1, Fig. 26 (arXiv:1905.02773v4, page 16)"
BLACK = ("cmyk", 0.0, 0.0, 0.0, 1.0)
MARKER = (1.74, 1.74)  # marker box, pt
DIGITS = 3  # ticks of the original plot are off their grid by up to 0.06 pt (0.3-0.7 %)

#: Tick labels as printed, in increasing order: (x labels, x log?, y labels, y log?).
#: "^" marks a superscript character.
PANELS = {
    "effective_area": (
        ["1", "1.5", "2", "2.5", "3", "3.5", "4", "4.5", "5"], False,
        ["10^2", "10^3", "10^4", "10^5", "10^6"], True,
    ),
    "energy_resolution": (
        ["1", "10"], True,
        ["0", "0.2", "0.4", "0.6", "0.8", "1", "1.2", "1.4"], False,
    ),
    "angular_resolution": (
        ["0.2", "0.3", "1", "2", "3", "4", "5", "6", "7", "10", "20", "30", "40", "100"], True,
        ["0.2", "0.4", "0.6", "0.8", "1", "1.2", "1.4"], False,
    ),
}  # fmt: skip
#: Tick step of the linear axes (for the check of the unlabelled ticks).
LINEAR_STEP = {("effective_area", "x"): 0.1, ("energy_resolution", "y"): 0.05,
               ("angular_resolution", "y"): 0.05}  # fmt: skip

#: Legend texts as printed, top to bottom.
LEGEND_AEFF = ["0°≤θ<15°", "15°≤θ<30°", "30°≤θ<45°", "45°≤θ<60°"]
LEGEND_ERES = ["Gamma", "Proton"]
ZENITH = {  # legend text -> zenith range of the record
    "0°≤θ<15°": ("0 deg", "15 deg"),
    "15°≤θ<30°": ("15 deg", "30 deg"),
    "30°≤θ<45°": ("30 deg", "45 deg"),
    "45°≤θ<60°": ("45 deg", "60 deg"),
}


def load_pdf(cache_dir: Path | None) -> bytes:
    pdf = arxiv.read_file(ARXIV, "main.pdf", cache_dir)
    for page, needed in ((PAGE, ("Fig. 26.", "030001-10", "WCDA")), (FIG6_PAGE, ("Fig. 6.",))):
        texts = " ".join(t.text for t in pf.page_texts(pdf, page))
        for n in needed:
            if n not in texts:
                raise ValueError(f"page {page} of the arXiv PDF does not contain {n!r}")
    return pdf


# --------------------------------------------------------------------------- layout


def frames(paths) -> dict[str, tuple]:
    """The four panel frames (black stroked boxes larger than 100 x 80 pt)."""
    boxes = []
    for p in paths:
        b = p.bbox
        big = p.stroked and p.color == BLACK and b[2] - b[0] > 100 and b[3] - b[1] > 80
        if big and not any(np.allclose(b, c, atol=0.02) for c in boxes):
            boxes.append(b)
    if len(boxes) != 4:
        raise ValueError(f"expected 4 panel frames, found {len(boxes)}")
    top = sorted((b for b in boxes if b[1] > 250), key=lambda b: b[0])
    bottom = sorted((b for b in boxes if b[1] < 250), key=lambda b: b[0])
    if len(top) != 2 or len(bottom) != 2:
        raise ValueError("expected two rows of two panels")
    return {"effective_area": top[0], "energy_resolution": top[1],
            "angular_resolution": bottom[0], "q_factor": bottom[1]}  # fmt: skip


def calibrate(paths, name: str, frame, alphabet: pf.Alphabet) -> tuple[pf.Axis, pf.Axis]:
    xl, xlog, yl, ylog = PANELS[name]
    x0, y0, x1, y1 = frame
    axes = []
    for along, labels, log, edge, region in (
        ("x", xl, xlog, "bottom", (x0 - 10, y0 - 7, x1 + 10, y0 - 0.5)),
        ("y", yl, ylog, "left", (x0 - 14, y0 - 6, x0 - 0.5, y1 + 6)),
    ):
        read = pf.read_labels(pf.glyphs(paths, region, BLACK), labels, along, alphabet)
        ticks = pf.frame_ticks(paths, frame, edge, BLACK)
        pairs = pf.label_ticks(
            [(c, pf.label_value(s)) for c, s in read], ticks, major_only=log and along == "y"
        )
        axis = pf.fit_axis(pairs, log)
        pf.check_ticks(axis, ticks, LINEAR_STEP.get((name, along)))
        axes.append(axis)
    return axes[0], axes[1]


def legend(paths, frame, texts: list[str], alphabet: pf.Alphabet) -> dict[str, tuple]:
    """Legend text -> (colour, marker signature), from the legend box of a panel.

    The box is the black stroked rectangle inside the frame; each legend row
    is a marker followed by glyphs. ``texts`` are typed top to bottom.
    """
    x0, y0, x1, y1 = frame
    boxes = [
        p.bbox for p in paths
        if p.stroked and p.color == BLACK and 20 < p.bbox[2] - p.bbox[0] < 60
        and x0 < p.bbox[0] and p.bbox[2] < x1 and y0 < p.bbox[1] and p.bbox[3] < y1
    ]  # fmt: skip
    if len(boxes) != 1:
        raise ValueError(f"expected one legend box in {frame}, found {len(boxes)}")
    box = boxes[0]
    marks = [
        (i, p) for i, p in enumerate(paths)
        if not p.stroked and len(p.subpaths) == 1
        and abs(p.bbox[2] - p.bbox[0] - MARKER[0]) < 0.02
        and abs(p.bbox[3] - p.bbox[1] - MARKER[1]) < 0.02
        and box[0] < p.centre[0] < box[2] and box[1] < p.centre[1] < box[3]
    ]  # fmt: skip
    if len(marks) != len(texts):
        raise ValueError(f"{len(marks)} legend markers, {len(texts)} legend texts")
    right = max(p.bbox[2] for _, p in marks) + 0.5
    gl = pf.glyphs(paths, (right, box[1], box[2], box[3]), BLACK)
    rows = pf.label_words(gl, texts[::-1], "y")  # bottom to top
    out = {}
    for word, text in zip(rows, texts[::-1], strict=True):
        alphabet.assign(word, text)
        wy = word.centre[1]
        _, p = min(marks, key=lambda m: abs(m[1].centre[1] - wy))
        if abs(p.centre[1] - wy) > 1.0:
            raise ValueError(f"legend text {text!r} has no marker on its row")
        out[text] = (p.fill, pf.signature(p))
    if len({c for c, _ in out.values()}) != len(out):
        raise ValueError(f"legend colours are not distinct: {out}")
    return out


def series(paths, frame, color, sig, box_of_legend=None) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Centres of the data markers of one series, the number of markers outside
    the frame (dropped) and the number of markers drawn again on the same spot
    (kept once: the reader sees one marker). The legend marker (inside the
    legend box) is not data."""
    pad = (frame[0] - 30, frame[1] - 30, frame[2] + 30, frame[3] + 30)
    found = pf.markers(paths, color, MARKER, pad)
    if not found:
        raise ValueError(f"no markers of colour {color}")
    bad = {m.signature for m in found} - {sig}
    if bad:
        raise ValueError(f"markers of colour {color} with other shapes {bad}")
    inside = [m for m in found if frame[0] <= m.x <= frame[2] and frame[1] <= m.y <= frame[3]]
    if box_of_legend is not None:
        bx = box_of_legend
        in_box = [m for m in inside if bx[0] < m.x < bx[2] and bx[1] < m.y < bx[3]]
        if len(in_box) != 1:
            raise ValueError(f"{len(in_box)} markers of colour {color} in the legend box")
        inside = [m for m in inside if m not in in_box]
    n_out = len(found) - len(inside) - (1 if box_of_legend is not None else 0)
    unique = sorted({(round(m.x, 3), round(m.y, 3)): m for m in inside}.values(), key=lambda m: m.x)
    xs = np.array([m.x for m in unique])
    ys = np.array([m.y for m in unique])
    return xs, ys, n_out, len(inside) - len(unique)


def legend_box(paths, frame):
    x0, y0, x1, y1 = frame
    return next(
        p.bbox for p in paths
        if p.stroked and p.color == BLACK and 20 < p.bbox[2] - p.bbox[0] < 60
        and x0 < p.bbox[0] and p.bbox[2] < x1 and y0 < p.bbox[1] and p.bbox[3] < y1
    )  # fmt: skip


# --------------------------------------------------------------------------- reading


def read_figure(content: bytes) -> dict:
    paths = pf.read_paths(content)
    fr = frames(paths)
    alphabet = pf.Alphabet()
    axes = {name: calibrate(paths, name, fr[name], alphabet) for name in PANELS}
    out = {"axes": axes, "alphabet": alphabet, "curves": {}}

    # effective area: four zenith ranges
    leg = legend(paths, fr["effective_area"], LEGEND_AEFF, alphabet)
    box = legend_box(paths, fr["effective_area"])
    ax, ay = axes["effective_area"]
    for text, (color, sig) in leg.items():
        xs, ys, n_out, n_dup = series(paths, fr["effective_area"], color, sig, box)
        out["curves"][("effective_area", text)] = (10 ** ax(xs), ay(ys), n_out, n_dup)

    # energy resolution: gamma only (the proton curve is not a gamma-ray performance)
    leg = legend(paths, fr["energy_resolution"], LEGEND_ERES, alphabet)
    box = legend_box(paths, fr["energy_resolution"])
    ax, ay = axes["energy_resolution"]
    color, sig = leg["Gamma"]
    xs, ys, n_out, n_dup = series(paths, fr["energy_resolution"], color, sig, box)
    out["curves"][("energy_resolution", "Gamma")] = (ax(xs), ay(ys), n_out, n_dup)

    # angular resolution: one series, no legend; the caption says it is WCDA's
    ax, ay = axes["angular_resolution"]
    frame = fr["angular_resolution"]
    colors = {
        p.fill for p in paths
        if not p.stroked and len(p.subpaths) == 1 and p.fill != BLACK
        and abs(p.bbox[2] - p.bbox[0] - MARKER[0]) < 0.02
        and frame[0] <= p.centre[0] <= frame[2] and frame[1] <= p.centre[1] <= frame[3]
    }  # fmt: skip
    if len(colors) != 1:
        raise ValueError(f"expected one marker colour in the angular resolution panel: {colors}")
    color = colors.pop()
    sigs = {m.signature for m in pf.markers(paths, color, MARKER, frame)}
    if len(sigs) != 1:
        raise ValueError(f"several marker shapes in the angular resolution panel: {sigs}")
    xs, ys, n_out, n_dup = series(paths, frame, color, sigs.pop())
    out["curves"][("angular_resolution", None)] = (ax(xs), ay(ys), n_out, n_dup)
    return out


# --------------------------------------------------------------------------- checks


def check(fig: dict) -> None:
    curves = fig["curves"]
    # The four effective area series share one energy binning: every energy of
    # a series lies on the energies of the 0-15 deg series or between them on
    # a regular log grid (a calibration-free property of the values).
    ref = np.log10(curves[("effective_area", LEGEND_AEFF[0])][0])
    span = ref[-1] - ref[0]
    n0 = int(span / np.median(np.diff(ref)))

    def worst(st):
        k = (ref - ref[0]) / st
        return np.max(np.abs(k - np.round(k)))

    step = min((span / n for n in range(n0 - 1, n0 + 3)), key=worst)
    for text in LEGEND_AEFF:
        loge = np.log10(curves[("effective_area", text)][0])
        k = (loge - ref[0]) / step
        # positions in the original plot are quantised (steps of 0.0397 or 0.0419
        # dex for a 0.04 dex grid), hence the tolerance of 0.1 step
        if np.max(np.abs(k - np.round(k))) > 0.1:
            raise ValueError(f"effective area energies of {text} are off the common grid")
    # Text, Chapter 1 p. 10 (first pool): "angular resolution better than 0.2 deg
    # at 10 TeV and 1.0 deg at 600 GeV".
    e, r = curves[("angular_resolution", None)][:2]
    at10 = np.interp(np.log10(10.0), np.log10(e), r)
    at06 = np.interp(np.log10(0.6), np.log10(e), r)
    if not (at10 < 0.2 and at06 < 1.0):
        raise ValueError(f"angular resolution {at10:.3f} deg at 10 TeV, {at06:.3f} at 0.6 TeV")
    # The decade of the y axis (typed labels whose exponents the glyph check
    # cannot pin): Fig. 6 of Chapter 3 shows WCDA effective areas for the same
    # zenith ranges, on the same energy grid, with tick labels written as text.
    # Its 0-15 deg gamma-ray curve must be within a factor 1.3 at every point (a
    # wrong decade gives a factor 10).
    e, a = curves[("effective_area", LEGEND_AEFF[0])][:2]
    e6, a6 = fig["fig6"]
    if len(e6) != len(e):
        raise ValueError(f"Fig. 6 has {len(e6)} points, Fig. 26 {len(e)}")
    if np.max(np.abs(np.log10(e6 / e))) > 0.005:
        raise ValueError("Fig. 6 and Fig. 26 effective area energies differ")
    ratio = np.log10(a6 / a)
    if np.max(np.abs(ratio)) > np.log10(1.3):
        raise ValueError(
            f"Fig. 6 / Fig. 26 effective area: {10 ** ratio.min():.3f}-{10 ** ratio.max():.3f}"
        )
    fig["fig6_ratio"] = (10 ** ratio.min(), 10 ** ratio.max())
    # Chapter 3 Sec. 2.3 quotes "about 30,000 m2 at 1 TeV" after its gamma/hadron
    # selection: reported in the notes, not a check (a different selection).
    fig["at_1tev_over_text"] = 10 ** np.interp(3.0, np.log10(e), np.log10(a)) / 3.0e4


def read_fig6(pdf: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Energies and values of the 0-15 deg gamma-ray curve of Chapter 3 Fig. 6 (top panel)."""
    paths = pf.read_paths(pf.page_content(pdf, FIG6_PAGE))
    texts = pf.page_texts(pdf, FIG6_PAGE)
    black = ("cs", 0.0)
    boxes = sorted(
        {tuple(round(v, 3) for v in p.bbox) for p in paths
         if p.stroked and p.color == black and p.bbox[2] - p.bbox[0] > 100
         and p.bbox[3] - p.bbox[1] > 80},
        key=lambda b: -b[1],
    )  # fmt: skip
    if len(boxes) != 2:
        raise ValueError(f"Fig. 6: expected two panels, found {len(boxes)}")
    frame = boxes[0]  # top panel: gamma rays (caption)
    x0, y0, x1, y1 = frame
    # x labels: one text "1 1.5 2 ... 5" under the axis, one number per major tick
    under = [t for t in texts if x0 - 5 < t.x < x1 and y0 - 12 < t.y < y0]
    if len(under) != 1:
        raise ValueError(f"Fig. 6: expected one x label text, found {[t.text for t in under]}")
    xvals = [float(v) for v in under[0].text.split()]
    tx = pf.frame_ticks(paths, frame, "bottom", black)
    major = [t for t in tx if t.length > max(q.length for q in tx) - 0.1]
    if len(major) != len(xvals):
        raise ValueError(f"Fig. 6: {len(major)} major x ticks, {len(xvals)} labels")
    ax = pf.fit_axis([(t.position, v) for t, v in zip(major, xvals, strict=True)], False)
    ty = pf.frame_ticks(paths, frame, "left", black)
    ly = pf.power_labels(texts, (x0 - 14, y0 - 4, x0 - 1, y1 + 4))
    ay = pf.fit_axis(pf.label_ticks([(y, v) for _, y, v in ly], ty, 1.5, True), True)
    # same ROOT canvas as Fig. 26 (the 70 tick is 0.003 dex off in both); larger scale
    pf.check_ticks(ax, tx, 0.1, tol=0.1)
    pf.check_ticks(ay, ty, tol=0.1)
    leg = [t for t in texts if t.text.strip() == "<15" and x0 < t.x < x1 and y0 < t.y < y1]
    if len(leg) != 1:
        raise ValueError("Fig. 6: legend entry '<15' not found")
    # the legend marker left of the "0°≤θ<15°" text gives the colour
    marks = [
        p for p in paths
        if not p.stroked and len(p.subpaths) == 1 and abs(p.centre[1] - leg[0].y - 2) < 3
        and p.centre[0] < leg[0].x and p.bbox[2] - p.bbox[0] < 3
        and p.fill not in (black, ("cs", 1.0, 1.0, 1.0))
    ]  # fmt: skip
    colors = {p.fill for p in marks}
    if len(colors) != 1:
        raise ValueError(f"Fig. 6: legend marker colour of '0°≤θ<15°': {colors}")
    color = colors.pop()
    size = marks[0].bbox[2] - marks[0].bbox[0]
    ms = [
        m
        for m in pf.markers(paths, color, (size, size), frame)
        if not (abs(m.x - marks[0].centre[0]) < 0.01 and abs(m.y - marks[0].centre[1]) < 0.01)
    ]
    ms.sort(key=lambda m: m.x)
    return 10 ** ax([m.x for m in ms]), ay([m.y for m in ms])


# --------------------------------------------------------------------------- records


def meta(**kw) -> RecordMeta:
    conditions = {
        "analysis_details": (
            "LHAASO-WCDA design simulation; the Science Book does not describe the "
            "simulation, the event selection or the PMT configuration of this figure"
        ),
    }
    conditions.update(kw.pop("conditions", {}))
    return RecordMeta(
        schema_version=SCHEMA_VERSION,
        instrument="lhaaso",
        configuration="wcda",
        analysis="lhaaso-design-mc",
        data_kind="monte_carlo",
        energy_type="true",
        conditions=conditions,
        **kw,
    )


def dropped(n_out: int, n_dup: int) -> str:
    out = f" {n_out} markers outside the frame dropped." if n_out else ""
    if n_dup:
        out += f" {n_dup + 1} markers are drawn on the same spot (the lowest energy): kept once."
    return out


ENERGY_NOTE = "The caption says the quantities vary 'with primary energy', hence true energy. "


def extract(out: Path = HERE, cache_dir: Path | None = None) -> None:
    """Download the source into ``cache_dir`` and write every record into ``out``."""
    pdf = load_pdf(cache_dir)
    fig = read_figure(pf.page_content(pdf, PAGE))
    fig["fig6"] = read_fig6(pdf)
    check(fig)
    curves = fig["curves"]

    for text in LEGEND_AEFF:
        e, a, n_out, n_dup = curves[("effective_area", text)]
        lo, hi = ZENITH[text]
        zd = f"zd{int(lo.split()[0]):02d}-{int(hi.split()[0]):02d}"
        write_record(
            out / f"effective_area_{zd}.ecsv",
            {
                "energy": pf.round_sig(e, DIGITS) * u.GeV,
                "value": pf.round_sig(a, DIGITS) * u.m**2,
            },
            meta(
                label=f"LHAASO-WCDA gamma-ray effective area, zenith {lo} to {hi} (design MC)",
                quantity="effective_area",
                definition="other",
                conditions={"zenith_range": (lo, hi)},
                provenance={
                    "method": "vector_figure",
                    "location": LOCATION,
                    "original_column": f"Effective Area [ m^2 ] vs log(E/GeV), upper left; "
                    f"legend {text}",
                },
                notes=(
                    ENERGY_NOTE
                    + "The figure plots log10(E/GeV); energy is 10^x GeV. The source does "
                    "not say which cuts the effective area includes (definition 'other'). "
                    "Error bars are drawn only where they are larger than the marker: not "
                    "extracted. The zenith range is the legend's, with the upper edge "
                    "excluded. Chapter 3 Fig. 6 (WCDA effective area for events with "
                    "N_fit >= 10, same zenith ranges and energies) draws its 0-15 deg curve "
                    f"{fig['fig6_ratio'][0]:.2f}-{fig['fig6_ratio'][1]:.2f} times the 0-15 "
                    "deg curve of Fig. 26 at every point; the book does not explain the "
                    "difference (the other zenith ranges were not compared). Chapter 3 "
                    "also quotes 'about 30,000 m2 at 1 TeV' for the effective area after "
                    "its gamma/hadron selection with 8 inch PMTs; the 0-15 deg curve is "
                    f"{fig['at_1tev_over_text']:.1f} times that at 1 TeV." + dropped(n_out, n_dup)
                ),
            ),
        )

    e, r, n_out, n_dup = curves[("energy_resolution", "Gamma")]
    write_record(
        out / "energy_resolution.ecsv",
        {"energy": pf.round_sig(e, DIGITS) * u.TeV, "value": pf.round_sig(r, DIGITS) * u.one},
        meta(
            label="LHAASO-WCDA gamma-ray energy resolution (design MC)",
            quantity="energy_resolution",
            definition="other",
            provenance={
                "method": "vector_figure",
                "location": LOCATION,
                "original_column": "ΔE/E vs E [ TeV ], upper right; legend Gamma",
            },
            notes=(
                ENERGY_NOTE
                + "Plotted as ΔE/E; the source does not define it (definition 'other'). "
                "Zenith range not given. The proton curve of the same panel is not "
                "extracted (not a gamma-ray performance)." + dropped(n_out, n_dup)
            ),
        ),
    )

    e, r, n_out, n_dup = curves[("angular_resolution", None)]
    write_record(
        out / "angular_resolution.ecsv",
        {"energy": pf.round_sig(e, DIGITS) * u.TeV, "value": pf.round_sig(r, DIGITS) * u.deg},
        meta(
            label="LHAASO-WCDA gamma-ray angular resolution (design MC)",
            quantity="angular_resolution",
            definition="other",
            provenance={
                "method": "vector_figure",
                "location": LOCATION,
                "original_column": "Δα [ degree ] vs E = E_median [ TeV ], lower left",
            },
            notes=(
                ENERGY_NOTE + "The x axis reads 'E = E_median': each point is placed at a median "
                "energy, of a bin the source does not describe. Plotted as Δα; the source "
                "does not define it (definition 'other'). Zenith range not given. The "
                "markers are joined by a line in the figure." + dropped(n_out, n_dup)
            ),
        ),
    )


if __name__ == "__main__":
    extract()
