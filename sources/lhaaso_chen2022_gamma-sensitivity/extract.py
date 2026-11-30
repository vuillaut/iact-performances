"""Extract the records of lhaaso_chen2022_gamma-sensitivity.

    python sources/lhaaso_chen2022_gamma-sensitivity/extract.py

Figure 1 of Chapter 2 of the LHAASO Science Book (Chen et al. 2022), read from
the arXiv PDF of the book (1905.02773v4, page 44): the differential
sensitivity of LHAASO in one year, drawn as polylines without markers. The
figure is drawn into the page (CMYK colours); its tick labels and curve labels
are text. The same figure is Fig. 10 of Chapter 3 (page 82), drawn again at
another scale and in RGB: it is read too, and the curves must agree.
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
PAGE = 44  # Chapter 2, Fig. 1
COPY_PAGE = 82  # Chapter 3, Fig. 10: the same figure
LOCATION = "Chapter 2, Fig. 1 (arXiv:1905.02773v4, page 44)"
#: Ticks of the original plot are off their grid by up to 0.06 pt: 0.002 dex on
#: these axes (26-37 pt per decade), so 3 significant digits.
DIGITS = 3
TICK_TOL = 0.07  # pt
ERG_PER_TEV = (1 * u.TeV).to_value(u.erg)


def load_pdf(cache_dir: Path | None) -> bytes:
    pdf = arxiv.read_file(ARXIV, "main.pdf", cache_dir)
    for page, needed in ((PAGE, "LHAASO sensitivity to gamma-rays"), (COPY_PAGE, "Fig. 10.")):
        text = " ".join(t.text for t in pf.page_texts(pdf, page))
        if needed not in text:
            raise ValueError(f"page {page} of the arXiv PDF does not contain {needed!r}")
    return pdf


def read_figure(pdf: bytes, page: int, skip_xobjects: bool = False) -> dict:
    """Calibrated LHAASO curves of the figure on ``page``: {'solid': ..., 'dashed': ...},
    each (energy GeV, E^2 dN/dE erg cm-2 s-1, vertices dropped on the frame edge)."""
    paths, marks = pf.read_page(pf.page_content(pdf, page), skip_xobjects)
    texts = pf.page_texts(pdf, page)

    # the frame: the smallest stroked rectangle larger than 100 pt
    rects = [
        p for p in paths
        if p.stroked and len(p.subpaths) == 1 and len(p.points) == 5
        and p.bbox[2] - p.bbox[0] > 100
    ]  # fmt: skip
    if not rects:
        raise ValueError(f"page {page}: no frame")
    frame_path = min(rects, key=lambda p: p.bbox[2] - p.bbox[0])
    frame, black = frame_path.bbox, frame_path.color
    x0, y0, x1, y1 = frame

    tx = pf.frame_ticks(paths, frame, "bottom", black)
    ty = pf.frame_ticks(paths, frame, "left", black)
    lx = pf.power_labels(texts, (x0 - 6, y0 - 12, x1 + 6, y0 - 2))
    ly = pf.power_labels(texts, (x0 - 16, y0 - 4, x0 - 1, y1 + 2))
    if [v for _, _, v in sorted(lx)] != [10.0**k for k in range(1, 7)]:
        raise ValueError(f"page {page}: x labels {sorted(v for _, _, v in lx)}")
    if [v for _, _, v in sorted(ly, key=lambda t: t[1])] != [10.0**k for k in range(-14, -8)]:
        raise ValueError(f"page {page}: y labels {sorted(v for _, _, v in ly)}")
    ax = pf.fit_axis(pf.label_ticks([(x, v) for x, _, v in lx], tx, 1.5, True), True, TICK_TOL)
    ay = pf.fit_axis(pf.label_ticks([(y, v) for _, y, v in ly], ty, 1.5, True), True, TICK_TOL)
    pf.check_ticks(ax, tx, tol=TICK_TOL)
    pf.check_ticks(ay, ty, tol=TICK_TOL)

    # identify the curves by their labels: "LHAASO", "20” PMT" and "8” PMT" are
    # written in the colour of the two LHAASO curves (solid and dashed)
    def label(text: str) -> pf.Text:
        found = [t for t in texts if t.text.replace(" ", "") == text.replace(" ", "")]
        if len(found) != 1:
            raise ValueError(f"page {page}: label {text!r} found {len(found)} times")
        return found[0]

    red = pf.text_color(label("LHAASO"), marks)
    for t in ("20” PMT", "8” PMT"):
        if pf.text_color(label(t), marks) != red:
            raise ValueError(f"page {page}: {t!r} is not in the LHAASO colour")
    curves = [p for p in paths if p.stroked and p.color == red and len(p.points) > 5]
    if sorted(p.dashed for p in curves) != [False, True]:
        raise ValueError(f"page {page}: expected one solid and one dashed LHAASO curve")
    by_style = {("dashed" if p.dashed else "solid"): p for p in curves}

    # each PMT label lies at the start of its curve (Fig. 10 caption of Chapter 3:
    # 8 inch dashed, 20 inch solid)
    def distance(t: pf.Text, p: pf.Path) -> float:
        return min(np.hypot(x - t.x, y - t.y) for x, y in p.points)

    for text, style in (("20” PMT", "solid"), ("8” PMT", "dashed")):
        t = label(text)
        if min(by_style, key=lambda s: distance(t, by_style[s])) != style:
            raise ValueError(f"page {page}: {text!r} is not next to the {style} curve")

    out = {}
    for style, p in by_style.items():
        if len(p.subpaths) != 1:
            raise ValueError(f"page {page}: {style} curve in {len(p.subpaths)} pieces")
        pts = np.array(p.subpaths[0])
        on_edge = (
            (np.abs(pts[:, 0] - x0) < 0.05) | (np.abs(pts[:, 0] - x1) < 0.05)
            | (np.abs(pts[:, 1] - y0) < 0.05) | (np.abs(pts[:, 1] - y1) < 0.05)
        )  # fmt: skip
        outside = (
            (pts[:, 0] < x0 - 0.05) | (pts[:, 0] > x1 + 0.05)
            | (pts[:, 1] < y0 - 0.05) | (pts[:, 1] > y1 + 0.05)
        )  # fmt: skip
        if outside.any():
            raise ValueError(f"page {page}: {style} curve has vertices outside the frame")
        if np.any(np.diff(pts[:, 0]) <= 0):
            raise ValueError(f"page {page}: {style} curve is not ordered in energy")
        keep = ~on_edge
        out[style] = (ax(pts[keep, 0]), ay(pts[keep, 1]), int(on_edge.sum()))
    return out


def check(main: dict, copy: dict) -> None:
    # the same curves, drawn again in Chapter 3 Fig. 10
    for style in ("solid", "dashed"):
        e1, v1, _ = main[style]
        e2, v2, _ = copy[style]
        if len(e1) != len(e2):
            raise ValueError(f"{style}: {len(e1)} vertices in Fig. 1, {len(e2)} in Fig. 10")
        worst = max(np.max(np.abs(np.log10(e2 / e1))), np.max(np.abs(np.log10(v2 / v1))))
        if worst > 0.002:
            raise ValueError(f"{style}: Fig. 1 and Fig. 10 differ by {worst:.4f} dex")
    # text (Chapter 2 Sec. 1.1): "The minimum observable flux at 100 TeV is ~3e-18
    # photons s-1 cm-2 TeV-1" and "At 1 PeV the minimum flux is ~1e-19".
    e, v, _ = main["solid"]
    e_tev = e / 1000.0
    dnde = v / ERG_PER_TEV / e_tev**2  # cm-2 s-1 TeV-1, at the vertices
    at100 = 10 ** np.interp(2.0, np.log10(e_tev), np.log10(dnde))
    if not 2e-18 < at100 < 4.5e-18:
        raise ValueError(f"dN/dE at 100 TeV = {at100:.3g}, text says ~3e-18")
    last = np.argmax(e_tev)  # the last vertex inside the frame, at 1.01 PeV
    if not (0.9e3 < e_tev[last] < 1.1e3 and 0.5e-19 < dnde[last] < 2e-19):
        raise ValueError(f"dN/dE {dnde[last]:.3g} at {e_tev[last]:.4g} TeV, text says ~1e-19")


CRITERIA = {
    "significance": 5.0,
    "significance_formula": "unknown",
    "min_excess": 10.0,
    "min_signal_to_background": "unknown",
    "bins_per_decade": 4.0,
}


def meta(**kw) -> RecordMeta:
    return RecordMeta(
        schema_version=SCHEMA_VERSION,
        quantity="sensitivity",
        energy_integration="differential",
        energy_type="unknown",
        instrument="lhaaso",
        analysis="lhaaso-design-mc",
        data_kind="monte_carlo",
        observation_time="1 yr",
        sensitivity_criteria=CRITERIA,
        conditions={
            "analysis_details": (
                "One curve combining the WCDA sensitivity (about 0.3-10 TeV) and the KM2A "
                "sensitivity (above 10 TeV), for a Crab-like point source; the KM2A part "
                "refers to Cui et al. 2014 (Astropart. Phys. 54, 86)"
            ),
        },
        **kw,
    )


CRITERIA_NOTE = (
    "Criteria from the text of the same section: each energy decade divided into 4 "
    "bins, 5 standard deviations per bin and at least 10 events; in the background "
    "free regime (above about 150 TeV) only the 10 events. The text gives them in the "
    "paragraph on the KM2A background rejection; it does not say whether the WCDA "
    "part uses the same. The curve is a polyline whose vertices are not on a 4 per "
    "decade grid. Zenith range not given (the efficiency study of Fig. 2 uses Crab "
    "transits at 8-45 deg zenith). "
)


def extract(out: Path = HERE, cache_dir: Path | None = None) -> None:
    """Download the source into ``cache_dir`` and write every record into ``out``."""
    pdf = load_pdf(cache_dir)
    main = read_figure(pdf, PAGE)
    copy = read_figure(pdf, COPY_PAGE, skip_xobjects=True)  # its only XObject is Fig. 11 (JPEG)
    check(main, copy)

    for style, config, pmt, original in (
        ("solid", "wcda-km2a_20inch-pmt", "20 inch", "solid red line labelled 'LHAASO' and '20” PMT'"),
        ("dashed", "wcda-km2a_8inch-pmt", "8 inch", "dashed red line labelled '8” PMT'"),
    ):  # fmt: skip
        e, v, n_edge = main[style]
        edge_note = (
            f"The last vertex lies on the right edge of the frame, where the line is "
            f"clipped: not a data point, dropped ({n_edge})."
            if n_edge
            else ""
        )
        write_record(
            out / f"sensitivity_differential_1yr_{config.split('_')[1]}.ecsv",
            {
                "energy": pf.round_sig(e, DIGITS) * u.GeV,
                "value": pf.round_sig(v, DIGITS) * u.Unit("erg cm-2 s-1"),
            },
            meta(
                label=(
                    f"LHAASO (WCDA + KM2A) differential sensitivity in 1 yr, {pmt} PMTs in "
                    "WCDA (design MC)"
                ),
                configuration=config,
                provenance={
                    "method": "vector_figure",
                    "location": LOCATION,
                    "original_column": f"E^2 dN/dE (erg cm-2 s-1) vs E (GeV); {original}",
                },
                notes=(
                    "Plotted as E^2 dN/dE in erg cm-2 s-1 at the vertices of a line "
                    "without markers. Chapter 3 Fig. 10 shows the same figure and says "
                    "the dashed line is the 8 inch PMT configuration of WCDA and the solid "
                    "line the 20 inch one, below 300 GeV. " + CRITERIA_NOTE + edge_note
                ).strip(),
            ),
        )


if __name__ == "__main__":
    extract()
