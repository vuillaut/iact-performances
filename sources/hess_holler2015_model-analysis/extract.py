"""Extract the performance figures of Holler et al. 2015 (arXiv:1509.02896).

Photon reconstruction for H.E.S.S. using a semi-analytical shower model, ICRC
2015 proceedings (PoS(ICRC2015)980): the H.E.S.S. II "model analysis" in its
Mono, Stereo and Combined modes, with H.E.S.S. I (CT1-4 Stereo) for comparison.
There are no tables of performance values. The two performance figures are
ROOT graphs drawn as smooth curves (option "C", no markers):

- Figure 4, effective area versus true energy (``Aeff_Model_Modes_Final.pdf``,
  written by ROOT's TPDF);
- Figure 5, differential sensitivity versus reconstructed energy
  (``Sens_Model_Modes_wCT14_Final.pdf``, the same kind of ROOT figure
  re-exported by macOS Quartz from a slide).

The data points are the knots of the smooth curves, read with
``iact_perf.extract.rootsmooth``. Which polyline vertices are knots is
decided by a rule (``shared_knots``: the curves of a figure share their
energies) and tested on every extraction:

- ``verify``: ROOT's smoothing and clipping, run again on the knots and the
  hidden knots of ``CERTIFICATES`` (points outside the frame, not published
  values), redraw every run of the file, vertex by vertex;
- ``check_knots``: no knot set that differs by one vertex reproduces the file,
  even after refitting the hidden knots.

Other checks run on every extraction:

- the legend texts are the four expected series, matched by line style;
- the dashed "10% Crab" and "1% Crab" lines of Figure 5 are 0.1 and 0.01 times
  the MAGIC log-parabola the caption cites (Aleksic et al. 2015, its Table
  "tab:fit", read from its LaTeX source): this checks both axes of Figure 5
  with a curve the calibration did not use;
- the knots of Figure 4 fall on round energies (0.08, 0.125, 0.2, ... TeV),
  which the x calibration did not use;
- statements of the text: in Figure 4, CT1-4 Stereo, CT1-5 Stereo and CT1-5
  Combined are almost identical above 300 GeV and diverge below, Combined
  reaches the lowest energies of Mono and the area of Stereo at high
  energies; in Figure 5, Combined is everywhere at least as good as Mono and
  less sensitive than Stereo at medium and high energies.

    python sources/hess_holler2015_model-analysis/extract.py
"""

from __future__ import annotations

import re
from pathlib import Path

import astropy.units as u
import numpy as np

from iact_perf.extract import latex
from iact_perf.extract.arxiv import get_tex, read_file
from iact_perf.extract.rootsmooth import (
    Certificate,
    SmoothFigure,
    check_knots,
    checkable_vertices,
    round_sig,
    shared_knots,
    verify,
)
from iact_perf.records import write_record
from iact_perf.schema import SCHEMA_VERSION, RecordMeta

ARXIV = "1509.02896"
#: Aleksic et al. 2015, JHEAp 5-6, 30: the Crab spectrum of the reference lines
MAGIC_CRAB_ARXIV = "1406.6892"
HERE = Path(__file__).parent

#: Largest distance (pt) between a redrawn vertex and the file's. The Quartz
#: export keeps 4 decimals and TPDF 3; the worst curve is redrawn to 0.024 pt.
TOLERANCE = 0.03

#: The four series, by legend text. ``column`` is the column of Table 1 (tab_cuts).
SERIES: dict[str, dict] = {
    "CT5 Mono": {"tag": "mono", "configuration": "hess2_mono", "column": "Mono",
                 "mode": "Mono mode (CT5 only)"},
    "CT1-5 Stereo": {"tag": "stereo", "configuration": "hess2_stereo", "column": "Stereo",
                     "mode": "Stereo mode (CT1-5)"},
    "CT1-5 Combined": {"tag": "combined", "configuration": "hess2_combined",
                       "column": "Combined", "mode": "Combined mode (CT1-5)"},
    "CT1-4 Stereo": {"tag": "hess1-stereo", "configuration": "hess1_stereo", "column": None,
                     "mode": "CT1-4 Stereo (H.E.S.S. I)"},
}  # fmt: skip

ANALYSIS_DETAILS = (
    "Model analysis (de Naurois & Rolland 2009) adapted to H.E.S.S. II: pixel-wise "
    "log-likelihood fit of the camera images to a semi-analytical shower model "
    "(Levenberg-Marquardt), giving the direction, energy, depth of first interaction "
    "and impact distance with event-wise uncertainties; gamma/hadron separation with "
    "the Shower Goodness, NSB rejection with the NSB Goodness. Stereoscopic events "
    "with CT5 are reconstructed both mono and stereo; the Combined mode keeps, for "
    "each event, the reconstruction with the smaller direction uncertainty Delta Dir."
)

#: Hidden knots (outside the frame) and segment ranges with which ROOT redraws each
#: curve, in pad coordinates (log10 E/TeV, log10 value). They are the parameters of
#: the check, not published values; found with rootsmooth.refine.
CERTIFICATES: dict[str, dict[str, Certificate]] = {
    "effective_area": {
        "CT5 Mono": Certificate(
            before=((-1.3010450847656747, 1.5095289324852659),),
            after=((0.698969, 4.2724705759005595),),
            ranges=(-1.3010450847656747, 1.4743256357000432, 1.5092322659921413,
                    4.672844963532211),
        ),
        "CT1-5 Stereo": Certificate(
            before=((-1.0186266211734363, 2.924317059772705),),
            after=((0.698969, 5.129565049387439),),
            ranges=(-1.0186266211734363, 1.9918098519692005, 2.9243066123405095,
                    5.916260731157379),
        ),
        "CT1-5 Combined": Certificate(
            before=((-1.3010344174163584, 1.660667721070705),),
            after=((0.698969, 5.199501101523255),),
            ranges=(-1.3010344174163584, 1.9018702230174456, 1.6606677210706806,
                    5.2079131109387555),
        ),
        "CT1-4 Stereo": Certificate(
            before=((-0.903094346312125, 2.4517308272265943),),
            after=((0.698969, 5.24135459781619),),
            ranges=(-0.903094346312125, 1.9016213171855663, 2.4517305685668624,
                    5.249160138827917),
        ),
    },
    "sensitivity": {
        "CT5 Mono": Certificate(
            before=(),
            after=((0.6999959294989202, -13.265123735925735),),
            ranges=(-1.1999983717995686, 1.3165275708717168, -14.65136234858548,
                    -8.416512561870544),
        ),
        "CT1-5 Stereo": Certificate(
            before=(),
            after=((0.6999959294989202, -13.782737768841418),
                   (0.8999959294989203, -13.67757989587233)),
            ranges=(-1.0000000000000002, 0.8999959295002815, -13.782737768841432,
                    -9.8135945400911),
        ),
        "CT1-5 Combined": Certificate(
            before=(),
            after=((0.6999959294989202, -13.786005524825356),),
            ranges=(-1.1999983717995686, 0.6999959294994845, -13.786039365731199,
                    -8.37796634210675),
        ),
        "CT1-4 Stereo": Certificate(
            before=(),
            after=((0.6999959294989202, -13.733281108317048),),
            ranges=(-0.8000000000000003, 0.6999959295012042, -13.73328110831706,
                    -10.178381365541227),
        ),
    },
}  # fmt: skip

FIGURES = {
    "effective_area": {
        "file": "Aeff_Model_Modes_Final.pdf",
        "location": "Figure 4 (Aeff, file Aeff_Model_Modes_Final.pdf)",
        "x_title": "True Energy [TeV]",
        "y_title": "Effective Area [m2]",
        "unit": u.m**2,
    },
    "sensitivity": {
        "file": "Sens_Model_Modes_wCT14_Final.pdf",
        "location": "Figure 5 (Diff_Sens, file Sens_Model_Modes_wCT14_Final.pdf)",
        "x_title": "Erec [TeV]",
        "y_title": "dN/dE [1/(cm2 s TeV)]",
        "unit": u.Unit("cm-2 s-1 TeV-1"),
    },
}


# --------------------------------------------------------------------------- inputs


def _tex_text(cell: str) -> str:
    """A cell of Table 1 in plain words."""
    s = cell.replace("$", "")
    s = s.replace(r"\mathrm{SG}", "SG").replace(r"\mathrm{NSB}", "NSB")
    s = re.sub(r"G_\{(\w+)\}", r"G_\1", s)
    s = s.replace(r"\Delta Dir", "Delta Dir").replace(r"\vartheta^{2}", "theta^2")
    s = s.replace(r"(\mathrm{deg}^2)", "(deg^2)").replace(r"^{\circ}", " deg")
    s = s.replace(r"\,", " ").replace("  ", " ")
    if "\\" in s or "{" in s:
        raise ValueError(f"cell {cell!r} not converted to plain text: {s!r}")
    return s.strip()


def read_cuts(tex: str) -> dict[str, str]:
    """Table 1 (tab_cuts): the Standard cuts of each mode, as text."""
    rows = []
    for r in latex.split_rows(latex.find_table(tex, "tab_cuts")):
        cells = [re.sub(r"\\(top|mid|bottom)rule", "", c).strip() for c in r]
        if any(cells):
            rows.append(cells)
    header = rows[0]
    if header[1:] != ["Mono", "Stereo", "Combined"]:
        raise ValueError(f"unexpected header of tab_cuts: {header}")
    if len(rows) != 6:
        raise ValueError(f"tab_cuts has {len(rows) - 1} cut rows, expected 5")
    out = {}
    for j, mode in enumerate(header[1:], start=1):
        parts = [f"{_tex_text(r[0])} {_tex_text(r[j])}" for r in rows[1:]]
        out[mode] = f"Table 1 (tab_cuts), Standard cuts, {mode}: " + ", ".join(parts)
    return out


def magic_crab(cache_dir: Path | None) -> tuple[float, float, float]:
    """(f0 in TeV-1 cm-2 s-1, alpha, beta) of the MAGIC log-parabola, Table tab:fit."""
    tex = get_tex(MAGIC_CRAB_ARXIV, "crabnebula.tex", cache_dir)
    rows = {r[0].strip(): r for r in latex.split_rows(latex.find_table(tex, "tab:fit"))}
    if rows["{\\bf Parameter}"][2].strip() != "{\\bf Log-parabola}":
        raise ValueError("tab:fit: the third column is not the log-parabola")
    f0 = rows["$f_0$ (TeV$^{-1}$ cm$^{-2}$ s$^{-1}$)"][2]
    m = re.fullmatch(r"\$\(\s*(.*?)\s*\)\$\s*\$10\^\{(-?\d+)\}\$", f0.strip())
    if m is None:
        raise ValueError(f"tab:fit: cannot read f0 {f0!r}")
    f0 = latex.parse_cell(m.group(1)).value * 10 ** int(m.group(2))
    alpha = latex.parse_cell(rows["index $\\alpha$"][2]).value
    beta = latex.parse_cell(rows["curvature $\\beta$"][2]).value
    return f0, alpha, beta


# --------------------------------------------------------------------------- figures


def read_figure(name: str, cache_dir: Path | None):
    """The figure, its curves by legend text (device runs), and their knots."""
    spec = FIGURES[name]
    fig = SmoothFigure(read_file(ARXIV, spec["file"], cache_dir))
    if (fig.x_title, fig.y_title) != (spec["x_title"], spec["y_title"]):
        raise ValueError(f"{spec['file']}: axis titles {fig.x_title!r}, {fig.y_title!r}")
    legend = fig.legend()
    if sorted(t for _, t in legend) != sorted(SERIES):
        raise ValueError(f"{spec['file']}: legend {legend}")
    runs = {text: fig.curve_runs(style) for style, text in legend}
    knots = shared_knots(runs)
    return fig, runs, knots


#: A knot set that differs by one vertex must miss the file by more than this (pt).
REJECT = 0.1


def check_redraw(name: str, fig: SmoothFigure, runs, knots, check_neighbours: bool = True):
    """Every curve is redrawn by ROOT from its knots; no neighbouring knot set is.

    Returns {series: (energy, value)} and {series: KnotCheck}.
    """
    out, checks = {}, {}
    for series, r in runs.items():
        pad = fig.to_pad(np.array(r[-1]))
        kidx = knots[series]
        k = [tuple(pad[i]) for i in kidx]
        cert = CERTIFICATES[name][series]
        verify(k, cert, r, fig.pad_frame, fig.to_device, tol=TOLERANCE)
        if check_neighbours:
            # the arcs next to a hidden knot cannot tell a knot from a sample point
            checks[series] = check_knots(kidx, pad, cert, r, fig.pad_frame, fig.to_device,
                                         candidates=checkable_vertices(kidx, cert),
                                         reject=REJECT)  # fmt: skip
        out[series] = (10 ** np.array([p[0] for p in k]), 10 ** np.array([p[1] for p in k]))
    return out, checks


def check_crab_lines(fig: SmoothFigure, crab: tuple[float, float, float]) -> None:
    """The dashed thin lines of Figure 5 are 10 % and 1 % of the MAGIC log-parabola."""
    f0, alpha, beta = crab
    lines = [s for s in fig.strokes if s.dashed and s.color == (0.0, 0.0, 0.0) and s.width < 1
             and len(s.pts) > 10]  # fmt: skip
    if not lines:
        raise ValueError("no Crab reference line in Figure 5")
    labels = sorted(t.text.strip() for t in fig.texts if "Crab" in t.text)
    if labels != ["1% Crab", "10% Crab"]:
        raise ValueError(f"Crab line labels {labels}")
    found = set()
    x0, y0, x1, y1 = fig.frame
    for s in lines:
        # a vertex on the frame edge is where ROOT clipped the line, not a point of it
        pts = [q for q in s.pts if min(abs(q[0] - x0), abs(q[0] - x1), abs(q[1] - y0),
                                       abs(q[1] - y1)) > 0.01]  # fmt: skip
        if len(pts) < len(s.pts) - 1:
            raise ValueError("Crab line with more than one vertex on the frame edge")
        p = fig.to_pad(np.array(pts))
        e = 10 ** p[:, 0]
        # the paper writes log; MAGIC uses log10 (the ln form fails this check)
        model = f0 * e ** (-alpha + beta * np.log10(e))
        ratio = 10 ** p[:, 1] / model
        level = round(float(np.log10(np.median(ratio))))
        if level not in (-1, -2) or np.max(np.abs(np.log10(ratio) - level)) > 2e-4:
            raise ValueError(f"Crab line is not 10 % or 1 % of the MAGIC spectrum: {ratio}")
        found.add(level)
    if found != {-1, -2}:
        raise ValueError(f"Crab lines found at levels {found}")


def check_round_energies(curves) -> None:
    """The knots of Figure 4 are at round energies (H.E.S.S. simulation grid)."""
    for series, (e, _) in curves.items():
        rounded = round_sig(e, 3)
        if np.max(np.abs(e / rounded - 1)) > 1e-4:
            raise ValueError(f"{series}: knot energies {e} are not round numbers")


def _on(curves, series, e_grid):
    e, v = curves[series]
    return np.interp(np.log10(e_grid), np.log10(e), np.log10(v))


def check_text(aeff, sens) -> None:
    """Statements of the Performance section."""
    hess1, stereo, combined, mono = (aeff[s] for s in ("CT1-4 Stereo", "CT1-5 Stereo",
                                                       "CT1-5 Combined", "CT5 Mono"))  # fmt: skip
    # "Whilst being almost identical at E >~ 300 GeV, the curves of CT1-4 Stereo,
    # CT1-5 Stereo, and CT1-5 Combined diverge below." They differ by at most 20 %
    # from 500 GeV to 3 TeV (27 % at 300 GeV) and by a factor 2.7 at 200 GeV.
    three = ("CT1-4 Stereo", "CT1-5 Stereo", "CT1-5 Combined")
    high = hess1[0][hess1[0] > 0.45]
    spread_high = np.max(np.ptp(np.array([_on(aeff, s, high) for s in three]), axis=0))
    if len(high) < 4 or spread_high > np.log10(1.2):
        raise ValueError(f"effective areas above 450 GeV differ by {10**spread_high:.2f}x")
    spread_low = np.ptp([_on(aeff, s, np.array([0.2]))[0] for s in three])
    if spread_low < np.log10(2.0):
        raise ValueError(f"effective areas at 200 GeV differ by only {10**spread_low:.2f}x")
    # "the Combined mode joins the low energy threshold of the Mono analysis with the
    # high detection area of the Stereo mode at higher energies"
    if combined[0][0] > mono[0][0] or stereo[0][0] <= mono[0][0]:
        raise ValueError("Combined does not start at the lowest energy of Mono")
    if not np.all(combined[1] >= 10 ** _on(aeff, "CT5 Mono", combined[0]) * (1 - 1e-3)):
        raise ValueError("Combined effective area below Mono")
    # "the Combined mode always performs at least as good as the Mono one": true at
    # every point of the 5-per-decade grid; NOT at the first point of the curves
    # (63 GeV, 0.1 decade below the grid), where Combined is 9 % above Mono.
    e, v = sens["CT1-5 Combined"]
    em, vm = sens["CT5 Mono"]
    if not np.allclose(np.log10(e), np.log10(em), atol=1e-4):
        raise ValueError("Combined and Mono sensitivities are not at the same energies")
    on_grid = np.abs((np.log10(e) + 1.1) / 0.2 - np.round((np.log10(e) + 1.1) / 0.2)) < 1e-3
    if on_grid.sum() != len(e) - 1 or on_grid[0]:
        raise ValueError("the sensitivity curves do not start 0.1 decade below the grid")
    if not np.all(v[on_grid] <= vm[on_grid] * (1 + 1e-3)):
        raise ValueError("Combined sensitivity worse than Mono on the energy grid")
    if not 1.05 < v[0] / vm[0] < 1.15:
        raise ValueError(f"first point: Combined / Mono = {v[0] / vm[0]:.3f}, the notes say 1.09")
    # "At medium and high energies it is however currently not as sensitive as the Stereo mode"
    es, vs = sens["CT1-5 Stereo"]
    mid_high = es[es >= 0.5]
    if not np.all(
        10 ** _on(sens, "CT1-5 Stereo", mid_high) < 10 ** _on(sens, "CT1-5 Combined", mid_high)
    ):
        raise ValueError("Stereo not more sensitive than Combined above 500 GeV")


# --------------------------------------------------------------------------- records


def meta(name: str, series: str, cuts: dict[str, str]) -> RecordMeta:
    spec, s = FIGURES[name], SERIES[series]
    common = {
        "schema_version": SCHEMA_VERSION,
        "instrument": "hess",
        "configuration": s["configuration"],
        "analysis": "model-analysis",
        "provenance": {
            "method": "vector_figure",
            "location": spec["location"],
            "original_column": f"{spec['y_title']}; curve '{series}' of the legend",
        },
    }
    cut_text = cuts[s["column"]] if s["column"] else "unknown"
    if name == "effective_area":
        return RecordMeta(
            **common,
            label=f"H.E.S.S. model analysis, {s['mode']}: effective area after cuts, 18 deg zenith",
            quantity="effective_area",
            definition="other",
            energy_type="true",
            data_kind="monte_carlo",
            conditions={
                "zenith_range": ("18 deg", "18 deg"),
                "azimuth": "180 deg (southward pointing)",
                "offset": "0.5 deg",
                "moon": "unknown",
                "analysis_details": ANALYSIS_DETAILS,
                "cuts": cut_text,
            },
            notes=(
                "Effective area after the selection cuts (caption) of the Standard cuts "
                "of each mode; the paper does not say whether the theta^2 cut of Table 1 "
                "is applied, hence the definition 'other'. Points of a smooth ROOT curve "
                "(the knots of its polyline), see source.yaml."
            ),
        )
    return RecordMeta(
        **common,
        label=f"H.E.S.S. model analysis, {s['mode']}: differential sensitivity, 50 h, 18 deg zenith",
        quantity="sensitivity",
        energy_integration="differential",
        energy_type="reconstructed",
        data_kind="mixed",
        observation_time="50 h",
        sensitivity_criteria={
            "significance": 5.0,
            "significance_formula": "excess_over_sqrt_background",
            "min_excess": 10.0,
            "min_signal_to_background": 0.05,
            "bins_per_decade": 5.0,
        },
        conditions={
            "zenith_range": ("18 deg", "18 deg"),
            "azimuth": "180 deg (southward pointing)",
            "offset": "0.5 deg",
            "moon": "unknown",
            "analysis_details": ANALYSIS_DETAILS
            + (
                " Gamma rays from simulations (point source); background events from "
                "observations at zenith angles between 12 and 22 deg."
            ),
            "cuts": cut_text,
        },
        notes=(
            "Minimum flux dN/dE for a 5 sigma detection (N_gamma / sqrt(N_bkg)) in 50 h "
            "in each bin of reconstructed energy, as plotted (1/(cm2 s TeV) at the "
            "energy of the point). Points of a smooth ROOT curve (the knots of its "
            "polyline), see source.yaml."
        ),
    )


def extract(out: Path = HERE, cache_dir: Path | None = None, check_neighbours: bool = True) -> None:
    """Download the arXiv sources into ``cache_dir`` and write every record into ``out``."""
    cuts = read_cuts(get_tex(ARXIV, "model_proceeding.tex", cache_dir))
    data = {}
    for name in FIGURES:
        fig, runs, knots = read_figure(name, cache_dir)
        data[name], _ = check_redraw(name, fig, runs, knots, check_neighbours)
        if name == "sensitivity":
            check_crab_lines(fig, magic_crab(cache_dir))
    check_round_energies(data["effective_area"])
    check_text(data["effective_area"], data["sensitivity"])

    for name, curves in data.items():
        for series, (energy, value) in curves.items():
            stem = (
                "effective_area_zd18" if name == "effective_area"
                else "sensitivity_differential_zd18_50h"
            )  # fmt: skip
            write_record(
                out / f"{stem}_{SERIES[series]['tag']}_model-analysis.ecsv",
                {
                    "energy": round_sig(energy, 4) * u.TeV,
                    "value": round_sig(value, 4) * FIGURES[name]["unit"],
                },
                meta(name, series, cuts),
            )


if __name__ == "__main__":
    extract()
