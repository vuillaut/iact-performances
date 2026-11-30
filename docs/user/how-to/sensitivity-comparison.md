# Draw the CTAO sensitivity comparison

CTAO publishes a figure that puts the 50 h differential sensitivity of its two
arrays next to other gamma-ray instruments
([image on ctao.org](https://www.ctao.org/wp-content/uploads/sensitivity_comparison_all_comparison_50h-2048x1119.png)).
This page rebuilds it from the database. It shows only the curves the
database holds, and each one comes with its own conditions. Read
[Compare results fairly](compare.md) before you draw conclusions from it.

![50 h differential sensitivity of CTAO North and South (Prod6 v1.0), ASTRI-MA, H.E.S.S. and MAGIC, drawn from the database](sensitivity_comparison_50h.png)

The website draws this figure when it is built, by running the code below on
the current records. In the repository the image is absent: run the code to
get it.

## Pick the curves

Each entry names a source, a record, a label and a plotting style. The CTAO
curves are the Prod6 v1.0 IRFs at 20° zenith in dark time, as in the CTAO
figure.

```python
import astropy.units as u
import matplotlib.pyplot as plt

import iact_perf

db = iact_perf.load()

CTAO = [
    (
        "ctao_prod6-v1.0_performance",
        "sensitivity_differential_north_zd20_dark_50h",
        "CTAO Northern Array",
        dict(color="black", marker="o"),
    ),
    (
        "ctao_prod6-v1.0_performance",
        "sensitivity_differential_south_zd20_dark_50h",
        "CTAO Southern Array",
        dict(color="#b5254c", marker="s"),
    ),
]
OTHERS = [
    (
        "astri-ma_lombardi2021_performance",
        "sensitivity_differential_zd20-on-axis_50h",
        "ASTRI-MA (50 h)",
        dict(color="black", ls=(0, (6, 2, 1, 2, 1, 2))),
    ),
    (
        "hess_holler2015_model-analysis",
        "sensitivity_differential_zd18_50h_hess1-stereo_model-analysis",
        "H.E.S.S. (50 h)",
        dict(color="#f5a142", ls=(0, (8, 3, 2, 3))),
    ),
    (
        "magic_aleksic2016_performance-upgrade",
        "sensitivity_differential_excess-over-sqrt-bkg_flux_zd00-30",
        "MAGIC (50 h)",
        dict(color="#3a7d44", ls="--"),
    ),
]
```

## Draw them

All curves go to E² dN/dE in erg cm⁻² s⁻¹ with `db.convert`. The CTAO curves
keep their published bins as horizontal bars, as in the CTAO figure. The
other curves join their points with lines.

```python
UNIT = "erg cm-2 s-1"

fig, ax = plt.subplots(figsize=(10, 5.5))

for slug, rid, label, style in CTAO:
    rec = db.get(slug, rid)
    t = db.convert(rec, UNIT)
    e = rec.energy.to_value(u.TeV)  # geometric bin centre: for plotting only
    lo, hi = t["energy_min"].to_value(u.TeV), t["energy_max"].to_value(u.TeV)
    ax.errorbar(e, t["value"].value, xerr=[e - lo, hi - e], ls="none", ms=5, label=label, **style)

for slug, rid, label, style in OTHERS:
    rec = db.get(slug, rid)
    t = db.convert(rec, UNIT)
    ax.plot(rec.energy.to_value(u.TeV), t["value"].value, lw=2.5, label=label, **style)

ax.set(
    xscale="log",
    yscale="log",
    xlim=(0.012, 300),
    ylim=(3e-14, 7e-11),
    xlabel="Reconstructed gamma-ray energy $E_R$ [TeV]",
    ylabel=r"$E^2 \times$ Flux Sensitivity [erg cm$^{-2}$ s$^{-1}$]",
)
ax.text(0.05, 0.05, "Differential flux sensitivity (50 h)", transform=ax.transAxes)
handles, labels = ax.get_legend_handles_labels()  # matplotlib lists lines first
n = len(CTAO)
ax.legend(handles[-n:] + handles[:-n], labels[-n:] + labels[:-n], loc="upper right", frameon=False)
fig.tight_layout()
fig.savefig("sensitivity_comparison_50h.png", dpi=150)
```

## What differs from the CTAO figure

The database holds published values only, and it does not yet cover every
instrument of the CTAO figure.

- **Not in the database**: Fermi-LAT (10 years, two sky positions), HAWC
  (5 years), LHAASO (1 year) and LACT (50 h, 32 telescopes). Add a source for
  each to complete the figure.
- **H.E.S.S.**: the CTAO performance page describes its curve as
  "preliminary sensitivity curves for H.E.S.S.-I (stereo reconstruction),
  based on/adapted from Holler et al. 2015". Here it is the published
  H.E.S.S. I (CT1-4 stereo) curve of that paper, model analysis at 18°
  zenith. Since CTAO adapted it, the two may not match exactly. The same
  source has H.E.S.S. II mono, stereo and combined curves: swap the record
  id to show them.
- **MAGIC** is not in the CTAO figure. It is added here because the database
  has its 50 h curve in absolute flux (Aleksić et al. 2016, Crab data at
  0–30° zenith).
- **VERITAS** (Park et al. 2015) and **LST-1** (Abe et al. 2023) give their
  sensitivities in units of the Crab flux they observed, with no Crab model.
  `db.convert` refuses to turn them into a flux, so they cannot go on this
  figure (see [Convert Crab units](crab-units.md)).

The curves also differ in how they were made: Monte Carlo (CTAO, ASTRI-MA),
Monte Carlo with background from real data (H.E.S.S.) or Crab observations
(MAGIC), at different zenith angles, with different sensitivity criteria.
Print what differs with the helper of [Compare results fairly](compare.md):

```python
for slug, rid, label, _ in CTAO + OTHERS:
    m = db.get(slug, rid).meta
    c = m.sensitivity_criteria
    print(
        f"{label:22} {m.data_kind:12} zenith {m.conditions.zenith_range}  "
        f"{c.significance} sigma ({c.significance_formula}), "
        f"min. excess {c.min_excess}, min. S/B {c.min_signal_to_background}"
    )
```
