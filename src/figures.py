"""Charts for the README, drawn only from the grouped results in outputs/full/.

    python src/figures.py  ->  outputs/figures/*.png
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "full"
FIG = ROOT / "outputs" / "figures"

BLUE, GRAY = "#257de0", "#a8a8a8"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": GRID, "xtick.color": INK2, "ytick.color": INK,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})
SOURCE = "MIMIC-IV v3.1, adult inpatient discharges, one Boston hospital system."
CONDITIONS = {"heart_failure": "Heart failure", "chronic_lung": "Chronic lung disease",
              "diabetes": "Diabetes", "chronic_kidney": "Chronic kidney disease",
              "cancer": "Cancer", "liver_disease": "Liver disease", "dementia": "Dementia"}
TERMS = {
    "prior_admits_group=3+": "3+ stays in past year (vs none)",
    "prior_admits_group=2": "2 stays in past year (vs none)",
    "prior_admits_group=1": "1 stay in past year (vs none)",
    "los_group=4. 7+ days": "Stayed 7+ days (vs under 2)",
    "admit_kind=Unplanned": "Unplanned admission (vs planned)",
    "discharge_to=Facility": "Discharged to a facility (vs home)",
    "discharge_to=Home health": "Discharged with home health (vs home)",
    "age_group=80+": "Age 80+ (vs 18-44)",
    "insurance=Medicaid": "Medicaid (vs Medicare)",
    "insurance=Private": "Private insurance (vs Medicare)",
    **CONDITIONS,
}


def finish(fig, ax, title, subtitle, name):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=30)
    ax.annotate(subtitle, (0, 1), xytext=(0, 12), xycoords="axes fraction",
                textcoords="offset points", color=INK2)
    ax.annotate(SOURCE, (0, 0), xytext=(0, -46), xycoords="axes fraction",
                textcoords="offset points", color=INK2, fontsize=8)
    fig.savefig(FIG / name)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    s = json.loads((SRC / "summary.json").read_text())
    overall = s["n_readmit_30d"] / s["n_stays"]
    r = pd.read_csv(SRC / "readmission_rates.csv", dtype=str)
    # from the counts, so percentages are not rounded twice
    r["rate"] = (pd.to_numeric(r.n_readmit, errors="coerce")
                 / pd.to_numeric(r.n_stays, errors="coerce"))

    # 1. Rate by number of stays in the past year
    d = r[r.variable == "prior_admits_group"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(d.group, d.rate, width=0.55, color=BLUE)
    for i, v in enumerate(d.rate):
        ax.annotate(f"{v:.1%}", (i, v), xytext=(0, 5), textcoords="offset points",
                    ha="center", fontweight="bold")
    ax.axhline(overall, color=INK2, lw=1, ls="--")
    ax.annotate(f"Overall {overall:.1%}", (-0.42, overall), xytext=(0, 4),
                textcoords="offset points", color=INK2, fontsize=9)
    ax.set(ylim=(0, 0.42), xlabel="Inpatient stays in the past year")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1, decimals=0))
    ax.grid(axis="y")
    finish(fig, ax, "Recent hospital stays are the clearest warning sign",
           "Share of stays followed by an unplanned return within 30 days",
           "01_prior_stays.png")

    # 2. With vs without each condition
    w = r[r.variable.isin(CONDITIONS)].pivot(index="variable", columns="group", values="rate")
    w = w.sort_values("1")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    y = range(len(w))
    ax.hlines(y, w["0"], w["1"], color=AXIS, lw=2, zorder=1)
    ax.scatter(w["0"], y, s=70, color=GRAY, label="Without the condition", zorder=2)
    ax.scatter(w["1"], y, s=70, color=BLUE, label="With the condition", zorder=3)
    for i, (a, b) in enumerate(zip(w["0"], w["1"])):
        ax.annotate(f"{b:.1%}", (b, i), xytext=(9 if b > a else -9, 0), va="center",
                    textcoords="offset points", ha="left" if b > a else "right")
    ax.set_yticks(list(y), [CONDITIONS[c] for c in w.index])
    ax.set_xticks([0.10, 0.15, 0.20, 0.25, 0.30])
    ax.set(xlim=(0.10, 0.30), ylim=(-0.6, len(w) - 0.4),
           xlabel="Unplanned return within 30 days")
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1, decimals=0))
    ax.grid(axis="x")
    ax.legend(frameon=False, loc="lower right")
    finish(fig, ax, "Patients with liver disease or cancer return most often",
           "Return rate with and without each condition, before adjustment",
           "02_conditions.png")

    # 3. Adjusted odds ratios
    o = pd.read_csv(SRC / "odds_ratios.csv").set_index("term")
    o = o.loc[[t for t in TERMS if t in o.index]].sort_values("odds_ratio")
    fig, ax = plt.subplots(figsize=(7.5, 6))
    y = range(len(o))
    ax.axvline(1, color=INK2, lw=1)
    ax.hlines(y, o.ci_low, o.ci_high, color=BLUE, lw=2)
    ax.scatter(o.odds_ratio, y, s=45, color=BLUE, zorder=3)
    for i, (v, hi) in enumerate(zip(o.odds_ratio, o.ci_high)):
        ax.annotate(f"{v:.2f}", (hi, i), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_yticks(list(y), [TERMS[t] for t in o.index])
    ax.set_xscale("log")
    ax.set_xticks([0.75, 1, 1.5, 2, 3, 4], ["0.75", "1", "1.5", "2", "3", "4"])
    ax.xaxis.set_minor_locator(mtick.NullLocator())
    ax.set(xlim=(0.7, 4.4), ylim=(-0.6, len(o) - 0.4),
           xlabel="Adjusted odds ratio (log scale). Right of 1 = higher odds of return")
    ax.grid(axis="x")
    finish(fig, ax, "Past stays matter most, even after adjusting for other factors",
           "Selected factors from one logistic regression, with 95% confidence intervals",
           "03_adjusted_odds.png")


if __name__ == "__main__":
    main()
