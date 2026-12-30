"""30-day unplanned readmissions: build the cohort, analyze it, save summaries.

    python src/run.py              public demo (100 patients) -> outputs/demo/
    python src/run.py --full       full MIMIC-IV              -> outputs/full/

Privacy rules built in:
  * --full only runs when a person types a confirmation in a terminal.
  * Only grouped results are saved. Any group with fewer than 10 stays,
    readmissions, or non-readmissions is hidden.
  * Errors show the type and line number, never the message, because messages
    can quote patient rows.
"""
import argparse
import json
import sys
import traceback
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "data" / "demo" / "hosp"
FULL_DIR = Path.home() / "mimic-data" / "hosp"
MIN_CELL = 10

# Types are fixed rather than guessed: guessing can read sex "F" as False, or drop
# the leading zero from a code like "0389".
COLUMNS = {
    "patients": {"subject_id": "BIGINT", "gender": "VARCHAR", "anchor_age": "INTEGER",
                 "anchor_year": "INTEGER", "dod": "DATE"},
    "admissions": {"subject_id": "BIGINT", "hadm_id": "BIGINT", "admittime": "TIMESTAMP",
                   "dischtime": "TIMESTAMP", "admission_type": "VARCHAR",
                   "discharge_location": "VARCHAR", "insurance": "VARCHAR",
                   "race": "VARCHAR", "hospital_expire_flag": "INTEGER"},
    "diagnoses_icd": {"hadm_id": "BIGINT", "seq_num": "INTEGER", "icd_code": "VARCHAR",
                      "icd_version": "INTEGER"},
    "services": {"hadm_id": "BIGINT", "transfertime": "TIMESTAMP", "curr_service": "VARCHAR"},
}

COMORBIDITIES = ["heart_failure", "chronic_lung", "diabetes", "chronic_kidney",
                 "cancer", "liver_disease", "dementia"]
GROUPS = ["age_group", "gender", "race", "insurance", "admit_kind", "los_group",
          "discharge_to", "prior_admits_group", "service"] + COMORBIDITIES
# Race is reported in the summary tables but is not used as a predictor.
CATEGORICAL = {"age_group": "18-44", "gender": "F", "insurance": "Medicare",
               "admit_kind": "Planned", "los_group": "1. Under 2 days",
               "discharge_to": "Home", "prior_admits_group": "0"}


def build(data_dir: Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()  # in memory: no patient-level file is written
    for table, needed in COLUMNS.items():
        path = data_dir / f"{table}.csv.gz"
        if not path.exists():
            sys.exit(f"Missing file: {path}")
        safe_path = str(path).replace("'", "''")
        cols = ", ".join(f"CAST({c} AS {t}) AS {c}" for c, t in needed.items())
        con.execute(f"CREATE TABLE {table} AS "
                    f"SELECT {cols} FROM read_csv('{safe_path}', all_varchar=true)")
    con.execute((ROOT / "sql" / "01_cohort.sql").read_text())
    return con


def hide_small(d: pd.DataFrame) -> pd.DataFrame:
    """Hide small groups. Then keep hiding the next smallest group while the hidden
    ones could be worked out by subtracting from the total: when only one is hidden,
    or when their combined counts are still small."""
    small = (d.n_stays < MIN_CELL) | (d.n_readmit < MIN_CELL) | (
        d.n_stays - d.n_readmit < MIN_CELL)
    while small.any() and not small.all():
        stays, returns = d.n_stays[small].sum(), d.n_readmit[small].sum()
        if small.sum() > 1 and min(returns, stays - returns) >= MIN_CELL:
            break
        small |= d.index == d.n_stays[~small].idxmin()
    out = d.astype({"n_stays": object, "n_readmit": object, "rate": object})
    out.loc[small, ["n_stays", "n_readmit", "rate"]] = "hidden"
    return out


def rates(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for col in GROUPS:
        g = (df.groupby(col).readmit_30d.agg(n_stays="size", n_readmit="sum")
               .reset_index().rename(columns={col: "group"}))
        g.insert(0, "variable", col)
        g["rate"] = (g.n_readmit / g.n_stays).round(4)
        parts.append(hide_small(g))
    return pd.concat(parts, ignore_index=True)


def usable_terms(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """One 0/1 column per group, keeping only groups big enough to estimate."""
    x = pd.DataFrame(index=df.index)
    for col, ref in CATEGORICAL.items():
        for level in sorted(set(df[col].dropna()) - {ref}):
            x[f"{col}={level}"] = (df[col] == level).astype(int)
    for col in COMORBIDITIES:
        x[col] = df[col]
    keep = []
    for c in x:
        on, off = df.readmit_30d[x[c] == 1], df.readmit_30d[x[c] == 0]
        if all(min(s.sum(), len(s) - s.sum()) >= MIN_CELL for s in (on, off)):
            keep.append(c)
    return x[keep], keep


def odds_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Logistic regression. Standard errors are clustered by patient because the
    same person can appear many times."""
    x, keep = usable_terms(df)
    if not keep:
        return pd.DataFrame(columns=["term", "odds_ratio", "ci_low", "ci_high", "p_value"])
    names = {f"x{i}": c for i, c in enumerate(keep)}
    d = x.set_axis(list(names), axis=1).assign(y=df.readmit_30d)
    fit = smf.logit("y ~ " + " + ".join(names), d).fit(
        disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": df.subject_id})
    if not fit.mle_retvals["converged"]:
        raise RuntimeError("model did not converge")
    ci = np.exp(fit.conf_int())
    return pd.DataFrame({
        "term": list(names.values()),
        "odds_ratio": np.exp(fit.params[list(names)]).values,
        "ci_low": ci.loc[list(names), 0].values,
        "ci_high": ci.loc[list(names), 1].values,
        "p_value": fit.pvalues[list(names)].values,
    }).sort_values("odds_ratio", ascending=False).round(4)


def predicted_risk(df: pd.DataFrame, use_diagnoses: bool = True) -> np.ndarray:
    """Predicted chance of return for every stay, always from a model that never saw
    that patient: all stays of one patient go in the same fold, otherwise the score
    would be too optimistic. use_diagnoses=False leaves out diagnosis codes, which
    are only assigned after the patient has gone home."""
    num = ["age", "los_days", "prior_admits_1y"] + ["n_diagnoses"] * use_diagnoses
    cat = ["gender", "insurance", "admit_kind", "discharge_to"]
    flags = COMORBIDITIES if use_diagnoses else []
    model = make_pipeline(
        ColumnTransformer([("num", StandardScaler(), num),
                           ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                           ("flag", "passthrough", flags)]),
        LogisticRegression(max_iter=2000))
    return cross_val_predict(model, df, df.readmit_30d, groups=df.subject_id,
                             cv=GroupKFold(5), method="predict_proba")[:, 1]


def cross_validate(df: pd.DataFrame) -> dict:
    p, y = predicted_risk(df), df.readmit_30d
    return {"cv_auc": round(float(roc_auc_score(y, p)), 3),
            "cv_brier": round(float(brier_score_loss(y, p)), 4),
            "brier_if_guessing_average": round(float(y.mean() * (1 - y.mean())), 4)}


def small_safe(n: int):
    return int(n) if n == 0 or n >= MIN_CELL else "hidden"


def main(full: bool) -> None:
    out = ROOT / "outputs" / ("full" if full else "demo")
    con = build(FULL_DIR if full else DEMO_DIR)
    df = con.sql("SELECT * FROM cohort ORDER BY subject_id, hadm_id").df()
    flow = con.sql("SELECT * FROM cohort_flow").df()
    flow["n_stays"] = flow.n_stays.map(small_safe)

    out.mkdir(parents=True, exist_ok=True)
    flow.to_csv(out / "cohort_flow.csv", index=False)
    rates(df).to_csv(out / "readmission_rates.csv", index=False)
    odds_ratios(df).to_csv(out / "odds_ratios.csv", index=False)
    summary = {
        "data": "full" if full else "demo (test only, not real findings)",
        "n_stays": small_safe(len(df)),
        "n_patients": small_safe(df.subject_id.nunique()),
        "n_readmit_30d": small_safe(df.readmit_30d.sum()),
        "rate_unplanned": round(float(df.readmit_30d.mean()), 4),
        "rate_any": round(float(df.readmit_30d_any.mean()), 4),
        "n_died_30d_without_readmission": small_safe(df.died_30d_no_readmit.sum()),
        **cross_validate(df),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Done. Summary files are in {out.relative_to(ROOT)}/")


def confirm_full() -> None:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        sys.exit("--full must be run by you, in your own terminal.")
    print("This reads the full MIMIC-IV files. Only grouped results are saved.")
    if input("Type FULL to continue: ").strip() != "FULL":
        sys.exit("Cancelled.")


def start(main, description: str) -> None:
    """Run main(full). For full data: ask first, and keep error messages private."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--full", action="store_true", help="use the full MIMIC-IV files")
    args = ap.parse_args()
    if args.full:
        confirm_full()
        warnings.filterwarnings("ignore")
    try:
        main(args.full)
    except Exception as e:
        if not args.full:
            raise
        here = [f for f in traceback.extract_tb(e.__traceback__)
                if Path(f.filename).resolve().parent == ROOT / "src"][-1]
        sys.exit(f"Failed: {type(e).__name__} at line {here.lineno} of "
                 f"src/{Path(here.filename).name} (details hidden to protect patient data)")


if __name__ == "__main__":
    start(main, "30-day readmission analysis")
