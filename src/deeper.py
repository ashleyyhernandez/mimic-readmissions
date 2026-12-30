"""Four follow-up questions about 30-day readmissions.

    python src/deeper.py              public demo (100 patients) -> outputs/demo/
    python src/deeper.py --full       full MIMIC-IV              -> outputs/full/

1. Follow-up calls : if a hospital can only call some patients, whom should it call?
2. Cancer check    : do the findings survive if scheduled cancer treatment is removed?
3. Fairness check  : does the model work equally well for different groups of people?
4. Heart failure   : among patients admitted for heart failure, who comes back?

The privacy rules are the same as in run.py: only grouped results are saved, and
small groups are hidden.
"""
import pandas as pd
from sklearn.metrics import roc_auc_score

from run import (DEMO_DIR, FULL_DIR, MIN_CELL, ROOT, build, hide_small, odds_ratios,
                 predicted_risk, rates, small_safe, start)


def top_n(score: pd.Series, n: int) -> pd.Series:
    """True for the n stays with the highest score."""
    return score.rank(method="first", ascending=False) <= n


# ---------------------------------------------------------------- 1. Follow-up calls
def follow_up_calls(df: pd.DataFrame) -> pd.DataFrame:
    """Compare ways of choosing whom to call.

    WHY the same number of calls: calling more people always reaches more returns, so
    a comparison is only fair when every method gets the same number of calls.
    WHY a model without diagnosis codes: hospitals assign those codes after the patient
    goes home, too late for deciding on a call. That version is the realistic one."""
    y = df.readmit_30d
    simple_rule = df.prior_admits_1y >= 3
    n_rule = int(simple_rule.sum())
    models = {"Model, without diagnosis codes": df.risk_at_discharge,
              "Model, with diagnosis codes": df.risk_with_codes}

    choices = [("Simple rule: 3+ stays in past year", simple_rule)]
    choices += [(f"{name} (same number of calls)", top_n(s, n_rule)) for name, s in models.items()]
    for share in (0.05, 0.10, 0.20):
        n = round(share * len(df))
        choices += [(f"{name} (top {share:.0%})", top_n(s, n)) for name, s in models.items()]

    rows = []
    for name, called in choices:
        n, reached = int(called.sum()), int(y[called].sum())
        ok = min(reached, n - reached, y.sum() - reached) >= MIN_CELL
        rows.append({
            "method": name,
            "calls": small_safe(n),
            "share_of_stays_called": round(n / len(df), 4) if ok else "hidden",
            "returns_reached": reached if ok else "hidden",
            # of everyone who came back, how many did we call? (sensitivity)
            "share_of_returns_reached": round(reached / y.sum(), 4) if ok else "hidden",
            # of everyone we called, how many came back? (precision)
            "return_rate_among_called": round(reached / n, 4) if ok else "hidden",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2. Cancer check
def cancer_check(df: pd.DataFrame) -> pd.DataFrame:
    """Repeat the main analysis under stricter rules and see if the story changes.

    WHY three versions: each removes the possible problem in a different way. If the
    main finding holds in all of them, it does not depend on one choice of ours."""
    no_chemo = df.assign(readmit_30d=df.readmit_30d_no_chemo)
    versions = {
        "Original": df,
        "Returns for cancer treatment not counted": no_chemo,
        "Cancer-service stays also left out": no_chemo[no_chemo.service != "OMED"],
        "All stays with a cancer diagnosis left out": no_chemo[no_chemo.cancer == 0],
    }
    rows = []
    for name, d in versions.items():
        odds = odds_ratios(d).set_index("term").odds_ratio
        n, returns = len(d), int(d.readmit_30d.sum())
        ok = min(returns, n - returns) >= MIN_CELL
        rows.append({"version": name, "n_stays": small_safe(n),
                     "n_readmit": returns if ok else "hidden",
                     "rate": round(returns / n, 4) if ok else "hidden",
                     "odds_3plus_stays": odds.get("prior_admits_group=3+"),
                     "odds_liver_disease": odds.get("liver_disease"),
                     "odds_cancer": odds.get("cancer")})
    out = pd.DataFrame(rows)
    # Two versions that differ by only a few returns would reveal that small number.
    gap = int(df.readmit_30d.sum() - no_chemo.readmit_30d.sum())
    if 0 < gap < MIN_CELL:
        out.loc[1:, ["n_readmit", "rate"]] = "hidden"
    return out


# ---------------------------------------------------------------- 3. Fairness check
def fairness_check(df: pd.DataFrame) -> pd.DataFrame:
    """Check the discharge-time model separately for each group of people.

    WHY: a good overall score can hide a model that works badly for some patients.
      auc                      ranks patients well?          (0.5 = guessing, 1 = perfect)
      average_predicted vs rate  predicts the right level?   (should be close)
      share_of_returns_reached   of those who came back, how many would be in the
                                 top 10% that gets a call?   (is help shared evenly?)"""
    df = df.assign(called=top_n(df.risk_at_discharge, round(0.10 * len(df))))
    parts = []
    for col in ["race_group", "gender", "age_group", "insurance"]:
        rows = []
        for group, d in df.groupby(col):
            y = d.readmit_30d
            reached = int(y[d.called].sum())
            enough = min(reached, y.sum() - reached) >= MIN_CELL
            rows.append({
                "variable": col, "group": group, "n_stays": len(d), "n_readmit": int(y.sum()),
                "rate": round(y.mean(), 4),
                "average_predicted": round(d.risk_at_discharge.mean(), 4),
                "auc": round(roc_auc_score(y, d.risk_at_discharge), 3) if y.nunique() == 2 else None,
                "share_of_returns_reached": round(reached / y.sum(), 4) if enough else "hidden",
            })
        shown = hide_small(pd.DataFrame(rows)).astype(object)
        extra = ["average_predicted", "auc", "share_of_returns_reached"]
        shown.loc[shown.n_stays == "hidden", extra] = "hidden"
        parts.append(shown)
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- 4. Heart failure
def heart_failure(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Repeat the group rates and odds ratios for heart failure admissions only.

    WHY only stays where heart failure was the main reason: it matches the NYC project,
    which also studied patients admitted for heart failure."""
    # heart_failure is set to 1 for everyone, so the model cannot use it as a factor
    hf = df[df.hf_stay == 1].assign(heart_failure=1)
    table = rates(hf)
    n, returns = len(hf), int(hf.readmit_30d.sum())
    ok = min(returns, n - returns) >= MIN_CELL
    summary = {"n_stays": small_safe(n), "n_patients": small_safe(hf.subject_id.nunique()),
               "n_readmit_30d": returns if ok else "hidden",
               "rate_unplanned": round(returns / n, 4) if ok else "hidden"}
    return table[table.variable != "heart_failure"], odds_ratios(hf), summary


def main(full: bool) -> None:
    out = ROOT / "outputs" / ("full" if full else "demo")
    out.mkdir(parents=True, exist_ok=True)

    con = build(FULL_DIR if full else DEMO_DIR)
    con.execute((ROOT / "sql" / "02_deeper.sql").read_text())
    df = con.sql("SELECT * FROM cohort_deeper ORDER BY subject_id, hadm_id").df()

    print("Predicting each patient's risk...")
    df["risk_with_codes"] = predicted_risk(df)
    df["risk_at_discharge"] = predicted_risk(df, use_diagnoses=False)

    print("1 of 4: follow-up calls")
    follow_up_calls(df).to_csv(out / "follow_up_calls.csv", index=False)
    print("2 of 4: cancer check")
    cancer_check(df).to_csv(out / "cancer_check.csv", index=False)
    print("3 of 4: fairness check")
    fairness_check(df).to_csv(out / "fairness_check.csv", index=False)
    print("4 of 4: heart failure")
    hf_rates, hf_odds, hf_summary = heart_failure(df)
    hf_rates.to_csv(out / "hf_rates.csv", index=False)
    hf_odds.to_csv(out / "hf_odds_ratios.csv", index=False)

    y = df.readmit_30d
    pd.DataFrame([
        {"measure": "auc_with_diagnosis_codes", "value": round(roc_auc_score(y, df.risk_with_codes), 3)},
        {"measure": "auc_without_diagnosis_codes", "value": round(roc_auc_score(y, df.risk_at_discharge), 3)},
        *({"measure": f"hf_{k}", "value": v} for k, v in hf_summary.items()),
    ]).to_csv(out / "deeper_summary.csv", index=False)
    print(f"Done. Summary files are in {out.relative_to(ROOT)}/")


if __name__ == "__main__":
    start(main, "Four follow-up analyses")
