"""Checks src/deeper.py and sql/02_deeper.sql on made-up patients with known answers.

Run:  python tests/test_deeper.py
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deeper import fairness_check, follow_up_calls, top_n  # noqa: E402


def check_sql() -> None:
    con = duckdb.connect()
    con.execute("""
        CREATE TABLE stays AS SELECT * FROM (VALUES
            (1, 11, DATE '2150-01-01'), (1, 12, DATE '2150-01-10'),   -- back for chemo
            (2, 21, DATE '2150-01-01'), (2, 22, DATE '2150-01-10'),   -- back with an infection
            (3, 31, DATE '2150-01-01')                                -- never back
        ) t(subject_id, hadm_id, admittime);
        CREATE TABLE cohort AS SELECT * FROM (VALUES
            (1, 11, 1, 'WHITE - RUSSIAN'), (1, 12, 0, 'WHITE'), (2, 21, 1, 'BLACK/AFRICAN'),
            (2, 22, 0, 'UNKNOWN'), (3, 31, 0, 'PORTUGUESE')
        ) t(subject_id, hadm_id, readmit_30d, race);
        CREATE TABLE diagnoses_icd AS SELECT * FROM (VALUES
            (11, 1, 'I110', 10), (11, 2, 'I5022', 10),   -- heart failure, listed under I11.0
            (12, 1, 'Z5111', 10),                        -- chemo is the main reason
            (21, 1, '42823', 9),                         -- heart failure in the older codes
            (22, 1, '0389', 9), (22, 2, 'V5811', 9),     -- chemo listed, but not the main reason
            (31, 1, 'J189', 10), (31, 2, 'I5022', 10)    -- has heart failure, came for pneumonia
        ) t(hadm_id, seq_num, icd_code, icd_version);
    """)
    con.execute((ROOT / "sql" / "02_deeper.sql").read_text())
    c = con.sql("SELECT * FROM cohort_deeper").df().set_index("hadm_id")
    assert len(c) == 5, "a join duplicated or dropped stays"
    assert c.hf_stay.to_dict() == {11: 1, 12: 0, 21: 1, 22: 0, 31: 0}
    assert c.readmit_30d_no_chemo.to_dict() == {11: 0, 12: 0, 21: 1, 22: 0, 31: 0}
    assert c.race_group.to_dict() == {
        11: "White", 12: "White", 21: "Black", 22: "Not recorded", 31: "Other"}


def check_analyses() -> None:
    assert top_n(pd.Series([.1, .9, .5, .9]), 2).tolist() == [False, True, False, True]

    # 1,000 stays, 200 returns. The rule calls 100 stays and 40 return.
    # A model that ranks every return first should reach 100 returns with 100 calls.
    n = 1000
    df = pd.DataFrame({"readmit_30d": np.r_[np.ones(200), np.zeros(800)].astype(int)})
    df["prior_admits_1y"] = 0
    df.loc[list(range(40)) + list(range(900, 960)), "prior_admits_1y"] = 3
    df["risk_at_discharge"] = df["risk_with_codes"] = np.linspace(1, 0, n)
    t = follow_up_calls(df).set_index("method")
    rule = t.loc["Simple rule: 3+ stays in past year"]
    assert (rule.calls, rule.returns_reached) == (100, 40)
    assert (rule.share_of_returns_reached, rule.return_rate_among_called) == (0.2, 0.4)
    # calling 100 people who all return leaves 0 non-returns, too few to show
    assert t.loc["Model, without diagnosis codes (same number of calls)"].returns_reached == "hidden"
    assert t.loc["Model, without diagnosis codes (top 20%)"].calls == 200

    # a group of 5 people must never be shown
    df["race_group"] = ["Tiny"] * 5 + ["A", "B"] * 497 + ["A"]
    df["gender"] = df["age_group"] = df["insurance"] = "x"
    f = fairness_check(df)
    tiny = f[f.group == "Tiny"].drop(columns=["variable", "group"])
    assert (tiny == "hidden").all(axis=None)


if __name__ == "__main__":
    check_sql()
    check_analyses()
    print("All checks passed.")
