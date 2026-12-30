"""Checks the cohort rules on made-up patients whose right answers are known.

Run:  python tests/test_cohort.py
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run import hide_small  # noqa: E402

# (patient, stay, admitted, discharged, type, discharged to, died)
STAYS = [
    (1, 11, "2150-01-01", "2150-01-05", "EW EMER.", "HOME", 0),       # back on day 30
    (1, 12, "2150-02-04", "2150-02-06", "URGENT", "HOME", 0),         # back after day 30
    (1, 13, "2150-03-09", "2150-03-10", "URGENT", "HOME", 0),         # never back
    (2, 21, "2150-01-01", "2150-01-05", "EW EMER.", "HOME", 0),       # return is planned
    (2, 22, "2150-01-10", "2150-01-12", "ELECTIVE", "HOME", 0),
    (3, 31, "2150-01-01", "2150-01-05", "EW EMER.", "HOME", 0),       # return is observation only
    (3, 32, "2150-01-08", "2150-01-09", "EU OBSERVATION", "HOME", 0),
    (4, 41, "2150-01-01", "2150-01-05", "EW EMER.", "HOME", 0),       # returns, then dies there
    (4, 42, "2150-01-08", "2150-01-09", "EW EMER.", "DIED", 1),
    (5, 51, "2150-01-01", "2150-01-05", "EW EMER.", "AGAINST ADVICE", 0),
    (6, 61, "2150-01-01", "2150-01-05", "EW EMER.", None, 0),         # dies at home in 30 days
    (7, 71, "2150-01-01", "2150-01-05", "EW EMER.", "HOME", 0),       # age 17
    (8, 81, "2150-01-01", "2150-01-05", "EW EMER.", "HOSPICE", 0),
]


def cohort() -> pd.DataFrame:
    adm = pd.DataFrame(STAYS, columns=["subject_id", "hadm_id", "admittime", "dischtime",
                                       "admission_type", "discharge_location",
                                       "hospital_expire_flag"])
    adm["admittime"] = pd.to_datetime(adm.admittime)
    adm["dischtime"] = pd.to_datetime(adm.dischtime)
    adm["insurance"], adm["race"] = "Medicare", "OTHER"
    pat = pd.DataFrame({"subject_id": range(1, 9), "gender": "F",
                        "anchor_age": [60, 60, 60, 60, 60, 60, 17, 60], "anchor_year": 2150})
    pat["dod"] = pd.to_datetime([None] * 5 + ["2150-01-20", None, None])
    dx = pd.DataFrame({"hadm_id": [11, 11, 12, 21], "icd_code": ["I5022", "Z9981", "4280", "0389"],
                       "icd_version": [10, 10, 9, 9]})
    svc = pd.DataFrame({"hadm_id": [11, 11],
                        "transfertime": pd.to_datetime(["2150-01-01", "2150-01-02"]),
                        "curr_service": ["MED", "CMED"]})
    con = duckdb.connect()
    for name, d in dict(admissions=adm, patients=pat, diagnoses_icd=dx, services=svc).items():
        con.register(f"{name}_df", d)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM {name}_df")
    con.execute("ALTER TABLE patients ALTER dod TYPE DATE")
    con.execute((ROOT / "sql" / "01_cohort.sql").read_text())
    return con.sql("SELECT * FROM cohort").df().set_index("hadm_id")


def main() -> None:
    c = cohort()
    assert set(c.index) == {11, 12, 13, 21, 22, 31, 41, 61}, sorted(c.index)
    assert c.readmit_30d.to_dict() == {11: 1, 12: 0, 13: 0, 21: 0, 22: 0, 31: 0, 41: 1, 61: 0}
    assert c.readmit_30d_any[21] == 1
    assert c.died_30d_no_readmit.to_dict() == {
        11: 0, 12: 0, 13: 0, 21: 0, 22: 0, 31: 0, 41: 0, 61: 1}
    assert c.prior_admits_1y[[11, 12, 13]].tolist() == [0, 1, 2]
    assert c.heart_failure[[11, 12, 21]].tolist() == [1, 1, 0]
    assert c.service[11] == "CMED" and c.discharge_to[61] == "Unknown"

    t = pd.DataFrame({"n_stays": [500, 40, 12], "n_readmit": [100, 15, 3], "rate": [.2, .375, .25]})
    assert hide_small(t).n_stays.tolist() == [500, "hidden", "hidden"]
    # two hidden groups whose combined readmissions (5) are still small: hide one more
    t = pd.DataFrame({"n_stays": [500, 40, 12, 11], "n_readmit": [100, 15, 3, 2],
                      "rate": [.2, .375, .25, .18]})
    assert hide_small(t).n_stays.tolist() == [500, "hidden", "hidden", "hidden"]
    print("All checks passed.")


if __name__ == "__main__":
    main()
