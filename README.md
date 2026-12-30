# Which patients come back within 30 days?

30-day unplanned hospital readmissions across **371,875 hospital stays** (170,739 patients) in [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/), using SQL (DuckDB) and Python.

**About 1 in 6 stays (16.1%) was followed by an unplanned return within 30 days. The clearest warning sign was how often the patient had already been in the hospital that year.**

![Return rate by number of stays in the past year](outputs/figures/01_prior_stays.png)

## What I found

- **Recent stays matter most.** The return rate was 10.7% for patients with no other stay in the past year and 36.5% for those with three or more. That second group made up 12% of stays but 27% of returns.
- **Liver disease and cancer had the highest rates** of the seven conditions checked: 27.4% and 26.7%.
- **Longer stays had more returns:** 22.6% after 7+ days, compared with 11.5% after under 2 days.
- **Heart failure looks different after adjustment.** Patients with it returned more often (21.5% vs 15.0%), but the adjusted odds ratio was only 1.09. Most of the gap goes along with other factors in the model.
- **Prediction is moderate.** On patients it had not seen, the model scored an AUC of 0.71 (0.5 is guessing, 1.0 is perfect).

**What a hospital could do with this:** offer follow-up calls and early appointments first to patients with three or more stays in the past year. As shown below, this simple rule does about as well as a prediction model. Whether that support prevents returns would need its own test.

![Return rate with and without each condition](outputs/figures/02_conditions.png)

![Adjusted odds ratios](outputs/figures/03_adjusted_odds.png)

An odds ratio of 3.6 means 3.6 times the *odds* of returning, not 3.6 times the chance.

## Four follow-up questions

### 1. If a hospital can only call some patients, whom should it call?

Each method below picks the same number of stays (44,370, or 12%).

| Method | Share of all returns reached | Return rate among those called |
|---|---:|---:|
| Simple rule: 3+ stays in the past year | 27.0% | 36.5% |
| Model using only what is known at discharge | 27.1% | 36.7% |
| Model that also uses diagnosis codes | 28.3% | 38.3% |

**The simple rule nearly matches the model.** Diagnosis codes help a little, but they are assigned after the patient leaves, too late to decide on a call.

### 2. Do the findings hold without scheduled cancer treatment?

| Version | Return rate | Odds ratio for 3+ past stays |
|---|---:|---:|
| Original | 16.1% | 3.60 |
| Returns for cancer treatment not counted | 15.6% | 3.36 |
| Cancer-service stays also left out | 14.7% | 3.57 |
| All stays with a cancer diagnosis left out | 14.1% | 3.94 |

**Yes.** Past stays remain the strongest factor every time. The odds ratio for cancer itself falls from 1.92 to 1.61 once treatment returns are not counted, so part of that link was scheduled care.

### 3. Does the model work equally well for everyone?

Predicted and actual return rates were close for most groups. But if the 10% of stays with the highest predicted risk got a call, the share of returns reached would differ:

| Group | Actual return rate | Predicted | Share of returns reached |
|---|---:|---:|---:|
| Black | 17.4% | 16.9% | 28.8% |
| Hispanic/Latino | 16.1% | 16.0% | 28.2% |
| White | 16.6% | 16.3% | 22.8% |
| Asian | 14.9% | 14.6% | 18.6% |
| Age 45-64 | 17.3% | 16.3% | 26.1% |
| Age 80+ | 16.1% | 17.4% | 18.1% |

**Not equally.** The model ranks patients least well at age 80+ (AUC 0.63, compared with 0.73 at ages 18-44), and it would miss more of the returns among Asian patients. It also predicts far too many returns when race was not recorded (13.7% predicted, 5.6% actual). A hospital should check this before using it.

### 4. Who comes back after a heart failure admission?

Among 12,899 stays where heart failure was the main reason, **22.3% had an unplanned return, for any reason**. The rate was 14.5% with no other stay in the past year and 37.2% with three or more. After adjustment, past stays, being discharged to a facility or with home health, and chronic kidney disease were linked to higher odds of return. Length of stay was not.

## How it works

1. `sql/01_cohort.sql` builds one row per hospital discharge and flags an unplanned inpatient return within 30 days.
2. `src/run.py` calculates return rates by group, fits a logistic regression (standard errors clustered by patient), and tests a prediction model on patients it has not seen.
3. `sql/02_deeper.sql` and `src/deeper.py` answer the four follow-up questions.
4. `src/figures.py` draws the charts from the grouped results.
5. `tests/` checks the rules on made-up patients with known answers.

| Step | Stays |
|---|---:|
| All hospital stays | 546,028 |
| Inpatient stays (observation-only removed) | 394,826 |
| Removed: invalid dates | 112 |
| Removed: died in hospital | 11,785 |
| Removed: transferred to another acute hospital | 2,327 |
| Removed: left against medical advice | 3,359 |
| Removed: discharged to hospice | 5,368 |
| **Studied** | **371,875** |

Planned returns do not count as readmissions. Race is reported in the results but is not used as a predictor.

## Run it

```bash
pip install -r requirements.txt
python tests/test_cohort.py
python tests/test_deeper.py
python src/run.py
python src/deeper.py
```

This runs on the public demo (100 patients), which only proves the code works; its numbers are not findings. `python src/figures.py` redraws the charts from the saved full-data results.

The demo needs `patients`, `admissions`, `diagnoses_icd` and `services` (`.csv.gz`) from the [MIMIC-IV demo](https://physionet.org/content/mimic-iv-demo/2.2/) in `data/demo/hosp/`.

With approved PhysioNet access, put the same four files from the full dataset in `~/mimic-data/hosp/` and run `python src/run.py --full` in your own terminal.

## Privacy

Patient-level data is never stored in this repository. Only grouped results are saved. Groups with fewer than 10 stays, readmissions or non-readmissions are hidden, along with any group that would let them be worked out by subtraction.

## Limitations

- **One hospital system** (Beth Israel Deaconess, Boston). Returns to other hospitals are not visible, so the true rate is probably higher.
- **"Planned" comes from the admission type**, so some scheduled care may count as unplanned. Question 2 tests this for cancer treatment, but not for other scheduled care.
- **Not an official Medicare rate.** The rules here are simpler and include psychiatric and childbirth stays.
- **Some people could not return.** After 4,678 stays (1.3%), the patient died within 30 days without a return. This may partly explain the lower odds for the oldest patients and those with dementia.
- Dates are shifted per patient, so stays near the end of the data may be missing a later return.
- Diagnosis codes are assigned after discharge, so this explains patterns rather than predicting at the bedside.
- These are associations, not causes.
