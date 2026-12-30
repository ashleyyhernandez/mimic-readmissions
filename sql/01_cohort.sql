-- =============================================================================
-- 01_cohort.sql  (DuckDB)
-- One row per eligible hospital discharge, with a 30-day readmission flag.
--
-- Input views : patients, admissions, diagnoses_icd, services
-- Output      : stays, stays_tagged, cohort, cohort_flow
-- =============================================================================

-- Step 1. Keep true inpatient stays and look ahead to each patient's next one.
--   Pure observation stays are not inpatient admissions, so they count neither
--   as a starting stay nor as a readmission. 'OBSERVATION ADMIT' means the
--   patient was observed and THEN admitted, so it stays in.
CREATE OR REPLACE TABLE stays AS
WITH inpatient AS (
    SELECT *,
           admission_type IN ('ELECTIVE', 'SURGICAL SAME DAY ADMISSION') AS planned
    FROM admissions
    WHERE admission_type NOT IN ('EU OBSERVATION', 'DIRECT OBSERVATION',
                                 'AMBULATORY OBSERVATION')
)
SELECT
    i.*,
    p.gender,
    p.dod,
    -- MIMIC shifts dates; age is given at an anchor year (ages over 89 are masked)
    p.anchor_age + (YEAR(i.admittime) - p.anchor_year)         AS age,
    DATE_DIFF('minute', i.admittime, i.dischtime) / 1440.0     AS los_days,
    LEAD(i.admittime) OVER w                                   AS next_admittime,
    LEAD(i.planned)   OVER w                                   AS next_planned,
    -- inpatient stays that started in the 365 days before this one
    COUNT(*) OVER (PARTITION BY i.subject_id ORDER BY i.admittime
                   RANGE BETWEEN INTERVAL 365 DAY PRECEDING AND CURRENT ROW) - 1
                                                               AS prior_admits_1y
FROM inpatient i
JOIN patients p USING (subject_id)
WINDOW w AS (PARTITION BY i.subject_id ORDER BY i.admittime, i.hadm_id);


-- Step 2. Tag each stay with the first exclusion rule it fails.
CREATE OR REPLACE TABLE stays_tagged AS
SELECT *,
    CASE
        WHEN age < 18                                    THEN '1 Under 18'
        WHEN dischtime IS NULL OR dischtime < admittime  THEN '2 Invalid dates'
        WHEN hospital_expire_flag = 1
             OR discharge_location = 'DIED'              THEN '3 Died in hospital'
        WHEN discharge_location = 'ACUTE HOSPITAL'       THEN '4 Transferred to another acute hospital'
        WHEN discharge_location = 'AGAINST ADVICE'       THEN '5 Left against medical advice'
        WHEN discharge_location = 'HOSPICE'              THEN '6 Discharged to hospice'
    END AS exclusion_reason
FROM stays;


-- Step 3. Comorbidities from diagnosis codes (ICD-9 and ICD-10 prefixes).
CREATE OR REPLACE TABLE comorbidity AS
SELECT
    hadm_id,
    COUNT(*) AS n_diagnoses,
    BOOL_OR((icd_version = 10 AND icd_code LIKE 'I50%')
         OR (icd_version = 9  AND icd_code LIKE '428%'))                    AS heart_failure,
    BOOL_OR((icd_version = 10 AND REGEXP_MATCHES(icd_code, '^J4[0-7]'))
         OR (icd_version = 9  AND REGEXP_MATCHES(icd_code, '^49[0-6]')))    AS chronic_lung,
    BOOL_OR((icd_version = 10 AND REGEXP_MATCHES(icd_code, '^E(08|09|10|11|13)'))
         OR (icd_version = 9  AND REGEXP_MATCHES(icd_code, '^(249|250)')))  AS diabetes,
    BOOL_OR((icd_version = 10 AND icd_code LIKE 'N18%')
         OR (icd_version = 9  AND icd_code LIKE '585%'))                    AS chronic_kidney,
    -- malignant neoplasms, excluding non-melanoma skin cancer (C44 / 173)
    BOOL_OR((icd_version = 10 AND REGEXP_MATCHES(icd_code, '^C') AND icd_code NOT LIKE 'C44%')
         OR (icd_version = 9  AND REGEXP_MATCHES(icd_code, '^(1[4-9]|20)')
                              AND icd_code NOT LIKE '173%'))                AS cancer,
    BOOL_OR((icd_version = 10 AND REGEXP_MATCHES(icd_code, '^K7[0-4]'))
         OR (icd_version = 9  AND REGEXP_MATCHES(icd_code, '^57[0-2]')))    AS liver_disease,
    BOOL_OR((icd_version = 10 AND REGEXP_MATCHES(icd_code, '^(F0[1-3]|G30)'))
         OR (icd_version = 9  AND REGEXP_MATCHES(icd_code, '^(290|2941|2942|3310)'))) AS dementia
FROM diagnoses_icd
GROUP BY hadm_id;


-- Step 4. Final cohort.
CREATE OR REPLACE TABLE cohort AS
WITH last_service AS (
    SELECT hadm_id, ARG_MAX(curr_service, transfertime) AS service
    FROM services GROUP BY hadm_id
)
SELECT
    t.subject_id,
    t.hadm_id,
    -- OUTCOME: the next inpatient stay is unplanned and starts within 30 days
    COALESCE(t.next_admittime <= t.dischtime + INTERVAL 30 DAY
             AND NOT t.next_planned, FALSE)::INT                AS readmit_30d,
    COALESCE(t.next_admittime <= t.dischtime + INTERVAL 30 DAY
             , FALSE)::INT                                      AS readmit_30d_any,
    -- competing event: died within 30 days without a readmission first
    COALESCE(t.dod <= CAST(t.dischtime AS DATE) + 30
             AND NOT COALESCE(t.next_admittime <= t.dischtime + INTERVAL 30 DAY, FALSE)
             , FALSE)::INT                                      AS died_30d_no_readmit,
    t.age,
    CASE WHEN t.age < 45 THEN '18-44' WHEN t.age < 65 THEN '45-64'
         WHEN t.age < 80 THEN '65-79' ELSE '80+' END            AS age_group,
    t.gender,
    t.race,
    COALESCE(t.insurance, 'Unknown')                            AS insurance,
    t.los_days,
    CASE WHEN t.los_days < 2 THEN '1. Under 2 days' WHEN t.los_days < 4 THEN '2. 2-3 days'
         WHEN t.los_days < 7 THEN '3. 4-6 days' ELSE '4. 7+ days' END AS los_group,
    CASE WHEN t.planned THEN 'Planned' ELSE 'Unplanned' END     AS admit_kind,
    CASE WHEN t.discharge_location IS NULL                      THEN 'Unknown'
         WHEN t.discharge_location = 'HOME'                     THEN 'Home'
         WHEN t.discharge_location = 'HOME HEALTH CARE'         THEN 'Home health'
         ELSE 'Facility' END                                    AS discharge_to,
    t.prior_admits_1y,
    CASE WHEN t.prior_admits_1y >= 3 THEN '3+'
         ELSE t.prior_admits_1y::VARCHAR END                    AS prior_admits_group,
    COALESCE(s.service, 'Unknown')                              AS service,
    COALESCE(c.n_diagnoses, 0)                                  AS n_diagnoses,
    COALESCE(c.heart_failure,  FALSE)::INT                      AS heart_failure,
    COALESCE(c.chronic_lung,   FALSE)::INT                      AS chronic_lung,
    COALESCE(c.diabetes,       FALSE)::INT                      AS diabetes,
    COALESCE(c.chronic_kidney, FALSE)::INT                      AS chronic_kidney,
    COALESCE(c.cancer,         FALSE)::INT                      AS cancer,
    COALESCE(c.liver_disease,  FALSE)::INT                      AS liver_disease,
    COALESCE(c.dementia,       FALSE)::INT                      AS dementia
FROM stays_tagged t
LEFT JOIN comorbidity  c USING (hadm_id)
LEFT JOIN last_service s USING (hadm_id)
WHERE t.exclusion_reason IS NULL;


-- Step 5. How many stays each rule removed.
CREATE OR REPLACE TABLE cohort_flow AS
SELECT '0a All hospital stays' AS step, COUNT(*) AS n_stays FROM admissions
UNION ALL SELECT '0b Inpatient stays (observation-only removed)', COUNT(*) FROM stays
UNION ALL SELECT 'Removed: ' || exclusion_reason, COUNT(*) FROM stays_tagged
          WHERE exclusion_reason IS NOT NULL GROUP BY exclusion_reason
UNION ALL SELECT 'Z Final cohort', COUNT(*) FROM cohort
ORDER BY step;
