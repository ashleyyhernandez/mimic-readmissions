-- =============================================================================
-- 02_deeper.sql  (DuckDB)   Runs after 01_cohort.sql.
-- Adds a few columns to each stay in the cohort. Used by src/deeper.py.
-- =============================================================================

-- Step 1. Look at the FIRST-listed diagnosis of every stay: the main reason for it.
--   WHY first-listed: a patient can have 20+ diagnoses. The first one says why they
--   were in the hospital; the rest are other conditions they also have.
--
--   chemo_stay : came in for cancer treatment (chemo, immunotherapy, radiation).
--                WHY: these visits are scheduled, whatever the admission type says.
--   hf_stay    : came in for heart failure. ICD rules list many of these under
--                "high blood pressure with heart failure" codes, so those count too.
CREATE OR REPLACE TABLE main_reason AS
SELECT
    hadm_id,
    BOOL_OR((icd_version = 10 AND REGEXP_MATCHES(icd_code, '^Z51(0|1)'))
         OR (icd_version = 9  AND REGEXP_MATCHES(icd_code, '^V58(0|1)')))   AS chemo_stay,
    BOOL_OR((icd_version = 10 AND REGEXP_MATCHES(icd_code, '^(I50|I110|I130|I132)'))
         OR (icd_version = 9  AND REGEXP_MATCHES(icd_code,
             '^(428|402[019]1|404[019][13])')))                             AS hf_stay
FROM diagnoses_icd
WHERE seq_num = 1
GROUP BY hadm_id;


-- Step 2. For every stay, find the same patient's next stay (LEAD = "look one row ahead").
CREATE OR REPLACE TABLE next_stay AS
SELECT hadm_id,
       LEAD(hadm_id) OVER (PARTITION BY subject_id ORDER BY admittime, hadm_id) AS next_hadm_id
FROM stays;


-- Step 3. Attach the new columns to the cohort.
CREATE OR REPLACE TABLE cohort_deeper AS
SELECT
    c.*,
    COALESCE(this.hf_stay, FALSE)::INT                                      AS hf_stay,
    -- the original outcome, but a return for scheduled cancer treatment no longer counts
    (c.readmit_30d = 1 AND NOT COALESCE(nxt.chemo_stay, FALSE))::INT        AS readmit_30d_no_chemo,
    -- WHY broad race groups: MIMIC has 30+ labels, and many are too small to judge fairly
    CASE WHEN c.race LIKE 'WHITE%'                                THEN 'White'
         WHEN c.race LIKE 'BLACK%'                                THEN 'Black'
         WHEN c.race LIKE 'HISPANIC%'                             THEN 'Hispanic/Latino'
         WHEN c.race LIKE 'ASIAN%'                                THEN 'Asian'
         WHEN c.race IS NULL OR c.race IN ('UNKNOWN', 'UNABLE TO OBTAIN',
              'PATIENT DECLINED TO ANSWER')                       THEN 'Not recorded'
         ELSE 'Other' END                                                   AS race_group
FROM cohort c
LEFT JOIN main_reason this ON this.hadm_id = c.hadm_id
LEFT JOIN next_stay   n    ON n.hadm_id    = c.hadm_id
LEFT JOIN main_reason nxt  ON nxt.hadm_id  = n.next_hadm_id;
