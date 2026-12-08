-- Open this file in a SQLite client after you have uploaded the dataset once.

-- 1. Count all encounter rows currently stored.
SELECT COUNT(*) AS encounter_count
FROM encounters;

-- 2. Count encounter outcomes.
SELECT readmitted, COUNT(*) AS encounters
FROM encounters
GROUP BY readmitted
ORDER BY encounters DESC;

-- 3. Average length of stay by recorded outcome.
SELECT readmitted,
       ROUND(AVG(time_in_hospital), 2) AS average_los_days,
       COUNT(*) AS encounters
FROM encounters
GROUP BY readmitted;

-- 4. Compare recorded readmission rate by age band.
SELECT age,
       ROUND(AVG(readmit_30d) * 100, 1) AS readmission_percent,
       COUNT(*) AS encounters
FROM encounters
GROUP BY age
ORDER BY age;

-- 5. Review previous model training runs.
SELECT run_id, created_at, dataset_rows,
       readmission_pr_auc, readmission_recall,
       readmission_precision, los_mae_days
FROM model_runs
ORDER BY run_id DESC;
