-- Athena queries over the CV file catalog
-- Catalog: output/catalog.parquet uploaded to s3://paul-cat-cv-data/catalog/

-- ---------- setup ----------
CREATE DATABASE IF NOT EXISTS cat_cv;

CREATE EXTERNAL TABLE IF NOT EXISTS cat_cv.file_catalog (
  file_path  string,
  machine    string,
  `date`     string,
  sensor     string,
  `format`   string,
  size_mb    double,
  md5        string,
  route      string,
  width      double,
  height     double,
  is_valid   boolean,
  problem    string,
  n_points   double
)
STORED AS PARQUET
LOCATION 's3://paul-cat-cv-data/catalog/';


-- 1. Data volume per machine and sensor (GROUP BY)
SELECT machine,
       sensor,
       COUNT(*)               AS files,
       ROUND(SUM(size_mb), 2) AS total_mb
FROM cat_cv.file_catalog
GROUP BY machine, sensor
ORDER BY total_mb DESC;


-- 2. Files with problems (data quality check)
SELECT file_path, sensor, problem
FROM cat_cv.file_catalog
WHERE problem IS NOT NULL;


-- 3. Duplicate files by content (GROUP BY + HAVING)
--    same MD5 = identical content, whatever the file name
SELECT md5,
       COUNT(*)             AS copies,
       ARRAY_AGG(file_path) AS files
FROM cat_cv.file_catalog
GROUP BY md5
HAVING COUNT(*) > 1;


-- 4. Largest file per machine (CTE + window function)
WITH ranked AS (
  SELECT machine,
         file_path,
         size_mb,
         route,
         ROW_NUMBER() OVER (PARTITION BY machine ORDER BY size_mb DESC) AS rn
  FROM cat_cv.file_catalog
)
SELECT machine, file_path, size_mb, route
FROM ranked
WHERE rn = 1
ORDER BY size_mb DESC;