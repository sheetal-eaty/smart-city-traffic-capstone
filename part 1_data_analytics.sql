-- Task 1.1: Load the dataset
SELECT COUNT(*) FROM traffic;
SELECT * FROM traffic LIMIT 5;

-- Task 1.2: Analyse annual traffic trends
SELECT year,
       total_volume,
       total_volume - LAG(total_volume) OVER (ORDER BY year) AS change_from_prev_year
FROM (
    SELECT strftime('%Y', date_time) AS year,
           SUM(traffic_volume)       AS total_volume
    FROM traffic
    WHERE strftime('%Y', date_time) BETWEEN '2012' AND '2017'
    GROUP BY year
);
--Task1.3: Analyse temperatures around holidays
WITH holiday_dates(holiday, holiday_date) AS (
    VALUES ('New Years Day', '2015-01-01'),
           ('New Years Day', '2016-01-01'),
           ('New Years Day', '2017-01-01'),
           ('Labor Day',     '2015-09-07'),
           ('Labor Day',     '2016-09-05'),
           ('Labor Day',     '2017-09-04')
),
hourly AS (   
    SELECT date_time,
           AVG(CAST(temp AS REAL))              AS temp_k,
           AVG(CAST(traffic_volume AS INTEGER)) AS traffic
    FROM traffic
    GROUP BY date_time
)
SELECT h.holiday,
       substr(h.holiday_date, 1, 4)        AS year,
       COUNT(x.date_time)                  AS hours_of_data,
       ROUND(AVG(x.temp_k) - 273.15, 1)    AS avg_temp_c,
       ROUND(MIN(x.temp_k) - 273.15, 1)    AS min_temp_c,
       ROUND(MAX(x.temp_k) - 273.15, 1)    AS max_temp_c,
       ROUND(AVG(x.traffic), 0)            AS avg_hourly_traffic
FROM holiday_dates h
LEFT JOIN hourly x ON date(x.date_time) = h.holiday_date
GROUP BY h.holiday, h.holiday_date
ORDER BY h.holiday, year;


-- Task 2.1: Traffic Volume Statistics
WITH v AS (
    SELECT CAST(traffic_volume AS INTEGER) AS x FROM traffic
),
stats AS (
    SELECT COUNT(*) AS n, AVG(x) AS mean, MIN(x) AS min_v, MAX(x) AS max_v FROM v
)
SELECT n,
       ROUND(mean, 2)  AS mean,
       min_v,
       max_v,
       max_v - min_v   AS range_v,
       ROUND((SELECT SUM((x - mean) * (x - mean)) FROM v) / (n - 1), 2)       AS variance,
       ROUND(sqrt((SELECT SUM((x - mean) * (x - mean)) FROM v) / (n - 1)), 2) AS std_dev
FROM stats;


SELECT AVG(x) AS median
FROM (
    SELECT CAST(traffic_volume AS INTEGER) AS x
    FROM traffic
    ORDER BY x
    LIMIT 2 - (SELECT COUNT(*) FROM traffic) % 2
    OFFSET (SELECT (COUNT(*) - 1) / 2 FROM traffic)
);

--Task 2.2: Correlation Analysis
WITH d AS (
    SELECT CAST(temp AS REAL)           AS t,
           CAST(traffic_volume AS REAL) AS v
    FROM traffic
    WHERE CAST(temp AS REAL) > 0
),
m AS (
    SELECT AVG(t) AS mt, AVG(v) AS mv FROM d
)
SELECT ROUND(
         SUM((t - mt) * (v - mv)) /
         (sqrt(SUM((t - mt) * (t - mt))) * sqrt(SUM((v - mv) * (v - mv)))),
       4) AS correlation_temp_traffic
FROM d, m; 


-- Task 3.1: Basic probabilities
SELECT
    AVG(CASE WHEN CAST(traffic_volume AS INTEGER) > 5500 THEN 1.0 ELSE 0 END) AS p_congestion,
    AVG(CASE WHEN weather_main = 'Clear' THEN 1.0 ELSE 0 END)                 AS p_clear,
    AVG(CASE WHEN CAST(traffic_volume AS INTEGER) > 5500
              AND weather_main = 'Clear' THEN 1.0 ELSE 0 END)                 AS p_congestion_and_clear
FROM traffic;

-- Task 3.2: Conditional probabilities
-- P(Clear Weather | Congestion), P(High Temperature > 292K | Congestion)
SELECT
    AVG(CASE WHEN weather_main = 'Clear' THEN 1.0 ELSE 0 END)   AS p_clear_given_congestion,
    AVG(CASE WHEN CAST(temp AS REAL) > 292 THEN 1.0 ELSE 0 END) AS p_hightemp_given_congestion
FROM traffic
WHERE CAST(traffic_volume AS INTEGER) > 5500;

-- A = Congestion, B = Clear Weather
WITH p AS (
    SELECT
        AVG(CASE WHEN CAST(traffic_volume AS INTEGER) > 5500 THEN 1.0 ELSE 0 END) AS p_a,
        AVG(CASE WHEN weather_main = 'Clear' THEN 1.0 ELSE 0 END)                 AS p_b,
        AVG(CASE WHEN CAST(traffic_volume AS INTEGER) > 5500
                  AND weather_main = 'Clear' THEN 1.0 ELSE 0 END)                 AS p_a_and_b
    FROM traffic
)
SELECT p_a_and_b,
       p_a * p_b             AS p_a_times_p_b,
       p_a_and_b - p_a * p_b AS difference
FROM p;

-- Odds ratio of congestion, Clear vs Cloudy weather
WITH counts AS (
    SELECT weather_main,
           SUM(CASE WHEN CAST(traffic_volume AS INTEGER) >  5500 THEN 1 ELSE 0 END) AS congested,
           SUM(CASE WHEN CAST(traffic_volume AS INTEGER) <= 5500 THEN 1 ELSE 0 END) AS not_congested
    FROM traffic
    WHERE weather_main IN ('Clear', 'Clouds')
    GROUP BY weather_main
)
SELECT
    (SELECT 1.0 * congested / not_congested FROM counts WHERE weather_main = 'Clear')  AS odds_clear,
    (SELECT 1.0 * congested / not_congested FROM counts WHERE weather_main = 'Clouds') AS odds_cloudy,
    (SELECT 1.0 * congested / not_congested FROM counts WHERE weather_main = 'Clear')
  / (SELECT 1.0 * congested / not_congested FROM counts WHERE weather_main = 'Clouds') AS odds_ratio;