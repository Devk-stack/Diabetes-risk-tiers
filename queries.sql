-- name: tier_summary
-- Outcomes and clinical profile by model risk tier
SELECT risk_tier, count(*) AS patients, sum(diabetic) AS diabetic_cases,
       round(100.0*sum(diabetic)/count(*),1) AS prevalence_pct,
       round(avg(glucose),0) AS avg_glucose, round(avg(bmi),1) AS avg_bmi, round(avg(age),1) AS avg_age
FROM scored GROUP BY risk_tier ORDER BY min(risk_rank);

-- name: capture
-- Cumulative share of diabetic cases reached if outreach covers the top-N% highest-risk patients
WITH r AS (SELECT diabetic, row_number() OVER (ORDER BY prob DESC) AS rk, count(*) OVER () AS n, sum(diabetic) OVER () AS tot FROM scored)
SELECT pct_covered, round(100.0*sum(diabetic) FILTER (WHERE rk <= n*pct_covered/100.0)/max(tot),1) AS cases_reached_pct
FROM r, (SELECT unnest([10,20,30,40,50,60,70,80,90,100]) AS pct_covered) p GROUP BY pct_covered ORDER BY pct_covered;
