-- Aggregate checks. Execute after the load in a PostgreSQL client.
SELECT snapshot_id, partition, count(*) AS records
FROM heloc.feature
GROUP BY snapshot_id, partition
ORDER BY snapshot_id, partition;

SELECT m.created_at, p.*
FROM heloc.performance p
JOIN heloc.model_run m USING (run_id, snapshot_id)
ORDER BY m.created_at;

-- A completed run must cover every test row exactly once. Expect zero rows.
SELECT m.run_id, count(*) AS missing_predictions
FROM heloc.model_run m
JOIN heloc.feature f USING (snapshot_id)
LEFT JOIN heloc.prediction p USING (run_id, snapshot_id, row_no)
WHERE f.partition = 'test' AND p.run_id IS NULL
GROUP BY m.run_id;
