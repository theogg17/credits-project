-- psql parameters: snapshot_id and row_no. Use only in the private research database.
SELECT m.created_at, s.source_sha256, s.feature_version, p.row_no,
       m.model_version, p.run_id, p.probability, p.points
FROM heloc.prediction p
JOIN heloc.model_run m USING (run_id, snapshot_id)
JOIN heloc.snapshot s USING (snapshot_id)
WHERE p.snapshot_id = :'snapshot_id' AND p.row_no = :row_no
ORDER BY m.created_at;
