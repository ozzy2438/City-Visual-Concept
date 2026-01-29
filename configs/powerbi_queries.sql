-- Power BI Direct Query: recent inspection results
SELECT
    c.request_id,
    c.timestamp,
    c.defect_score,
    c.confidence,
    c.severity,
    c.action_class,
    c.asset_type,
    c.location,
    ARRAY_LENGTH(c.anomaly_regions) AS anomaly_count,
    c._ts AS cosmos_timestamp
FROM c
WHERE c.timestamp >= @StartDate
  AND c.timestamp <= @EndDate
ORDER BY c.timestamp DESC;

-- Daily summary by asset type
SELECT
    SUBSTRING(c.timestamp, 0, 10) AS date,
    c.asset_type,
    COUNT(1) AS total_inspections,
    AVG(c.defect_score) AS avg_score,
    SUM(CASE WHEN c.severity = 'critical' THEN 1 ELSE 0 END) AS critical_count,
    SUM(CASE WHEN c.severity = 'high' THEN 1 ELSE 0 END) AS high_count
FROM c
GROUP BY SUBSTRING(c.timestamp, 0, 10), c.asset_type;

-- Top anomalous images
SELECT TOP 10
    c.request_id,
    c.defect_score,
    c.severity,
    c.heatmap_path,
    c.asset_type,
    c.location,
    c.timestamp
FROM c
WHERE c.defect_score > 60
ORDER BY c.defect_score DESC;
