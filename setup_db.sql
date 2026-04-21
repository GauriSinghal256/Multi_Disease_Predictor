-- ============================================================
--  MediScan — MySQL Setup Script
--  Run this ONCE to create the database and tables
-- ============================================================

-- 1. Create the database
CREATE DATABASE IF NOT EXISTS mediscan;
USE mediscan;

-- 2. Predictions table — stores every prediction made
CREATE TABLE IF NOT EXISTS predictions (
    id            INT AUTO_INCREMENT PRIMARY KEY,
    disease       VARCHAR(50)    NOT NULL,          -- 'diabetes', 'heart', 'cancer'
    input_data    TEXT           NOT NULL,          -- JSON string of all input features
    result_label  VARCHAR(100)   NOT NULL,          -- e.g. 'Diabetic', 'No Heart Disease'
    prediction    TINYINT        NOT NULL,          -- 0 or 1
    risk_percent  FLOAT          NOT NULL,          -- e.g. 72.5
    confidence    FLOAT          NOT NULL,          -- model confidence %
    created_at    TIMESTAMP      DEFAULT CURRENT_TIMESTAMP
);

-- 3. (Optional) View to see predictions nicely
CREATE OR REPLACE VIEW prediction_summary AS
SELECT
    id,
    disease,
    result_label,
    risk_percent,
    confidence,
    created_at,
    CASE WHEN prediction = 1 THEN 'Positive' ELSE 'Negative' END AS outcome
FROM predictions
ORDER BY created_at DESC;
