-- MySQL schema of the review backend. The backend creates these tables itself
-- on start-up (SQLAlchemy create_all); this file is for reference or for
-- creating them by hand, e.g.  mysql -u USER -p review_nlp < sql/schema.sql

CREATE DATABASE IF NOT EXISTS review_nlp CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE review_nlp;

CREATE TABLE IF NOT EXISTS review_analyses (
    id                 BIGINT       NOT NULL AUTO_INCREMENT,
    created_at         DATETIME     NOT NULL,                -- UTC
    review_text        TEXT         NOT NULL,
    stars_given        SMALLINT     NULL,                    -- stars the customer gave, if entered
    predicted_rating   SMALLINT     NULL,                    -- 1-5, read from the text
    expected_rating    FLOAT        NULL,                    -- probability-weighted rating
    rating_discrepancy BOOL         NOT NULL,                -- |stars - predicted| >= 2
    feedback_type      VARCHAR(16)  NULL,                    -- positive / negative / mixed
    sentiment_compound FLOAT        NULL,
    primary_department VARCHAR(40)  NULL,
    departments        VARCHAR(255) NOT NULL,                -- pipe-separated
    issues             VARCHAR(512) NOT NULL,                -- pipe-separated issue keys
    model_version      VARCHAR(32)  NULL,
    analysis           JSON         NOT NULL,                -- full model output
    PRIMARY KEY (id),
    INDEX ix_review_analyses_created_at (created_at),
    INDEX ix_review_analyses_feedback_type (feedback_type),
    INDEX ix_review_analyses_primary_department (primary_department)
);

CREATE TABLE IF NOT EXISTS review_departments (
    id          BIGINT      NOT NULL AUTO_INCREMENT,
    analysis_id BIGINT      NOT NULL,
    department  VARCHAR(40) NOT NULL,
    probability FLOAT       NULL,
    sentiment   FLOAT       NULL,
    is_primary  BOOL        NOT NULL,
    PRIMARY KEY (id),
    INDEX ix_review_departments_analysis_id (analysis_id),
    INDEX ix_review_departments_department (department),
    FOREIGN KEY (analysis_id) REFERENCES review_analyses (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS review_issues (
    id          BIGINT      NOT NULL AUTO_INCREMENT,
    analysis_id BIGINT      NOT NULL,
    issue_key   VARCHAR(40) NOT NULL,
    label       VARCHAR(80) NOT NULL,
    department  VARCHAR(40) NOT NULL,
    confidence  FLOAT       NULL,
    source      VARCHAR(40) NOT NULL,                        -- rules / model / rules+model
    evidence    TEXT        NULL,                            -- clause the issue was found in
    PRIMARY KEY (id),
    INDEX ix_review_issues_analysis_id (analysis_id),
    INDEX ix_review_issues_issue_key (issue_key),
    FOREIGN KEY (analysis_id) REFERENCES review_analyses (id) ON DELETE CASCADE
);

-- Example: complaints per department and issue
-- SELECT i.department, i.label, COUNT(*) AS n
-- FROM review_issues i GROUP BY i.department, i.label ORDER BY n DESC;
