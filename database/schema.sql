-- database/schema.sql

-- Drop tables if they exist to start fresh
DROP TABLE IF EXISTS health_history CASCADE;
DROP TABLE IF EXISTS reports CASCADE;
DROP TABLE IF EXISTS ai_predictions CASCADE;
DROP TABLE IF EXISTS dental_scans CASCADE;
DROP TABLE IF EXISTS "users" CASCADE;
DROP TABLE IF EXISTS admin_logs CASCADE;

-- Users Table
CREATE TABLE "users" (
    id SERIAL PRIMARY KEY,
    username VARCHAR(100) UNIQUE NOT NULL,
    email VARCHAR(150) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    role VARCHAR(20) DEFAULT 'user', -- 'user' or 'admin'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Dental Scans Table
CREATE TABLE dental_scans (
    id SERIAL PRIMARY KEY,
    user_id INTEGER REFERENCES "users"(id) ON DELETE CASCADE,
    image_url VARCHAR(255) NOT NULL,
    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- AI Predictions Table
CREATE TABLE ai_predictions (
    id SERIAL PRIMARY KEY,
    scan_id INTEGER REFERENCES dental_scans(id) ON DELETE CASCADE,
    stage INTEGER NOT NULL, -- 0 to 4
    confidence_score DECIMAL(5, 2) NOT NULL,
    detected_condition VARCHAR(100) NOT NULL,
    bounding_box_data JSON, -- For highlighting issues
    analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Reports Table
CREATE TABLE reports (
    id SERIAL PRIMARY KEY,
    prediction_id INTEGER REFERENCES ai_predictions(id) ON DELETE CASCADE,
    severity_level VARCHAR(50) NOT NULL,
    risk_level VARCHAR(50) NOT NULL,
    explanation TEXT NOT NULL,
    recommended_action TEXT NOT NULL,
    daily_care_plan JSON, -- JSON containing brushing, flossing, mouthwash recommendations
    generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Health History Table
CREATE TABLE health_history (
    id SERIAL PRIMARY KEY,
    user_id INTEGER REFERENCES "users"(id) ON DELETE CASCADE,
    report_id INTEGER REFERENCES reports(id) ON DELETE CASCADE,
    recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Admin Logs Table
CREATE TABLE admin_logs (
    id SERIAL PRIMARY KEY,
    admin_id INTEGER REFERENCES "users"(id) ON DELETE SET NULL,
    action_description TEXT NOT NULL,
    logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
