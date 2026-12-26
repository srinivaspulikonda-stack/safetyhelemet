-- Safety Helmet Detection and Monitoring System
-- MySQL 8.0+ Schema DDL
-- Matches SQLAlchemy models and Alembic migration 0001_initial_schema.py

CREATE DATABASE IF NOT EXISTS safety_helmet_detection
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE safety_helmet_detection;

CREATE TABLE IF NOT EXISTS admins (
  id INT NOT NULL AUTO_INCREMENT,
  username VARCHAR(50) NOT NULL,
  email VARCHAR(255) NOT NULL,
  hashed_password VARCHAR(255) NOT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  UNIQUE KEY uq_admins_username (username),
  UNIQUE KEY uq_admins_email (email),
  INDEX idx_admins_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS detection_records (
  id INT NOT NULL AUTO_INCREMENT,
  detection_type VARCHAR(30) NOT NULL COMMENT 'Image | Video | Live Camera',
  total_workers INT NOT NULL DEFAULT 0,
  helmet_count INT NOT NULL DEFAULT 0,
  no_helmet_count INT NOT NULL DEFAULT 0,
  compliance_percentage DECIMAL(5, 2) NOT NULL DEFAULT 0.00,
  violation_status VARCHAR(30) NOT NULL DEFAULT 'No Workers Detected' COMMENT 'Compliant | Violation | No Workers Detected',
  original_file_path VARCHAR(512) NULL,
  processed_file_path VARCHAR(512) NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  INDEX idx_detection_records_created_at (created_at),
  INDEX idx_detection_records_type (detection_type),
  INDEX idx_detection_records_status (violation_status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS safety_alerts (
  id INT NOT NULL AUTO_INCREMENT,
  detection_id INT NOT NULL,
  alert_message VARCHAR(255) NOT NULL,
  alert_status VARCHAR(20) NOT NULL DEFAULT 'Pending' COMMENT 'Pending | Reviewed | Resolved',
  captured_image_path VARCHAR(512) NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  INDEX idx_safety_alerts_detection_id (detection_id),
  INDEX idx_safety_alerts_status (alert_status),
  INDEX idx_safety_alerts_created_at (created_at),
  CONSTRAINT fk_safety_alerts_detection
    FOREIGN KEY (detection_id) REFERENCES detection_records (id)
    ON DELETE CASCADE
    ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS vehicle_captures (
  id INT NOT NULL AUTO_INCREMENT,
  detection_id INT NULL,
  alert_id INT NULL,
  source_type VARCHAR(30) NOT NULL COMMENT 'Image | Video | Live Camera',
  vehicle_type VARCHAR(30) NOT NULL DEFAULT 'Motorcycle' COMMENT 'Motorcycle',
  confidence DECIMAL(5, 2) NOT NULL DEFAULT 0.00,
  plate_number VARCHAR(32) NULL,
  plate_crop_source VARCHAR(40) NULL COMMENT 'plate_detector | bike_rear_crop',
  fine_status VARCHAR(30) NOT NULL DEFAULT 'Pending Review' COMMENT 'Pending Review | Fine Filed | Dismissed',
  fine_notes VARCHAR(255) NULL,
  captured_image_path VARCHAR(512) NULL,
  cropped_image_path VARCHAR(512) NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  INDEX idx_vehicle_captures_created_at (created_at),
  INDEX idx_vehicle_captures_source_type (source_type),
  INDEX idx_vehicle_captures_vehicle_type (vehicle_type),
  INDEX idx_vehicle_captures_detection_id (detection_id),
  INDEX idx_vehicle_captures_alert_id (alert_id),
  CONSTRAINT fk_vehicle_captures_detection
    FOREIGN KEY (detection_id) REFERENCES detection_records (id)
    ON DELETE CASCADE
    ON UPDATE CASCADE,
  CONSTRAINT fk_vehicle_captures_alert
    FOREIGN KEY (alert_id) REFERENCES safety_alerts (id)
    ON DELETE SET NULL
    ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
