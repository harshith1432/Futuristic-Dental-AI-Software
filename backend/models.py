from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from sqlalchemy.dialects.postgresql import JSON

db = SQLAlchemy()

class User(db.Model, UserMixin):
    __tablename__ = 'users'
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True, nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), default='user') # 'user' or 'admin'
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    scans = db.relationship('DentalScan', backref='user', lazy=True, cascade='all, delete-orphan')
    health_history = db.relationship('HealthHistory', backref='user', lazy=True, cascade='all, delete-orphan')

class DentalScan(db.Model):
    __tablename__ = 'dental_scans'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    image_url = db.Column(db.String(255), nullable=False)
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)

    prediction = db.relationship('AIPrediction', backref='scan', uselist=False, lazy=True, cascade='all, delete-orphan')

class AIPrediction(db.Model):
    __tablename__ = 'ai_predictions'
    id = db.Column(db.Integer, primary_key=True)
    scan_id = db.Column(db.Integer, db.ForeignKey('dental_scans.id'), nullable=False)
    stage = db.Column(db.Integer, nullable=False) # 0 to 4
    confidence_score = db.Column(db.Float, nullable=False)
    detected_condition = db.Column(db.String(100), nullable=False)
    bounding_box_data = db.Column(JSON, nullable=True) # For UI highlighting
    analyzed_at = db.Column(db.DateTime, default=datetime.utcnow)

    report = db.relationship('Report', backref='prediction', uselist=False, lazy=True, cascade='all, delete-orphan')

class Report(db.Model):
    __tablename__ = 'reports'
    id = db.Column(db.Integer, primary_key=True)
    prediction_id = db.Column(db.Integer, db.ForeignKey('ai_predictions.id'), nullable=False)
    severity_level = db.Column(db.String(50), nullable=False)
    risk_level = db.Column(db.String(50), nullable=False)
    explanation = db.Column(db.Text, nullable=False)
    recommended_action = db.Column(db.Text, nullable=False)
    daily_care_plan = db.Column(JSON, nullable=True)
    generated_at = db.Column(db.DateTime, default=datetime.utcnow)

    history_entry = db.relationship('HealthHistory', backref='report', uselist=False, lazy=True, cascade='all, delete-orphan')

class HealthHistory(db.Model):
    __tablename__ = 'health_history'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    report_id = db.Column(db.Integer, db.ForeignKey('reports.id'), nullable=False)
    recorded_at = db.Column(db.DateTime, default=datetime.utcnow)

class AdminLog(db.Model):
    __tablename__ = 'admin_logs'
    id = db.Column(db.Integer, primary_key=True)
    admin_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True)
    action_description = db.Column(db.Text, nullable=False)
    logged_at = db.Column(db.DateTime, default=datetime.utcnow)
