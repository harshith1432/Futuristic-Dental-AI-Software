import os
import sys

# Add the parent directory of backend to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

# Load env variables
load_dotenv()

from backend.models import db, User, DentalScan, AIPrediction, Report, HealthHistory, AdminLog
from backend.ai_model import analyze_dental_image

app = Flask(__name__, template_folder='../frontend/templates', static_folder='../frontend/static')

app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'default-dev-key')
app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DATABASE_URL')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'frontend', 'static', 'images', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

db.init_app(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Ensure tables are created
with app.app_context():
    db.create_all()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        if user:
            flash('Username already exists.')
            return redirect(url_for('register'))
            
        hashed_password = generate_password_hash(password, method='pbkdf2:sha256')
        # Simple hack to make the first user admin if the username is 'admin'
        role = 'admin' if username.lower() == 'admin' else 'user'
        new_user = User(username=username, email=email, password_hash=hashed_password, role=role)
        db.session.add(new_user)
        db.session.commit()
        
        login_user(new_user)
        return redirect(url_for('dashboard'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password_hash, password):
            login_user(user)
            return redirect(url_for('dashboard'))
        else:
            flash('Login failed. Check username and password.')
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    if current_user.role == 'admin':
        return redirect(url_for('admin_dashboard'))
    scans = DentalScan.query.filter_by(user_id=current_user.id).order_by(DentalScan.uploaded_at.desc()).all()
    
    # Simple history stats
    history = HealthHistory.query.filter_by(user_id=current_user.id).all()
    return render_template('dashboard.html', scans=scans, history_count=len(history))

@app.route('/scan', methods=['GET', 'POST'])
@login_required
def scan():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('No selected file')
            return redirect(request.url)
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Run AI Model first to validate
            try:
                ai_result = analyze_dental_image(filepath)
            except ValueError as e:
                flash(f"AI Detection Failed: {str(e)}")
                if os.path.exists(filepath):
                    os.remove(filepath)
                return redirect(url_for('scan'))
                
            # Save scan record
            new_scan = DentalScan(user_id=current_user.id, image_url=f"/static/images/uploads/{filename}")
            db.session.add(new_scan)
            db.session.commit()
            
            # Save AI Prediction
            prediction = AIPrediction(
                scan_id=new_scan.id,
                stage=ai_result['stage'],
                confidence_score=ai_result['confidence'],
                detected_condition=ai_result['condition'],
                bounding_box_data=ai_result['bounding_box']
            )
            db.session.add(prediction)
            db.session.commit()
            
            # Save Report
            report = Report(
                prediction_id=prediction.id,
                severity_level=ai_result['severity'],
                risk_level=ai_result['risk'],
                explanation=ai_result['explanation'],
                recommended_action=ai_result['action'],
                daily_care_plan=ai_result['care_plan']
            )
            db.session.add(report)
            db.session.commit()
            
            # Save History
            history = HealthHistory(user_id=current_user.id, report_id=report.id)
            db.session.add(history)
            db.session.commit()
            
            return redirect(url_for('report', report_id=report.id))
            
    return render_template('scan.html')

@app.route('/report/<int:report_id>')
@login_required
def report(report_id):
    report_data = Report.query.get_or_404(report_id)
    prediction = AIPrediction.query.get(report_data.prediction_id)
    scan_data = DentalScan.query.get(prediction.scan_id)
    if scan_data.user_id != current_user.id and current_user.role != 'admin':
        flash('Unauthorized.')
        return redirect(url_for('dashboard'))
    
    return render_template('report.html', report=report_data, prediction=prediction, scan=scan_data)

@app.route('/admin')
@login_required
def admin_dashboard():
    if current_user.role != 'admin':
        flash('Unauthorized access.')
        return redirect(url_for('dashboard'))
    users = User.query.all()
    scans = DentalScan.query.all()
    return render_template('admin.html', users=users, scans=scans)

if __name__ == '__main__':
    # Start the app
    app.run(debug=True, port=5000)
