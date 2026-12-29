import os
import sys
from datetime import datetime
from flask import Flask, jsonify, request, render_template, redirect, url_for, flash
from flask_cors import CORS
from flask_admin import Admin
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from utilities.auth_utility import hash_password,verify_password
from flask_session import Session
from werkzeug.middleware.proxy_fix import ProxyFix
from utilities.rate_limit import limiter, limit_failed_logins



# import your models and admin views
from db.models import db,migrate, User, Sample, SampleAnnotation, PatientAnnotation, UserRole, Patient, UserActivityLog
from admin_views import UserAdmin, SampleAdmin, SampleAnnotationAdmin, PatientAnnotationAdmin, AuthIndexView, PatientAdmin, ModelProcessingView, UserActivityLogAdmin

# blueprint(s)
try:
    from api_prefix import api_bp
except ImportError:
    api_bp = None

# processing_route.py removed - functionality moved to admin_views.py

# config from env
SQL_URI = os.environ.get("SQL_URI", "sqlite:///test.db")
FRONTEND_URL = os.environ.get("FRONTEND_URL", "sqlite:///test.db")
SECRET_KEY = os.environ.get("SECRET_KEY")
if not SECRET_KEY:
    raise RuntimeError("SECRET_KEY is not set. Add a long random value to .env.")

ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD")


def create_app():
    app = Flask(__name__, template_folder="templates")
    # Take the client address from the last X-Forwarded-For entry, the one nginx adds.
    # Callers could fake it by skipping nginx, so docker-compose.yml opens the port to
    # this machine only.
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=0)
    # keep the simple CORS config as before
    CORS(app, origins=[FRONTEND_URL])

    # core config
    app.config["SECRET_KEY"] = SECRET_KEY
    app.config["SQLALCHEMY_DATABASE_URI"] = SQL_URI
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    # The database closes idle connections, so check each one before use
    app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {"pool_pre_ping": True, "pool_recycle": 300}
    
    # Session configuration for better debugging
    app.config['SESSION_COOKIE_HTTPONLY'] = True
    app.config['SESSION_PERMANENT'] = True
    app.config['PERMANENT_SESSION_LIFETIME'] = 3600  # 1 hour session lifetime
    
    # Server-side session storage for multiple workers
    app.config['SESSION_TYPE'] = 'sqlalchemy'
    app.config['SESSION_SQLALCHEMY'] = db
    app.config['SESSION_SQLALCHEMY_TABLE'] = 'sessions'

    
    

    limiter.init_app(app)
    # Exempt OPTIONS requests from rate limiting
    limiter.request_filter(lambda: request.method == 'OPTIONS')
    # The admin page polls this every 5 seconds, more often than the hourly limit allows
    limiter.request_filter(lambda: request.path == '/admin/modelprocessing/status-api')

    @app.errorhandler(429)
    def too_many_requests(error):
        if request.path.startswith('/api/'):
            return jsonify({'message': 'Too many requests. Please try again later.'}), 429
        return error

    # initialize DB
    db.init_app(app)
    migrate.init_app(app, db)
    # Initialize server-side sessions (after db.init_app)
    with app.app_context():
        try:
            Session(app)
            print("✅ Server-side sessions initialized")
        except Exception as e:
            print(f"⚠️  Session initialization failed: {e}")
            # Fallback to basic sessions
            app.config['SESSION_TYPE'] = 'filesystem'
    with app.app_context():
        # Ensure AWS infrastructure is ready
        print("🔧 Checking AWS infrastructure...", flush=True)
        
        # Check S3 bucket and CORS
        print("🔧 Checking S3 bucket and CORS configuration...", flush=True)
        bucket_name = os.environ.get('S3_BUCKET_NAME', 'NOT_SET')
        print(f"🔧 S3_BUCKET_NAME env var: {bucket_name}", flush=True)
        
        try:
            from utilities.aws_utility import ensure_bucket_cors
            print("🔧 Importing ensure_bucket_cors successful", flush=True)
            print(f"🔧 Calling ensure_bucket_cors() for bucket: {bucket_name}", flush=True)
            bucket_result = ensure_bucket_cors()
            print(f"🔧 ensure_bucket_cors() returned: {bucket_result}", flush=True)
            if bucket_result:
                print("✅ S3 bucket exists and CORS is configured", flush=True)
            else:
                print("⚠️  S3 bucket setup may have issues", flush=True)
        except Exception as e:
            print(f"❌ Could not initialize S3 bucket: {e}", flush=True)
            import traceback
            print(f"❌ Full traceback: {traceback.format_exc()}", flush=True)
        
        # Check SQS queue
        print("🔧 Checking SQS queue...", flush=True)
        try:
            from sqs_processor import ensure_sqs_queue
            queue_url = ensure_sqs_queue()
            if queue_url:
                print(f"✅ SQS queue exists/created: {queue_url}", flush=True)
            else:
                print("❌ Failed to create/access SQS queue", flush=True)
        except Exception as e:
            print(f"❌ Could not initialize SQS queue: {e}", flush=True)
            import traceback
            print(f"❌ Full traceback: {traceback.format_exc()}", flush=True)
        
        print("🔧 AWS infrastructure check complete", flush=True)
        
        # Create database tables
        print("� Creating database tables...", flush=True)
        try:
            # db.drop_all()
            # db.create_all()
            print("✅ Database tables created successfully", flush=True)
        except Exception as e:
            print(f"❌ Error creating database tables: {e}", flush=True)
            raise
        
        # seed super admin user if env vars present
        if ADMIN_EMAIL and ADMIN_PASSWORD:
            try: 
                print("seeding admin", flush=True)
                existing = db.session.execute(db.select(User).filter_by(email=ADMIN_EMAIL)).scalar()
                if not existing:
                    print(f"Seeding admin user: {ADMIN_EMAIL}", flush=True)
                    hashed = hash_password(ADMIN_PASSWORD)
                    admin_user = User(
                        name="Super Admin",
                        email=ADMIN_EMAIL,
                        password=hashed,
                        role=UserRole.ADMIN,
                        hospital="NA",
                        location="NA"
                    )
                    db.session.add(admin_user)
                    db.session.commit()
                    print("Admin user created.", flush=True)
                else:
                    print("Admin user already exists.", flush=True)
            except Exception as e:
                print(f"⚠️  Warning: Could not seed admin user: {e}", flush=True)
                # Don't fail the application if seeding fails
                db.session.rollback()

    # --- Flask-Login setup ---
    login_manager = LoginManager()
    login_manager.init_app(app)
    login_manager.login_view = "admin_login"
    login_manager.login_message = "Please log in to access this page."
    login_manager.login_message_category = "info"

    @login_manager.user_loader
    def load_user(user_id):
        return db.session.get(User, str(user_id))

    # ----------------- ADMIN LOGIN -----------------
    @app.route("/admin/login", methods=["GET", "POST"])
    @limit_failed_logins(lambda response: response.status_code == 200)  # Success redirects
    def admin_login():
        if current_user.is_authenticated and current_user.role == UserRole.ADMIN:
            return redirect("/admin")

        if request.method == "POST":
            email = request.form.get("email", "").strip()
            password = request.form.get("password", "")

            if not email or not password:
                flash("Please enter both email and password", "error")
                return render_template("admin_login.html")

            user = db.session.execute(db.select(User).filter_by(email=email)).scalar()
            
            if user and user.role == UserRole.ADMIN and verify_password(password, user.password):
                login_user(user)
                flash("Login successful!", "success")
                next_page = request.args.get("next")
                return redirect(next_page) if next_page else redirect("/admin")
            else:
                flash("Invalid email or password", "error")
        
        return render_template("admin_login.html")

    @app.route("/admin/logout")
    @login_required
    def admin_logout():
        logout_user()
        flash("You have been logged out", "info")
        return redirect(url_for("admin_login"))

    # --- Setup Flask-Admin ---
    admin = Admin(app, name="Cell Annotation Admin", index_view=AuthIndexView())
    admin.add_view(UserAdmin(User, db.session, name="Users"))
    admin.add_view(PatientAdmin(Patient, db.session, name="Patients"))
    admin.add_view(SampleAdmin(Sample, db.session, name="Samples"))
    admin.add_view(SampleAnnotationAdmin(SampleAnnotation, db.session, name="Sample Annotations"))
    admin.add_view(PatientAnnotationAdmin(PatientAnnotation, db.session, name="Patient Annotations"))
    admin.add_view(UserActivityLogAdmin(UserActivityLog, db.session, name="Activity Logs"))
    admin.add_view(ModelProcessingView(name="Model Processing", endpoint="modelprocessing"))

    # register other blueprints if present
    if api_bp is not None:
        app.register_blueprint(api_bp)
    
    # Processing routes now handled by admin_views.py - no separate blueprint needed
 
    # Status of background jobs (admins only)
    @app.route('/health/background-processes')
    @login_required
    def background_processes_health():
        if current_user.role != UserRole.ADMIN:
            return {'error': 'Unauthorized'}, 403

        try:
            from process_monitor import get_background_processes
            return {
                'status': 'ok',
                'background_processes': [
                    {'pid': proc['pid'], 'age_minutes': round(proc['age_minutes'], 1)}
                    for proc in get_background_processes()
                ],
                'timestamp': datetime.utcnow().isoformat()
            }
        except Exception:
            app.logger.exception("Background process check failed")
            return {'status': 'error', 'error': 'Could not check background processes'}, 500

    # Manual cleanup endpoint for stuck processing samples
    @app.route('/admin/cleanup-stuck-samples', methods=['POST'])
    @login_required
    def cleanup_stuck_samples():
        if current_user.role != UserRole.ADMIN:
            return {'error': 'Unauthorized'}, 403
        
        try:
            from worker_manual import reset_stuck_samples, STUCK_AFTER_MINUTES
            reset_count = reset_stuck_samples()
            return {
                'status': 'success',
                'message': f'Reset {reset_count} samples that were processing for over {STUCK_AFTER_MINUTES} minutes',
                'reset_count': reset_count
            }
        except Exception:
            # The detail goes to the server log only, never to the browser
            app.logger.exception("Stuck sample cleanup failed")
            return {'status': 'error', 'message': 'Check the server log for details'}, 500

    return app

# --- Run a single initialization & return the app object ---
def run_init():
    """
    This function ensures initialization runs once (and prints flush immediately).
    We call create_app() here and return the app object.
    """
    print("INIT: Starting application initialization...", flush=True)
    app_obj = create_app()
    print("INIT: Application initialization finished.", flush=True)
    return app_obj


# create app via init function (this runs at import time)

# Useful for local/dev runs: start the Flask dev server
app = run_init()

def main():

    print("▶️ Starting dev server on 0.0.0.0:8000", flush=True)
    app.run(host="0.0.0.0", port=8000, debug=False)
