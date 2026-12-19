from flask import Flask, jsonify
from flask_cors import CORS
from flask_migrate import Migrate
from sqlalchemy import text
from .config import Config
from .models import db
from .models.models import Topic, Question
from .routes import topic_bp, quiz_bp, api_bp 
import os

migrate = Migrate()

def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)
    
    # Initialize extensions


    # Check if ALLOWED_ORIGINS environment variable exists
    if os.getenv('ALLOWED_ORIGINS'):
        # Get allowed origins from environment variable
        allowed_origins = os.getenv('ALLOWED_ORIGINS').split(',')
        # Initialize CORS with specific origins
        CORS(app, origins=allowed_origins)
    else:
        # Use default behavior (allow all origins)
        CORS(app)
    
    db.init_app(app)
    migrate.init_app(app, db)
    
    # Register blueprints
    app.register_blueprint(topic_bp)
    app.register_blueprint(quiz_bp)
    app.register_blueprint(api_bp)

    @app.route('/api/health', methods=['GET'])
    def health():
        return jsonify({'status': 'ok'}), 200

    @app.route('/api/ready', methods=['GET'])
    def ready():
        try:
            db.session.execute(text('SELECT 1'))
            return jsonify({'status': 'ready', 'database': 'connected'}), 200
        except Exception:
            return jsonify({'status': 'not_ready', 'database': 'disconnected'}), 503

    return app
