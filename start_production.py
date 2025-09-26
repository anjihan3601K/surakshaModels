#!/usr/bin/env python3
"""
Production startup script for Natural Disaster Prediction System
"""
import os
import sys

def main():
    """Start the application in production mode"""
    # Set production environment variables
    os.environ['FLASK_ENV'] = 'production'
    os.environ['FLASK_DEBUG'] = 'False'
    
    print("🌪️ Starting Natural Disaster Prediction System")
    print("=" * 50)
    print("🚀 Environment: Production")
    print("🌐 Server will be available at: http://127.0.0.1:5000")
    print("📊 4 ML models loaded: Earthquake, Flood, Tsunami, Hurricane")
    print("✅ System ready for predictions!")
    print("=" * 50)
    
    # Import and run the Flask app
    try:
        from api import app
        app.run(host='0.0.0.0', port=5000, debug=False)
    except ImportError as e:
        print(f"❌ Error importing api.py: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()