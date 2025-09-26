#!/usr/bin/env python3
"""
Deployment script for Natural Disaster Prediction System
Run this to verify the system is ready for production
"""
import os
import sys
import importlib.util

def check_requirements():
    """Check if all required packages are installed"""
    required_packages = [
        'flask', 'flask_cors', 'pandas', 'numpy', 'sklearn', 'joblib'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"❌ Missing required packages: {', '.join(missing)}")
        print("📦 Install with: pip install -r requirements.txt")
        return False
    
    print("✅ All required packages are installed")
    return True

def check_models():
    """Check if all model files exist"""
    model_files = [
        'models/earthquake_model.pkl',
        'models/flood_prediction_model.joblib',
        'models/tsunami_model.pkl', 
        'models/hurricane_prediction_model.joblib'
    ]
    
    missing = []
    for model_file in model_files:
        if not os.path.exists(model_file):
            missing.append(model_file)
    
    if missing:
        print(f"❌ Missing model files: {', '.join(missing)}")
        return False
    
    print("✅ All model files are present")
    return True

def check_templates():
    """Check if templates exist"""
    if not os.path.exists('templates/index.html'):
        print("❌ Missing template file: templates/index.html")
        return False
    
    print("✅ Template files are present")
    return True

def main():
    print("🚀 NATURAL DISASTER PREDICTION SYSTEM")
    print("🔍 Production Deployment Check")
    print("=" * 50)
    
    checks = [
        ("📦 Dependencies", check_requirements),
        ("🤖 ML Models", check_models),
        ("🌐 Templates", check_templates)
    ]
    
    all_passed = True
    for name, check_func in checks:
        print(f"\n{name}:")
        if not check_func():
            all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("🎉 SYSTEM READY FOR PRODUCTION!")
        print("🚀 Run: python api.py")
        print("🌐 Access: http://127.0.0.1:5000")
        print("\n📊 Available Models:")
        print("  • 🌍 Earthquake Prediction")
        print("  • 🌊 Flood Risk Assessment") 
        print("  • 🌊 Tsunami Detection")
        print("  • 🌀 Hurricane Classification")
    else:
        print("❌ DEPLOYMENT CHECK FAILED")
        print("🔧 Please fix the issues above before deploying")
        sys.exit(1)

if __name__ == "__main__":
    main()