#!/usr/bin/env python3

import os
import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.api.main import app

if __name__ == "__main__":
    import uvicorn
    
    print("🚀 Starting FinRAG Agent Investment System...")
    print("📦 Loading configuration...")
    
    if not os.path.exists('.env'):
        print("⚠️  Warning: .env file not found. Copying from .env")
        import shutil
        shutil.copy('.env', '.env')
    
    if not os.path.exists('data/documents'):
        os.makedirs('data/documents')
    
    print("🌐 Starting server on http://localhost:8000")
    print("📖 API docs available at http://localhost:8000/docs")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
