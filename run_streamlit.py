"""
Streamlit Deployment Script
Run this script to launch the Streamlit web application
"""

import subprocess
import sys
import os

def run_streamlit():
    """Run the Streamlit application"""
    try:
        # Change to the src/deployment directory
        os.chdir('src/deployment')
        
        # Run streamlit app
        subprocess.run([
            sys.executable, '-m', 'streamlit', 'run', 'streamlit_app.py',
            '--server.port', '8501',
            '--server.address', 'localhost'
        ])
    except Exception as e:
        print(f"Error running Streamlit: {e}")

if __name__ == "__main__":
    run_streamlit()
