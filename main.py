"""Root launcher for AUV Pipeline Project."""
import sys
from pathlib import Path

# Ensure root directory is on pythonpath
root_dir = Path(__file__).resolve().parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from auv_pipeline_project.main import main

if __name__ == "__main__":
    main()
