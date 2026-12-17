# Entry point kept as main.py because the deployed Streamlit app is configured to start from this file.
# The app itself lives in app.py.
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("app.py")), run_name="__main__")
