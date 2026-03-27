# conftest.py
# -----------
# Pytest configuration file — must live at the repo root.
#
# Purpose: adds the repo root directory to sys.path so that pytest can
# resolve top-level packages (env/, data/, config.py) regardless of which
# directory you run pytest from.
#
# This is the standard fix for:
#   ModuleNotFoundError: No module named 'env'
# when running:
#   pytest tests/test_env.py
# from the repo root.

import sys
import os

# Insert the repo root (the directory this file lives in) at the front of
# sys.path so our local packages take precedence over any installed packages
# with the same name.
sys.path.insert(0, os.path.dirname(__file__))