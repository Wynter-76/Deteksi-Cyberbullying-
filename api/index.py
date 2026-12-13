import os
import sys

UAS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if UAS_ROOT not in sys.path:
    sys.path.insert(0, UAS_ROOT)

from app.app import app  # noqa: E402,F401
