"""Resident AUV Research Project: Health-Belief-Conditioned Return-Certified Replanning."""

import os
import sys

# Ensure vendor directory is in sys.path if present
_root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_vendor_dir = os.path.join(_root_dir, "vendor")
if os.path.exists(_vendor_dir) and _vendor_dir not in sys.path:
    sys.path.insert(0, _vendor_dir)
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)

# Ensure CasADi DLLs can be located on Windows Python 3.8+
_casadi_dir = os.path.join(_vendor_dir, "casadi")
if os.path.exists(_casadi_dir):
    os.environ["CASADI_PLUGIN_SEARCH_PATH"] = _casadi_dir
    os.environ["CASADIPATH"] = _casadi_dir
    if _casadi_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _casadi_dir + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(_casadi_dir)
        except Exception:
            pass

__version__ = "1.0.0"
