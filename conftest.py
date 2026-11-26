import os
import sys

_cur_dir = os.path.dirname(os.path.abspath(__file__))
_vendor = os.path.join(_cur_dir, "vendor")
if os.path.exists(_vendor) and _vendor not in sys.path:
    sys.path.insert(0, _vendor)
if _cur_dir not in sys.path:
    sys.path.insert(0, _cur_dir)
