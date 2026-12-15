import pathlib
import sys

IV = pathlib.Path(__file__).resolve().parents[1]
if str(IV) not in sys.path:
    sys.path.insert(0, str(IV))
