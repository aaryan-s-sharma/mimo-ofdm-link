"""Regenerate every figure in figures/ (about 1-2 minutes)."""
import runpy
from pathlib import Path

for s in sorted(Path(__file__).parent.glob("s[0-9]_*.py")):
    print(f"\n=== {s.stem}")
    runpy.run_path(str(s), run_name="__main__")
