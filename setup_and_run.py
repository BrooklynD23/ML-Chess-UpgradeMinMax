#!/usr/bin/env python3
"""
Compatibility wrapper.

The main script lives at scripts/setup_and_run.py. This wrapper delegates to it
so existing commands keep working.
"""

from pathlib import Path
import runpy
import sys


def main():
    repo_root = Path(__file__).resolve().parent
    target = repo_root / "scripts" / "setup_and_run.py"
    if not target.exists():
        print("Expected scripts/setup_and_run.py not found.")
        sys.exit(1)
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()

