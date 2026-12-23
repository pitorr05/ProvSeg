"""Compatibility entry point. The single implementation is provseg.training.engine."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provseg.training.engine import *  # noqa: F401,F403,E402

if __name__ == "__main__":
    main()
