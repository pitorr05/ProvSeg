"""Explicit calibrate entry point; all logic remains in the single ProvSeg package."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provseg.cli import main  # noqa: E402

if __name__ == "__main__":
    main(["calibrate", *sys.argv[1:]], standalone=True)
