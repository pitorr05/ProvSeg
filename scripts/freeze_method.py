"""Register method artifacts and source files before importing final-test predictions."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provseg.comparison import freeze_method
from provseg.configuration import resolved_path

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol_manifest", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--artifacts", nargs="+", required=True)
    ap.add_argument("--source_files", nargs="+", required=True)
    ap.add_argument("--output_path", required=True)
    a = ap.parse_args()
    value = freeze_method(resolved_path(a.protocol_manifest), a.method, a.seed,
        [resolved_path(p) for p in a.artifacts], [resolved_path(p) for p in a.source_files], resolved_path(a.output_path))
    print("Frozen method:", value["registration_id"])
