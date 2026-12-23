"""Score any method's registered JSONL predictions on exactly the same samples."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provseg.comparison import evaluate_external
from provseg.configuration import resolved_path

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol_manifest", required=True)
    ap.add_argument("--prediction_path", required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--output_path", required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--method_manifest")
    a = ap.parse_args()
    result = evaluate_external(resolved_path(a.protocol_manifest), resolved_path(a.prediction_path), a.split,
        resolved_path(a.output_path), a.final, resolved_path(a.method_manifest) if a.method_manifest else None)
    print("Scored", result["n_documents"], "documents:", result["raw"])
