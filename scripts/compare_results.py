"""Create CSV/Markdown/LaTeX tables only from matching verified result contracts."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provseg.comparison import aggregate
from provseg.configuration import resolved_path

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol_manifest", required=True)
    ap.add_argument("--result_paths", nargs="*", default=[])
    ap.add_argument("--plan_path")
    ap.add_argument("--output_dir", required=True)
    a = ap.parse_args()
    aggregate(resolved_path(a.protocol_manifest), [resolved_path(p) for p in a.result_paths], resolved_path(a.output_dir),
              resolved_path(a.plan_path) if a.plan_path else None)
    print("Tables:", resolved_path(a.output_dir))
