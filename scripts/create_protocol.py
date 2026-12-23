"""Freeze exact data IDs and a shared scorer before training any method."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provseg.configuration import resolved_path
from provseg.protocol import create_protocol

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--output_path", required=True)
    ap.add_argument("--selected_data_path", required=True)
    ap.add_argument("--ntrain", type=int, default=512)
    ap.add_argument("--ndev", type=int, default=0)
    ap.add_argument("--ncal", type=int, default=0, help="0=all; a nonzero calibration/test cap marks a smoke protocol")
    ap.add_argument("--ntest", type=int, default=0)
    ap.add_argument("--data_seed", type=int, default=0)
    a = ap.parse_args()
    value = create_protocol(resolved_path(a.data_path), resolved_path(a.output_path), resolved_path(a.selected_data_path), a.ntrain, a.ndev, a.data_seed, a.ncal, a.ntest)
    print("Frozen protocol:", value["protocol_id"])
    print("Samples:", {k: v["n_documents"] for k, v in value["splits"].items()})
