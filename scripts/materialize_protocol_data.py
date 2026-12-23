"""Rebuild a frozen protocol's selected-data JSONL on another machine and verify it byte-for-byte.

The protocol manifest (experiments/protocol_*.json) stores the exact UIDs per split and the sha256 of the
selected JSONL. Given the processed source file (scripts/build_data.py output), this writes the same
records in the same order and with the same serialization as provseg.protocol.create_protocol, then
checks the hash. A mismatch means the source data differ (other raw release / loader version): stop and
create a new protocol instead of using this one.

  python scripts/materialize_protocol_data.py --protocol_manifest experiments/protocol_semeval8c_gpu_smoke.json \
      --source_data_path ../data/processed_paper_offsets/semeval8c.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provseg.configuration import resolved_path  # noqa: E402
from provseg.data.torch_data import load_records  # noqa: E402
from provseg.protocol import read_protocol  # noqa: E402
from provseg.provenance import file_hash  # noqa: E402


def materialize(manifest_path, source_path, output_path=None):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    target = Path(output_path) if output_path else resolved_path(manifest["data"]["path"])
    if target.exists():
        if file_hash(target) == manifest["data"]["sha256"]:
            return target, True
        raise FileExistsError(f"{target} exists with a different hash; move it away first")
    rows = load_records([source_path])
    selected = []
    for split in ["train", "dev", "cal", "test"]:
        wanted = set(manifest["splits"][split]["uids"])
        part = [r for r in rows if r["split"] == split and r["meta"]["uid"] in wanted]
        if sorted(r["meta"]["uid"] for r in part) != manifest["splits"][split]["uids"]:
            raise ValueError(f"source data lacks the frozen {split} UIDs: different build, create a new protocol")
        selected.extend(part)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        for r in selected:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = file_hash(target) == manifest["data"]["sha256"]
    return target, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol_manifest", required=True)
    ap.add_argument("--source_data_path", required=True)
    ap.add_argument("--output_path", default="", help="default: the data path recorded in the manifest")
    a = ap.parse_args()
    target, ok = materialize(a.protocol_manifest, resolved_path(a.source_data_path), a.output_path or None)
    if not ok:
        raise SystemExit(f"HASH MISMATCH for {target}: the source data differ from the frozen protocol. "
                         "Do not use this protocol here; create a new one with scripts/create_protocol.py.")
    if not a.output_path:
        read_protocol(a.protocol_manifest)      # full check: content id, data hash, scorer hash
    print(f"OK {target} matches the frozen protocol")


if __name__ == "__main__":
    main()
