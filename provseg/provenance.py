"""Small, explicit run contracts inspired by DomainBed's recorded experiment args.

No third-party source is copied. A cache/run is reusable only for matching inputs,
configuration, implementation and completion state.
"""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess

import numpy as np


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def implementation_hash():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for folder in [root / "provseg", root / "baselines", root / "scripts"]:
        for path in sorted(folder.rglob("*.py")):
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
    for path in sorted((root / "configs").rglob("*.yaml")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run_signature(arguments, input_paths):
    args = {k: v for k, v in arguments.items() if k not in {"force", "checkpoint", "name", "out", "classes"}}
    payload = {"arguments": args, "inputs": {str(Path(p).resolve()): file_hash(p) for p in sorted(set(input_paths))},
               "implementation": implementation_hash()}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest(), payload


def json_safe(value):
    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    """Atomically replace only the explicitly selected metadata artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def environment():
    root = Path(__file__).resolve().parents[1]
    git = subprocess.run(["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root), "rev-parse", "HEAD"],
                         capture_output=True, text=True)
    status = subprocess.run(["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root), "status", "--short"],
                            capture_output=True, text=True)
    packages = {}
    for name in ["torch", "transformers", "numpy", "scipy", "scikit-learn"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"commit": git.stdout.strip() or None, "dirty_status": status.stdout.splitlines(), "packages": packages}
