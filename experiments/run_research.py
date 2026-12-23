"""Sequential, resumable development runner. Never evaluates the final test.

Run from the repository: python experiments/run_research.py --dry-run
Reference layout: RACE scripts/train_single.sh; workflow logic is original.
"""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from provseg.configuration import load_config, resolved_path  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/framework.yaml"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if not args.dry_run and not args.allow_cpu:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable; development jobs are prepared, not executed. Use --allow-cpu only with an explicit CPU budget.")
    commands = []
    datasets = list(dict.fromkeys(config["data"]["train_datasets"] + [config["data"]["dataset"]]))
    for dataset in datasets:
        base = [sys.executable, "-m", "provseg"]
        common = ["--config", str(Path(args.config).resolve()), "--dataset", dataset]
        commands.append(base + ["prepare"] + common)
        suffix = "_lp4.npz" if config["features"]["kind"] == "lp4" else ".npz"
        if not (resolved_path(config["paths"]["features"]) / (dataset + suffix)).exists():
            commands.append(base + ["extract"] + common)
    commands.append([sys.executable, "-m", "provseg", "ablate", "--config", str(Path(args.config).resolve()), "--seeds", "13", "21", "42"])
    for command in commands:
        print(subprocess.list2cmdline(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
