"""Plot deletion agreement versus observed errors from a trusted local export.

RepreGuard's vis/repre_vis.py is the entry-point/explicit-argument template.
This independently implemented analysis measures the proposed mechanism rather
than reproducing RepreGuard's representation plot. No model is trained here.
"""
from pathlib import Path
import argparse
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provseg.data.torch_data import load_records
from provseg.provenance import file_hash, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction_path", required=True, help="trusted local pred_<dataset>.pkl from coalition decoder")
    parser.add_argument("--data_path", required=True, help="matching JSONL Record file")
    parser.add_argument("--split", choices=["dev", "cal"], default="dev")
    parser.add_argument("--sample_size", type=int, default=1000, help="first N documents; 0 means all")
    parser.add_argument("--save_plot_name", required=True, help="output PDF/PNG; companion .json stores counts and hashes")
    args = parser.parse_args(argv)
    if args.sample_size < 0:
        parser.error("sample_size must be nonnegative")
    with open(args.prediction_path, "rb") as handle:
        predictions = pickle.load(handle)
    records = load_records([args.data_path], {args.split}, args.sample_size)
    agreements, errors, supports = [], [], []
    for record in records:
        uid = record["meta"]["uid"]
        item = predictions.get(uid, {})
        if item.get("split") != args.split or not {"agreement", "min_support", "coalition_confidence"} <= item.keys():
            raise ValueError(f"missing coalition diagnostics for {uid}; use a coalition_robust prediction export")
        gold, pred = np.asarray(record["labels"]), np.asarray(item["pred"])
        agreement, support = np.asarray(item["agreement"]), np.asarray(item["min_support"])
        if not (gold.shape == pred.shape == agreement.shape == support.shape):
            raise ValueError(f"word alignment differs for {uid}")
        valid = gold >= 0
        agreements.extend(agreement[valid])
        errors.extend((pred[valid] != gold[valid]).astype(int))
        supports.extend(support[valid])
    if not errors:
        raise ValueError("no labeled words to analyze")
    agreements, errors, supports = map(np.asarray, [agreements, errors, supports])
    rows = []
    for value in np.unique(agreements):
        selected = agreements == value
        rows.append({"agreement": float(value), "n_words": int(selected.sum()),
                     "error_rate": float(errors[selected].mean()), "mean_min_support": float(supports[selected].mean())})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    positions, labels = np.arange(len(rows)), [f"{row['agreement']:.2f}" for row in rows]
    axes[0].bar(positions, [row["error_rate"] for row in rows], color="#c0504d")
    axes[0].set(ylabel="Observed word error rate", ylim=(0, 1), xlabel="Deletion-path agreement")
    axes[1].bar(positions, [row["n_words"] for row in rows], color="#4f81bd")
    axes[1].set(ylabel="Labeled words", xlabel="Deletion-path agreement")
    for ax in axes:
        ax.set_xticks(positions, labels)
    fig.suptitle(f"{args.split}: {len(records)} documents (descriptive analysis)")
    target = Path(args.save_plot_name)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target)
    plt.close(fig)
    write_json(target.with_suffix(".json"), {"n_documents": len(records), "n_labeled_words": len(errors),
               "stable_word_fraction": float((agreements == 1).mean()), "groups": rows,
               "prediction_sha256": file_hash(args.prediction_path), "data_sha256": file_hash(args.data_path),
               "split": args.split, "sample_size": args.sample_size,
               "scope": "Descriptive only; words within documents are dependent. Not a significance test or OOD guarantee."})
    print(f"Saved {target} and {target.with_suffix('.json')}")


if __name__ == "__main__":
    main()
