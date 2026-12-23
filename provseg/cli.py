"""One command surface for data, training, calibration, evaluation and ablations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from .configuration import REPO, load_config, merge, resolved_path, trainer_args, validate_config
from .provenance import write_json
from . import workflow
from .arguments import add_explicit_arguments, apply_explicit_arguments, describe_experiment


def ablate(config, seeds, dry_run, requested=None):
    variants = [("full", config)]
    for path in sorted((REPO / "configs" / "ablations").glob("*.yaml")):
        if requested is not None and path.stem not in requested:
            continue
        variant = merge(config, yaml.safe_load(path.read_text(encoding="utf-8")))
        # A removal ablation inherits only the remaining members of each family.
        # The original full partition has already been validated by load_config.
        if config["model"]["evidence_families"]:
            from .features.token_features import FEAT_NAMES
            available = ({FEAT_NAMES[c] for c in variant["features"]["columns"]}
                         if variant["features"]["kind"] == "contrast" else
                         {"nll_gpt2", "nll_gptneo", "nll_gptj", "nll_llama"})
            if variant["model"]["context"]:
                available.add("context")
            families = []
            for specification in config["model"]["evidence_families"]:
                label, raw = specification.split(":", 1)
                members = [v for v in raw.split(",") if v in available]
                if members:
                    families.append(label + ":" + ",".join(members))
            variant["model"]["evidence_families"] = families
        validate_config(variant)
        if variant != config:
            variants.append((path.stem, variant))
    jobs, trained = [], {}
    for seed in seeds:
        for label, variant in variants:
            name = f"{config['name']}_{label}_s{seed}"
            arguments = trainer_args(variant, "placeholder", seed)
            arguments = [arg for arg in arguments if arg != "--no-stability_confidence"]
            signature = hashlib.sha256(json.dumps(arguments).encode()).hexdigest()
            reused = trained.get(signature)
            trained.setdefault(signature, name)
            jobs.append({"variant": label, "seed": seed, "name": reused or name,
                         "reuse_training": reused is not None, "config": variant,
                         "training_required": reused is None, "selection_split": "dev"})
    suffix = "_ablation_plan.preview.json" if dry_run else "_ablation_plan.json"
    plan = resolved_path(config["paths"]["results"]) / f"{config['name']}{suffix}"
    write_json(plan, {"status": "planned" if dry_run else "running", "jobs": jobs})
    print(f"Ablation plan: {plan} ({len(jobs)} comparisons)")
    if dry_run:
        for job in jobs:
            if job["training_required"]:
                workflow.train(job["config"], job["name"], job["seed"], dry_run=True)
        return
    outcomes = []
    for job in jobs:
        variant = job["config"]
        if job["training_required"]:
            workflow.train(variant, job["name"], job["seed"])
        run = workflow.run_path(variant, job["name"])
        if variant["abstention"]:
            workflow.calibrate(variant, run)
        result = workflow.evaluate(variant, run, "dev", method=f"{config['name']}/{job['variant']}")
        outcomes.append({"variant": job["variant"], "seed": job["seed"], "evaluation": str(result)})
        write_json(plan, {"status": "running", "jobs": jobs, "completed": outcomes})
    write_json(plan, {"status": "complete", "jobs": jobs, "completed": outcomes,
                      "note": "Development evaluation only; no claim of publication-quality superiority."})


def main(argv=None, standalone=False):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command in ["prepare", "extract", "train", "calibrate", "evaluate", "explain", "ablate", "freeze", "reproduce"]:
        sub = subs.add_parser(command)
        sub.add_argument("--config", help="optional YAML; inference defaults to checkpoint's saved configuration")
        sub.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
        sub.add_argument("--dataset")
        sub.add_argument("--seed", "--random_seed", type=int, default=13)
        sub.add_argument("--name")
        sub.add_argument("--run")
        sub.add_argument("--dry-run", action="store_true")
        add_explicit_arguments(sub, command)
        if command == "prepare":
            sub.add_argument("--from-raw", action="store_true")
        if command == "extract":
            sub.add_argument("--splits", default="train,dev,cal")
        if command == "evaluate":
            sub.add_argument("--split", choices=["dev", "test"], default="dev")
            sub.add_argument("--final", action="store_true")
            sub.add_argument("--protocol")
        if command == "freeze":
            sub.add_argument("--output", required=True)
        if command == "ablate":
            sub.add_argument("--suite", choices=["component"], default="component")
            sub.add_argument("--seeds", type=int, nargs="+", default=[13, 21, 42])
            sub.add_argument("--variants", nargs="+", choices=[p.stem for p in sorted((REPO / "configs/ablations").glob("*.yaml"))],
                             help="explicit component comparisons; full is always included")
        if command == "reproduce":
            sub.add_argument("--manifest", required=True)
        if standalone:
            import sys
            sub.prog = "python " + Path(sys.argv[0]).as_posix()
    args = parser.parse_args(argv)
    if args.command == "evaluate" and args.split == "test" and (not args.final or not args.protocol):
        parser.error("test requires --final and --protocol; use dev during development")
    overrides = list(args.set)
    if args.dataset:
        overrides.append("data.dataset=" + args.dataset)
    config_path = args.config or REPO / "configs/framework.yaml"
    checkpoint = str(resolved_path(args.checkpoint_dir)) if args.checkpoint_dir else args.run
    if not args.config and checkpoint and args.command in {"calibrate", "evaluate", "explain", "freeze"}:
        defaults = load_config(config_path)
        saved = workflow.run_path(defaults, checkpoint) / "resolved_config.json"
        if not saved.is_file():
            raise FileNotFoundError(f"checkpoint configuration missing: {saved}; supply --config for a legacy run")
        config_path = saved
        print(f"Using checkpoint configuration: {saved}")
    config = load_config(config_path, overrides)
    config = apply_explicit_arguments(config, args)
    describe_experiment(config, args)
    if args.print_config:
        return
    if args.command == "train":
        name = args.name or f"{config['name']}_s{args.seed}"
        workflow.train(config, name, args.seed, args.dry_run)
    elif args.command == "prepare":
        if args.dry_run:
            print("prepare", config["data"]["dataset"], resolved_path(config["paths"]["data"]))
        else:
            workflow.prepare(config, args.from_raw)
    elif args.command == "extract":
        workflow.extract(config, args.splits, args.dry_run)
    elif args.command == "ablate":
        if args.name:
            config["name"] = args.name
        ablate(config, args.seeds, args.dry_run, args.variants)
    elif args.command == "reproduce":
        from .reproduction import reproduce
        reproduce(args.manifest, args.dry_run)
    else:
        if not args.run:
            parser.error("this stage requires --run")
        run = workflow.run_path(config, args.run)
        if args.command == "evaluate" and args.split == "test" and (not args.final or not args.protocol):
            parser.error("test requires --final and --protocol; use dev during development")
        if args.dry_run:
            print(args.command, run)
            return
        if args.command == "calibrate":
            workflow.calibrate(config, run)
        elif args.command == "evaluate":
            workflow.evaluate(config, run, args.split, args.protocol)
        elif args.command == "freeze":
            workflow.freeze(config, run, args.output)
        elif args.command == "explain":
            path = workflow.export_split(config, run, "dev", explain=True)
            print("Per-word channel Shapley artifact:", path.parent / ("shap_" + config["data"]["dataset"] + ".pkl"))
