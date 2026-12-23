"""Named scientific CLI options, following RepreGuard's explicit command style.

One argument-to-configuration translation; configuration remains a reproducibility
artifact rather than hiding the experiment from the command line.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .configuration import validate_config, resolved_path


def add_explicit_arguments(parser, command):
    parser.add_argument("--train_data_paths", nargs="+", help="JSONL Record files containing the train/dev splits")
    parser.add_argument("--protocol_manifest", help="immutable sample/scorer JSON shared by ours and future baselines")
    parser.add_argument("--dev_data_paths", nargs="+", help="optional separate JSONL files with split=dev")
    parser.add_argument("--eval_data_path", "--data_path", dest="eval_data_path", help="explicit JSONL target dataset")
    parser.add_argument("--train_feature_paths", nargs="+", help="precomputed NPZ features for the training files")
    parser.add_argument("--eval_feature_path", "--feature_path", dest="eval_feature_path", help="explicit target/output NPZ feature file")
    parser.add_argument("--context_model_name_or_path", "--model_name_or_path", dest="context_model", help="context encoder ID or local path; use --no-use_context to disable")
    parser.add_argument("--observer_model_name_or_path", dest="observer", help="causal observer model for feature extraction")
    parser.add_argument("--performer_model_name_or_path", dest="performer", help="causal performer model for feature extraction")
    parser.add_argument("--observer_revision")
    parser.add_argument("--performer_revision")
    parser.add_argument("--context_model_revision", dest="context_revision")
    parser.add_argument("--feature_names", nargs="+", help="ll_obs ent_obs ll_perf reverse_xent fdg_z log_rank rep bino_xent")
    parser.add_argument("--feature_kind", choices=["contrast", "lp4"])
    parser.add_argument("--feature_batch_size", type=int, help="contrast extractor currently supports one document per call")
    parser.add_argument("--use_context", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--boundary_head", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--group_dropout", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--stability_confidence", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--require_coalition_consensus", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--evidence_dropout", type=float)
    parser.add_argument("--evidence_families", nargs="+", help="partition: statistics:ll_obs,fdg_z semantic:context")
    parser.add_argument("--decoder", choices=["bmes", "coalition_robust"])
    parser.add_argument("--robust_weight", type=float)
    parser.add_argument("--boundary_loss_weight", type=float)
    parser.add_argument("--boundary_positive_weight", type=float)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning_rate", type=float)
    parser.add_argument("--encoder_learning_rate", type=float)
    parser.add_argument("--ntrain", type=int, help="maximum labeled training records per file; 0 means all")
    parser.add_argument("--ndev", type=int, help="maximum development records per file; 0 means all")
    parser.add_argument("--sample_limit", type=int, help="debug: first N records of each split; 0 disables")
    parser.add_argument("--max_words", type=int)
    parser.add_argument("--max_tokens", type=int)
    parser.add_argument("--cpu_threads", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--abstention", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--delta", type=float)
    parser.add_argument("--risk_target", choices=["document", "word"])
    parser.add_argument("--span_abstention", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--span_reduction", choices=["min", "mean"])
    parser.add_argument("--max_doc_words", type=int)
    parser.add_argument("--max_group_documents", type=int)
    parser.add_argument("--min_calibration_documents", type=int)
    parser.add_argument("--calibration_thresholds", type=float, nargs="+", help="fixed grid chosen before calibration")
    parser.add_argument("--calibration_file", help="explicit fitted calibrator JSON path")
    parser.add_argument("--results_dir", help="audit/ablation-plan and aggregate result directory")
    parser.add_argument("--checkpoint_dir", help="trained run directory for calibrate/evaluate/explain/freeze")
    parser.add_argument("--output_dir", help="train/ablate: run parent; inference: result parent")
    parser.add_argument("--run_name", help="explicit run name (alias of --name)")
    parser.add_argument("--method_name", help="stable method label across training seeds in comparison tables")
    parser.add_argument("--print_config", action="store_true", help="print the resolved experiment and exit")


def apply_explicit_arguments(config, args):
    training_only = ["epochs", "learning_rate", "encoder_learning_rate", "max_words"]
    extraction_only = ["observer", "performer", "observer_revision", "performer_revision", "feature_batch_size"]
    if args.command in {"calibrate", "evaluate", "explain", "freeze"}:
        for key in [*training_only, "ntrain", "ndev", "max_tokens", *extraction_only]:
            if getattr(args, key, None) is not None:
                raise ValueError(f"--{key} is not an inference option; train/extract a new experiment instead")
    if args.command == "extract":
        for key in [*training_only, "context_model", "context_revision", "feature_names", "boundary_head", "group_dropout",
                    "evidence_families", "decoder", "robust_weight", "batch_size", "ndev"]:
            if getattr(args, key, None) is not None:
                raise ValueError(f"--{key} does not control extraction; use the corresponding training/feature option")
    def set_if(attribute, section, field):
        value = getattr(args, attribute, None)
        if value is not None:
            config[section][field] = value
    mapping = {
        "context_model": ("model", "context"), "observer": ("features", "observer"),
        "performer": ("features", "performer"), "feature_kind": ("features", "kind"),
        "observer_revision": ("features", "observer_revision"), "performer_revision": ("features", "performer_revision"),
        "context_revision": ("model", "context_revision"),
        "feature_batch_size": ("features", "batch_size"),
        "boundary_head": ("model", "boundary"), "group_dropout": ("model", "group_dropout"),
        "stability_confidence": ("model", "stability_confidence"), "evidence_dropout": ("model", "evidence_dropout"),
        "require_coalition_consensus": ("model", "require_coalition_consensus"),
        "evidence_families": ("model", "evidence_families"), "decoder": ("model", "decoder"),
        "robust_weight": ("model", "robust_weight"), "boundary_loss_weight": ("model", "boundary_loss_weight"),
        "boundary_positive_weight": ("model", "boundary_positive_weight"), "batch_size": ("training", "batch_size"),
        "epochs": ("training", "epochs"), "learning_rate": ("training", "learning_rate"),
        "encoder_learning_rate": ("training", "encoder_learning_rate"), "ntrain": ("training", "train_cap"),
        "ndev": ("training", "dev_cap"), "sample_limit": ("training", "limit"), "max_words": ("training", "window"),
        "max_tokens": ("training", "max_tokens"), "cpu_threads": ("training", "cpu_threads"),
        "device": ("training", "device"), "bf16": ("training", "bf16"),
        "alpha": ("calibration", "alpha"), "delta": ("calibration", "delta"),
        "risk_target": ("calibration", "risk_target"), "span_abstention": ("calibration", "span_mode"),
        "span_reduction": ("calibration", "span_reduction"),
        "max_doc_words": ("calibration", "max_doc_words"), "max_group_documents": ("calibration", "max_group_documents"),
        "min_calibration_documents": ("calibration", "min_documents"), "results_dir": ("paths", "results"),
        "calibration_thresholds": ("calibration", "thresholds"),
        "protocol_manifest": ("data", "protocol_manifest"),
        "calibration_file": ("paths", "calibration_file"), "dev_data_paths": ("data", "dev_data_paths"),
        "train_feature_paths": ("features", "train_feature_paths"), "eval_feature_path": ("features", "eval_feature_path"),
    }
    for attribute, (section, field) in mapping.items():
        set_if(attribute, section, field)
    if args.abstention is not None:
        config["abstention"] = args.abstention
    if args.use_context is False:
        config["model"]["context"] = ""
    elif args.use_context is True and not config["model"]["context"]:
        raise ValueError("--use_context requires --context_model_name_or_path")
    if args.train_data_paths:
        config["data"]["train_data_paths"] = args.train_data_paths
        config["data"]["train_datasets"] = [Path(p).stem for p in args.train_data_paths]
        if len(args.train_data_paths) == 1 and not args.eval_data_path:
            args.eval_data_path = args.train_data_paths[0]
    if args.eval_data_path:
        config["data"]["eval_data_path"] = args.eval_data_path
        config["data"]["dataset"] = args.dataset or Path(args.eval_data_path).stem
    if args.train_feature_paths and not args.eval_feature_path and len(args.train_feature_paths) == 1:
        config["features"]["eval_feature_path"] = args.train_feature_paths[0]
    if args.feature_names:
        from .features.token_features import FEAT_NAMES
        names = FEAT_NAMES
        if any(name not in names for name in args.feature_names):
            raise ValueError(f"unknown feature name; choose from {names}")
        config["features"]["columns"] = [names.index(name) for name in args.feature_names]
    if args.output_dir:
        if args.command in {"train", "ablate"}:
            config["paths"]["runs"] = args.output_dir
        elif args.command in {"calibrate", "evaluate", "explain"}:
            config["paths"]["inference_output_dir"] = args.output_dir
        else:
            raise ValueError("use --eval_feature_path for extraction, --results_dir for audits, --output for freeze")
    if args.checkpoint_dir:
        args.run = str(resolved_path(args.checkpoint_dir))
    if args.run_name:
        args.name = args.run_name
    if args.method_name:
        config["name"] = args.method_name
    from .protocol import apply_protocol
    config = apply_protocol(config, args)
    validate_config(config)
    return config


def describe_experiment(config, args):
    """Print what will actually execute; there are no implicit model downloads here."""
    summary = {"stage": args.command, "run_name": args.name, "checkpoint": args.run, "seed": args.seed,
               "data": config["data"], "features": config["features"], "model": config["model"],
               "training": config["training"], "abstention": config["abstention"],
               "calibration": config["calibration"], "outputs": config["paths"]}
    print("Resolved experiment (CLI values override optional YAML):")
    print(json.dumps(summary, ensure_ascii=True, indent=2))
    if config["data"].get("protocol_manifest"):
        from .protocol import read_protocol
        manifest = read_protocol(resolved_path(config["data"]["protocol_manifest"]))
        print("Frozen sample counts:", {k: v["n_documents"] for k, v in manifest["splits"].items()},
              "primary metric:", manifest["scorer"]["primary_metric"], "data seed:", manifest["data_seed"])
