import pytest

from provseg.configuration import REPO, load_config, trainer_args, validate_config
from provseg.cli import main


def test_config_overrides_control_one_model_not_alternative_pipelines():
    config = load_config(REPO / "configs/framework.yaml", ["model.context=''", "model.boundary=false"])
    args = trainer_args(config, "check", 13)
    assert "--boundary_head" not in args and args[args.index("--context") + 1] == ""
    with pytest.raises(ValueError, match="context"):
        load_config(REPO / "configs/framework.yaml", ["model.context="])


def test_explicit_empty_context_and_dry_run():
    config = load_config(REPO / "configs/cpu_smoke.yaml")
    args = trainer_args(config, "check", 13)
    assert args[args.index("--arch") + 1] == "seqx"
    assert args[args.index("--predict_splits") + 1] == "dev"
    assert args[args.index("--context") + 1] == ""
    main(["train", "--config", str(REPO / "configs/cpu_smoke.yaml"), "--dry-run"])


def test_reject_unknown_override_and_inconsistent_config():
    with pytest.raises(ValueError, match="unknown"):
        load_config(REPO / "configs/framework.yaml", ["model.typo=1"])
    cfg = load_config(REPO / "configs/cpu_smoke.yaml")
    cfg["features"]["columns"] = [0, 0]
    with pytest.raises(ValueError, match="unique"):
        validate_config(cfg)


def test_test_evaluation_requires_explicit_frozen_protocol():
    with pytest.raises(SystemExit):
        main(["evaluate", "--run", "unused", "--split", "test", "--dry-run"])


def test_hard_consensus_cannot_be_promoted_by_span_averaging():
    with pytest.raises(ValueError, match="span_reduction"):
        load_config(REPO / "configs/framework.yaml", ["calibration.span_reduction=mean"])
    with pytest.raises(ValueError, match="positive thresholds"):
        load_config(REPO / "configs/framework.yaml", ["calibration.thresholds=[0,0.5]"])
    with pytest.raises(ValueError, match="nonempty finite"):
        load_config(REPO / "configs/framework.yaml", ["calibration.thresholds=[]"])


def test_removal_ablations_project_the_declared_family_partition(tmp_path):
    from provseg.cli import ablate
    config = load_config(REPO / "configs/framework.yaml")
    config["paths"]["results"] = str(tmp_path)
    config["model"]["evidence_families"] = [
        "statistics:ll_obs,ent_obs,ll_perf,bino_xent,fdg_z,log_rank", "semantic:context"]
    ablate(config, [13], True, ["no_context", "likelihood_only"])
    import json
    plan = json.loads((tmp_path / "framework_ablation_plan.preview.json").read_text())
    assert len(plan["jobs"]) == 3
    for job in plan["jobs"]:
        validate_config(job["config"])
