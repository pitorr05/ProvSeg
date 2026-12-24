"""run.py: default = original SeqXGPT; each --use_* flag maps to exactly one trainer change."""
from pathlib import Path

import pytest

import run


def args_for(*flags, tmp):
    a = run.parse([*flags, "--work", str(tmp)])
    return a, run.Paths(a)


def test_default_is_original_seqxgpt(tmp_path):
    a, P = args_for(tmp=tmp_path)
    t = run.trainer_args(a, P, "fp32", "x")
    assert run.rung(a) == "S0_seqxgpt"
    assert t[t.index("--arch") + 1] == "seqxgpt" and t[t.index("--feat_kind") + 1] == "lp4"
    assert "--context" not in t and "--boundary_head" not in t and "--bf16" not in t


def test_flags_switch_one_component_each(tmp_path):
    a, P = args_for("--use_contrast", "--use_context", tmp=tmp_path)
    t = run.trainer_args(a, P, "bf16", "x")
    assert run.rung(a) == "S2_contrast+context"
    assert t[t.index("--arch") + 1] == "seqx" and t[t.index("--feat_kind") + 1] == "contrast"
    assert "--context" in t and "--bf16" in t and "--boundary_head" not in t
    a, P = args_for("--use_all", tmp=tmp_path)
    t = run.trainer_args(a, P, "fp32", "x")
    assert run.rung(a).startswith("S5_")
    assert t[t.index("--decoder") + 1] == "coalition_robust"
    assert {"--boundary_head", "--group_dropout", "--resolved_config_json"} <= set(t)


def test_stability_requires_two_evidence_families(tmp_path):
    with pytest.raises(SystemExit):
        run.parse(["--use_stability", "--work", str(tmp_path)])


def test_ntrain_selects_its_own_data_file(tmp_path):
    _, P = args_for("--ntrain", "512", tmp=tmp_path)
    assert P.train_file == Path(tmp_path) / "data" / "semeval8c_n512.jsonl"
    _, P = args_for(tmp=tmp_path)
    assert P.train_file == P.full
