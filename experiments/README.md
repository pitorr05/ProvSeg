# Experiment artifacts

Current main entry: experiments/protocol_semeval8c_n512.json.
GPU smoke: experiments/protocol_semeval8c_gpu_smoke.json.
Future baseline rows and resource blockers: experiments/comparison_plan.json.

Follow ../docs/commands_linux.md or ../docs/commands_powershell.md for explicit
commands; source-relative links are [Linux](../docs/commands_linux.md) and
[PowerShell](../docs/commands_powershell.md).

The accepted table path is scripts/compare_results.py, consuming exact-UID
prediction scores with matching protocol/scorer hashes. Missing real outcomes
remain PENDING/BLOCKED. CPU synthetic results test software only.

Older paper.yaml/cpu_smoke.yaml/explicit_cpu_smoke.yaml and run_research.py are
historical experiment templates. They are not the current data/cache/protocol
contract or completed real-data publication results. Do not mix their old cache
and source signatures with the new fixed-sample comparison.
