"""Print the LEKA prompt and references for one role, task and target."""

import argparse
import json
from pathlib import Path
import re

from pipeline.bench.catalog import get_task, sha
from pipeline.bench.compiler import SCENARIOS
from pipeline.bench.feedback import read_feedback
from pipeline.bench import budgets


ROOT = Path(__file__).resolve().parent
SKILLS = ROOT / "skills"
TARGETS = {"jetson_gpu": "jetson-ncu", "rk3588_gpu": "mali-opencl", "vivo_cpu": "arm-llvm"}


def sections(path):
    blocks = re.split(r"^## ", path.read_text(), flags=re.MULTILINE)[1:]
    return {block.split()[0]: "## " + block.strip() for block in blocks}


def context(task, backend, role, run=None, reference=False, tvm_db=None, memory_budget="tvm"):
    scenario = SCENARIOS[backend]
    source, profile, digest = get_task(scenario, task)
    inputs = dict(task_id=task, backend=backend, scenario=scenario, profile_sha256=digest,
                  source_sha256=sha(source), parameter_seed=0)
    previous = read_feedback(run, inputs) if run else None
    policy = budgets.read(memory_budget, backend, scenario)
    baseline = None
    if tvm_db:
        baseline = budgets.from_database(tvm_db, inputs)
    elif previous and previous.get("baseline") == "TVM":
        baseline = previous.get("baseline_memory")
    spec = {**inputs, "profile": profile, "memory_budget": budgets.resolve(policy, inputs, baseline)}
    parts = [(ROOT / "prompts" / f"{role}.md").read_text().strip(),
             "## Workload\n\n```json\n" + json.dumps(spec, indent=2) + "\n```"]
    for skill in ("wiki", TARGETS[backend]):
        page = sections(SKILLS / skill / "SKILL.md")
        parts.extend((page["Shared"], page[role]))
    if previous:
        parts.append("## Parent feedback\n\n```json\n" + json.dumps(previous, indent=2) + "\n```")
    if reference:
        parts.append("## PyTorch reference\n\n```python\n" + source.rstrip() + "\n```")
    else:
        parts.append(f"Inspect the reference with `ekb show --backend {backend} --task {task}`.")
    return "\n\n".join(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--backend", required=True, choices=TARGETS)
    parser.add_argument("--role", required=True, choices=("L0", "L1", "L2", "HW"))
    parser.add_argument("--run", type=Path, help="Previous ekb evaluation directory")
    parser.add_argument("--tvm-db", type=Path, help="TVM search directory for this workload")
    parser.add_argument("--memory-budget", default="tvm", metavar="tvm|paper|FILE")
    parser.add_argument("--reference", action="store_true", help="Include the rendered PyTorch task")
    try:
        print(context(**vars(parser.parse_args())))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
