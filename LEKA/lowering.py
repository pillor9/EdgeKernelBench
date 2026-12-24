"""Lower an EdgeKernelBench builder to editable TensorIR or target source."""

import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from pipeline.bench.compiler import TARGETS


# The candidate runs in the benchmark's builder process, including this schedule.
L1 = '''
def schedule_tir(mod):
    return mod


def build(task):
    import tvm
    from tvm import relax
    from pipeline.interfaces import BuildResult

    graph = build_graph(task)
    with tvm.target.Target({target!r}):
        mod = relax.transform.LegalizeOps()(graph.mod)
        mod = relax.transform.FuseTIR()(mod)
        mod = relax.transform.DeadCodeElimination([graph.entry_name])(mod)
        mod = schedule_tir(mod)
    return BuildResult(mod, graph.params, graph.input_names, graph.entry_name,
                       graph.runtime_policy, graph.notes)
'''


def t01(source, backend):
    """Keep the graph and its parameter packing inside the new L1 builder."""
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if any(node.name in {"build_graph", "schedule_tir"} for node in functions):
        raise ValueError("Use the original graph builder for T01")
    entries = [node for node in functions if node.name == "build"]
    if len(entries) != 1:
        raise ValueError("Expected one top-level build(task)")
    lines = source.splitlines(keepends=True)
    index = entries[0].lineno - 1
    lines[index] = re.sub(r"^def\s+build\b", "def build_graph", lines[index])
    return "".join(lines).rstrip() + "\n\n" + L1.format(target=TARGETS[backend])


def lower(stage, backend, task, candidate, out, *, tvm_db=None, offline=False):
    source = candidate.read_text()
    args = ["--backend", backend, "--task", task, "--out", str(out)]
    if stage == "t01":
        source = t01(source, backend)
        args.append("--ir-only")
    elif candidate.name == "builder.py" and (candidate.parent / "result.json").is_file():
        parent = json.loads((candidate.parent / "result.json").read_text())
        if (parent["backend"], parent["task_id"]) != (backend, task):
            raise ValueError("Keep the same task and backend through T01 and T12")
    if tvm_db:
        args.extend(["--tvm-db", str(tvm_db)])
    if offline:
        args.append("--offline")

    # T12 uses the same target compiler and source fingerprints as ekb eval.
    with TemporaryDirectory() as tmp:
        builder = Path(tmp) / "builder.py"
        builder.write_text(source)
        subprocess.run([sys.executable, "-m", "pipeline.bench.cli", "export",
                        "--candidate", str(builder), *args], check=True)
    (out / "builder.py").write_text(source)
    if stage == "t01":
        (out / "relax.py").rename(out / "canonical.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("t01", "t12"))
    parser.add_argument("--backend", choices=TARGETS, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tvm-db", type=Path)
    parser.add_argument("--offline", action="store_true")
    try:
        args = parser.parse_args()
        if args.offline and (args.stage != "t12" or args.backend != "rk3588_gpu"):
            parser.error("--offline applies to T12 OpenCL export")
        lower(**vars(args))
    except (OSError, KeyError, ValueError, SyntaxError) as error:
        parser.error(str(error))
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
