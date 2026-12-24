"""Bind a target-source edit to the program that produced it."""

import hashlib
import json
from pathlib import Path
import re
import subprocess


def fingerprint(code, backend):
    if backend == "vivo_cpu":
        # TVM embeds process-specific pointer names in LLVM alias metadata.
        names = {}
        code = re.sub(r'(?<=!")0x[0-9a-fA-F]{6,}(?=\.|")',
                      lambda m: names.setdefault(m[0], f"buffer{len(names)}"), code)
    return hashlib.sha256(code.encode()).hexdigest()


def load_edits(directory, report):
    original = json.loads((directory / "result.json").read_text())
    keys = ("backend", "scenario", "task_id", "source_sha256", "profile_sha256",
            "candidate_sha256", "target", "host_target", "host_tvm")
    if original["status"] != "exported" or any(original.get(k) != report.get(k) for k in keys):
        raise ValueError("Export the same candidate for this task and target first")
    ext = {"jetson_gpu": "cu", "rk3588_gpu": "cl", "vivo_cpu": "ll"}[report["backend"]]
    files = original.get("sources", [])
    if not files or files != [f"candidate_{i}.{ext}" for i in range(len(files))]:
        raise ValueError("Expected a candidate source export")
    if set(files) != set(original.get("source_hashes", {})):
        raise ValueError("Missing original source fingerprints. Export the candidate again.")
    edits = []
    for name in files:
        code = (directory / name).read_text()
        before = original["source_hashes"][name]
        after = fingerprint(code, report["backend"])
        edits.append(dict(before=before, after=after, code=code))
    if all(e["before"] == e["after"] for e in edits):
        raise ValueError("No source edits found")
    report.update(implementation="native", score_scope="diagnostic",
                  native_sha256=[e["after"] for e in edits])
    return edits


def replace_source(code, edits, index, backend):
    if index >= len(edits) or fingerprint(code, backend) != edits[index]["before"]:
        raise ValueError("Generated code changed since export")
    edited = edits[index]["code"]
    if fingerprint(edited, backend) != edits[index]["after"]:
        raise ValueError("Source fingerprint mismatch")
    if backend == "vivo_cpu":
        pattern = r"^(?:target (?:triple|datalayout) = .*|define [^\n{]+)"
    else:
        pattern = r"^(?:.*?\b(?:__global__|__kernel)\b[^;{]+(?=\{)|.*?reqd_work_group_size.*)"
    signatures = re.findall(pattern, code, re.M)
    if not signatures or signatures != re.findall(pattern, edited, re.M):
        raise ValueError("Keep the exported entry signatures and launch attributes")
    return edited


def link_android(ex, code, output, linker):
    """Replace the LLVM object while preserving TVM's packed imports."""
    Path("kernel.ll").write_text(code)
    subprocess.run(["llc", "-mtriple=aarch64-linux-android", "-relocation-model=pic",
                    "-filetype=obj", "kernel.ll", "-o", "kernel.o"], check=True, timeout=120)

    def link(path, objects, **kwargs):
        indices = [i for i, obj in enumerate(objects)
                   if str(obj).endswith(".o") and not Path(obj).name.startswith("devc")]
        if len(indices) != 1:
            raise ValueError("Expected a single LLVM object")
        objects = list(objects)
        objects[indices[0]] = "kernel.o"
        return linker(path, objects, **kwargs)

    for attr in ("output_format", "object_format", "get_target_triple"):
        if hasattr(linker, attr):
            setattr(link, attr, getattr(linker, attr))
    ex.export_library(output, fcompile=link)
