"""Keep a local Git history of candidates and their device evidence."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from pipeline.bench.catalog import sha
from pipeline.bench.feedback import feedback
from pipeline.bench.native import fingerprint


TASK = ("task_id", "backend", "scenario", "source_sha256", "profile_sha256", "parameter_seed")
PROGRAM = TASK + ("candidate_sha256", "target", "host_target", "host_tvm")


def read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file at {path}")
    return path.read_text()


def snapshot(run, builder=None, evaluation=None):
    result = json.loads(read(run / "result.json"))
    if builder is None:
        builder = run / ("builder.py" if (run / "builder.py").exists() else "candidate.py")
    source = read(builder)
    if sha(source) != result["candidate_sha256"]:
        raise ValueError("The builder has changed since this run")
    files = {"builder.py": source}
    export = result["status"] == "exported"
    evidence = result
    if evaluation:
        evidence = json.loads(read(evaluation / "result.json"))
        if not export or evidence["status"] == "exported" or any(
                result.get(k) != evidence.get(k) for k in PROGRAM):
            raise ValueError("Evaluation does not match this export")

    if result.get("native_sha256"):
        raise ValueError("Use the edited export directory and attach its evaluation separately")
    if export:
        # Retain the original fingerprints for replay with --native.
        keys = PROGRAM + ("status", "sources", "source_hashes")
        files["result.json"] = json.dumps({k: result[k] for k in keys if k in result}, indent=2)
        for name in ("canonical.py", "relax.py", "scheduled.py"):
            if (run / name).exists():
                files[name] = read(run / name)
        hashes = []
        for i, name in enumerate(result.get("sources", [])):
            if not re.fullmatch(rf"candidate_{i}\.(cu|cl|ll)", name):
                raise ValueError("Expected a candidate source export")
            files[name] = read(run / name)
            hashes.append(fingerprint(files[name], result["backend"]))
        original = [result["source_hashes"][n] for n in result.get("sources", [])]
        if evaluation and hashes != (evidence.get("native_sha256") or original):
            raise ValueError("Evaluation does not match the current kernel files")

    if evidence["status"] != "exported":
        files["feedback.json"] = json.dumps(feedback(evidence), indent=2)
    files["task.json"] = json.dumps({k: result[k] for k in TASK}, indent=2)
    return files


def save(repo, name, files, parent=None):
    """Each named ref is immutable. A child may start from any earlier ref."""
    for label in (name, parent):
        if label is not None and (label == "HEAD" or not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]*", label)):
            raise ValueError("Use letters, digits, underscores or hyphens in version names")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")

    def git(*args, data=None):
        return subprocess.check_output(
            ["git", "-c", "user.name=LEKA", "-c", "user.email=local@leka.invalid",
             "-c", f"core.hooksPath={os.devnull}", *args],
            cwd=repo, env=env, text=True, input=data, timeout=30).strip()

    parents = []
    if parent is None:
        repo.mkdir(parents=True)
        git("init", "--bare", "--template=", f"--initial-branch={name}")
        (repo / "leka-task.json").write_text(files["task.json"])
    else:
        if repo.is_symlink() or read(repo / "leka-task.json") != files["task.json"]:
            raise ValueError("Choose the history for this task and backend")
        if git("rev-parse", "--is-bare-repository") != "true":
            raise ValueError("Expected a LEKA history")
        parents = ["-p", git("rev-parse", "--verify", f"refs/heads/{parent}^{{commit}}")]

    # Build a fresh tree so an upstream edit cannot inherit stale kernels.
    entries = []
    for path, content in files.items():
        blob = git("hash-object", "-w", "--stdin", data=content)
        entries.append(f"100644 blob {blob}\t{path}\n")
    tree = git("mktree", data="".join(entries))
    commit = git("commit-tree", tree, *parents, "-m", name)
    git("update-ref", f"refs/heads/{name}", commit, "")
    return commit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("name")
    parser.add_argument("run", type=Path)
    parser.add_argument("--builder", type=Path, help="Builder for a standalone ekb run")
    parser.add_argument("--parent")
    parser.add_argument("--evaluation", type=Path, help="Attach an ekb eval run to an export")
    args = parser.parse_args()
    try:
        files = snapshot(args.run, args.builder, args.evaluation)
        print(save(args.repo, args.name, files, args.parent))
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))
