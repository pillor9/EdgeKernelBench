"""Ship only the evaluator, serialized IR and arrays for a single invocation."""

import csv
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile

PACKAGE = Path(__file__).resolve().parents[1]
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=15"]

# Keep the temporary directory owned by one process, including on worker errors.
_RECEIVE = """
import pathlib, shutil, subprocess, sys, tarfile, tempfile, os, signal
with tempfile.TemporaryDirectory(prefix='ekb-', dir=sys.argv[1]) as root:
    os.chdir(root)
    os.environ['TMPDIR'] = root
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['PATH'] = '/usr/local/cuda/bin:' + os.environ['PATH']
    with tarfile.open(fileobj=sys.stdin.buffer, mode='r|') as payload:
        for item in payload:
            path = pathlib.Path(item.name)
            if path.is_absolute() or '..' in path.parts or not item.isfile():
                raise ValueError('Unexpected payload path')
            if item.size + 256*1024*1024 > shutil.disk_usage(root).free:
                raise OSError('Insufficient staging space')
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open('xb') as f:
                shutil.copyfileobj(payload.extractfile(item), f)
    os.mkdir('out')
    try:
        command = ['python3', '-B', 'worker.py']
        if sys.argv[3] == 'ncu':
            command = ['ncu', '--clock-control', 'none', '--cache-control', 'none',
                       '--launch-count', '32', '--csv', '--page', 'raw', '--log-file', 'out/ncu.csv',
                       '--metrics', 'gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,'
                                    'lts__throughput.avg.pct_of_peak_sustained_elapsed,'
                                    'sm__warps_active.avg.pct_of_peak_sustained_active',
                       *command]
        with subprocess.Popen(command, stdout=sys.stderr, start_new_session=True) as proc:
            try:
                status = proc.wait(timeout=int(sys.argv[2]))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                raise
            if status:
                details = pathlib.Path('out/ncu.csv')
                if details.exists():
                    print(details.read_text(errors='replace')[-800:], file=sys.stderr)
                raise RuntimeError(f'Worker returned {status}')
    except BaseException:
        os.chdir('/')
        raise
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|') as result:
        for f in pathlib.Path('out').iterdir():
            if f.is_file() and not f.is_symlink():
                result.add(f, arcname=f.name)
"""


def ssh_alias(backend, override=None):
    alias = override or os.getenv("EKB_" + backend.split("_")[0].upper() + "_SSH", backend.split("_")[0])
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.@-]*", alias):
        raise ValueError("Expected SSH host or config alias")
    return alias


def stage(root):
    for name in ("worker.py", "vm_trace.py"):
        shutil.copyfile(PACKAGE / "bench" / name, root / name)
    for folder in ("pipeline", "pipeline/workflow", "pipeline/interfaces"):
        (root / folder).mkdir()
        (root / folder / "__init__.py").touch()
    for path in ("workflow/measurement.py", "workflow/paired_timing.py", "workflow/errors.py", "workflow/stability.py",
                 "interfaces/tensor_spec.py", "interfaces/task_spec.py",
                 "interfaces/build_result.py", "interfaces/__init__.py"):
        shutil.copyfile(PACKAGE / path, root / "pipeline" / path)


def read_profile(path):
    if not path.is_file():
        raise RuntimeError("Nsight Compute did not produce ncu.csv")
    lines = path.read_text(errors="replace").splitlines()
    rows = csv.DictReader(line for line in lines if not line.startswith("=="))
    if not any(line.startswith("==ERROR==") for line in lines):
        for row in rows:
            try:
                ns = float(row["gpu__time_duration.sum"])
            except (KeyError, TypeError, ValueError):
                continue
            if 0 < ns and math.isfinite(ns) and row.get("Kernel Name"):
                return
    raise RuntimeError("No usable kernel counters. Check ncu.csv and worker.log")


def run_worker(root, job, args):
    stage(root)
    if job.get("native") or job["export"]:
        shutil.copyfile(PACKAGE / "bench" / "native.py", root / "native.py")
    if job.get("tune"):
        shutil.copyfile(PACKAGE / "bench" / "tuning.py", root / "tuning.py")
    (root / "job.json").write_text(json.dumps(job, allow_nan=False))
    out = root / "out"
    out.mkdir()
    log = args.out / "worker.log"
    remote = job["backend"] in {"rk3588_gpu", "jetson_gpu"} and not args.offline
    with log.open("wb") as err:
        if remote:
            command = [*SSH, ssh_alias(job["backend"], args.ssh), shlex.join([
                "python3", "-c", _RECEIVE, args.remote_tmp, str(args.timeout), "ncu" if job.get("ncu") else "run"])]
            with tempfile.TemporaryFile() as payload, tempfile.TemporaryFile() as result:
                with tarfile.open(fileobj=payload, mode="w") as archive:
                    for file in root.rglob("*"):
                        if file.is_file():
                            archive.add(file, arcname=str(file.relative_to(root)))
                payload.seek(0)
                proc = subprocess.run(command, stdin=payload, stdout=result, stderr=err,
                                      timeout=args.timeout + 120)
                if not proc.returncode:
                    result.seek(0)
                    with tarfile.open(fileobj=result, mode="r:") as archive:
                        for item in archive:
                            if not item.isfile() or not re.fullmatch(r"result\.json|ncu\.csv|database_(?:workload|tuning_record)\.json|(?:candidate|baseline)_\d+\.(?:cu|cl|ll)", item.name):
                                raise ValueError("Invalid worker output")
                            with (out / item.name).open("xb") as f:
                                shutil.copyfileobj(archive.extractfile(item), f)
        else:
            proc = subprocess.run([sys.executable, "-B", "worker.py"], cwd=root,
                                  stdout=err, stderr=err, timeout=args.timeout)
    if proc.returncode or not (out / "result.json").exists():
        details = log.read_text(errors="replace")[-1200:]
        if job.get("ncu") and ("Insufficient privileges" in details or "ERR_NVGPUCTRPERM" in details):
            raise PermissionError("Jetson profiling requires access to GPU counters. Omit --ncu for normal evaluation.")
        raise RuntimeError(f"Worker did not return a result (exit {proc.returncode}). {details}")
    if job.get("ncu"):
        path = out / "ncu.csv"
        if path.is_file():
            shutil.copyfile(path, args.out / path.name)
        read_profile(path)
    for path in out.glob("*"):
        if path.suffix in {".cu", ".cl", ".ll"} or (job.get("tune") and path.name in {
                "database_workload.json", "database_tuning_record.json"}):
            shutil.copyfile(path, args.out / path.name)
    return json.loads((out / "result.json").read_text())
