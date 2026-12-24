"""Check toolchain and device visibility without compiling a benchmark task."""

import json
import os
import shlex
import shutil
import subprocess
import sys

import numpy
import torch

from .transport import SSH, ssh_alias


def doctor(args):
    import tvm

    result = {"backend": args.backend, "python": sys.version.split()[0],
              "tvm": tvm.__version__, "torch": torch.__version__, "numpy": numpy.__version__,
              "llvm": tvm.runtime.enabled("llvm")}
    ok = result["llvm"] and tvm.__version__ == "0.23.0"
    if args.backend in ("jetson_gpu", "rk3588_gpu"):
        kind = "cuda" if args.backend == "jetson_gpu" else "opencl"
        probe = """
import json, sys, shutil, tvm, numpy
kind = sys.argv[1]
dev = tvm.device(kind, 0)
print(json.dumps(dict(tvm=tvm.__version__, numpy=numpy.__version__,
                      python=sys.version.split()[0], llvm=tvm.runtime.enabled('llvm'),
                      device=dev.device_name if dev.exist else None,
                      compiler=shutil.which("nvcc") if kind == "cuda" else "OpenCL driver",
                      free_bytes=shutil.disk_usage(sys.argv[2]).free)))
"""
        command = "PATH=/usr/local/cuda/bin:$PATH " + shlex.join(["python3", "-c", probe, kind, args.remote_tmp])
        proc = subprocess.run([*SSH, ssh_alias(args.backend, args.ssh), command],
                              text=True, capture_output=True, timeout=45)
        if proc.returncode:
            raise ValueError(proc.stderr[-1000:] or "Device check failed")
        lines = [s for s in proc.stdout.splitlines() if s.startswith("{")]
        if len(lines) != 1:
            raise ValueError("Expected one device report from SSH")
        device = result["worker"] = json.loads(lines[0])
        ok = ok and device["tvm"] == result["tvm"] and all(device[k] for k in ("device", "compiler", "llvm"))
    if args.backend == "vivo_cpu":
        serial = os.getenv("VIVO_SERIAL")
        compiler = shutil.which(os.getenv("TVM_NDK_CC", ""))
        result.update(ndk=compiler, adb=shutil.which("adb"), serial_configured=bool(serial), device=False)
        if serial and result["adb"]:
            proc = subprocess.run(["adb", "-s", serial, "get-state"], capture_output=True, text=True, timeout=10)
            result["device"] = proc.returncode == 0 and proc.stdout.strip() == "device"
        ok = ok and bool(compiler) and result["device"]
    result["ok"] = bool(ok)
    print(json.dumps(result, indent=2))
    return int(not ok)
