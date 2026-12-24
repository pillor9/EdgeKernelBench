"""An offline generator. Replace the file lookup with a model or agent call."""

import argparse
import json
from pathlib import Path
import sys


def generate(request, ir="relax"):
    task = {"ekb_l1_001_abs": "abs", "ekb_l1_061_gemm": "gemm"}.get(request["task_id"])
    if not task:
        raise ValueError("The offline example implements Abs and GEMM")
    previous = request.get("previous")
    if previous:
        print("Previous temporary storage", previous["memory"], file=sys.stderr)
    suffix = "_tir.py" if ir == "tir" else ".py"
    return Path(__file__).with_name(task + suffix).read_text()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ir", choices=("relax", "tir"), default="relax")
    print(generate(json.load(sys.stdin), parser.parse_args().ir))
