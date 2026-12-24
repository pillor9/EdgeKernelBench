"""Build a TVM baseline from a local MetaSchedule search."""

import hashlib
import json

from .compiler import TARGETS as DEFAULT_TARGETS
from .tuning import NO_SEARCH, NO_SEARCH_REASON

# Specify GPU limits on the host as well as the device. TVM's workload
# lookup alone does not guarantee that a trace was tuned for this target.
TARGETS = {
    "vivo_cpu": DEFAULT_TARGETS["vivo_cpu"],
    "jetson_gpu": (
        "cuda -keys=cuda,gpu -arch=sm_87 -max_num_threads=1024 "
        "-max_shared_memory_per_block=49152 -max_threads_per_block=1024 "
        "-registers_per_block=65536 -thread_warp_size=32"
    ),
    "rk3588_gpu": (
        "opencl -keys=mali,opencl,gpu -device=mali -image_base_address_alignment=64 "
        "-max_function_args=128 -max_num_threads=256 -max_shared_memory_per_block=32768 "
        "-max_threads_per_block=1024 -texture_depth_limit=2048 "
        "-texture_spatial_limit=16384 -thread_warp_size=1"
    ),
}

HOSTS = {
    "local": None,
    "vivo_cpu": None,
    "jetson_gpu": "llvm -keys=arm_cpu,cpu -mcpu=cortex-a78 -mtriple=aarch64-linux-gnu -num-cores=12",
    "rk3588_gpu": "llvm -keys=arm_cpu,cpu -mcpu=cortex-a76 -mtriple=aarch64-linux-gnu -num-cores=4",
}
DATABASE_FILES = ("database_workload.json", "database_tuning_record.json")


def target_for(backend):
    if backend != "local":
        return TARGETS[backend]
    import tvm
    cores = int(tvm.get_global_func("runtime.NumThreads")())
    return str(tvm.target.Target(f"llvm -num-cores={cores}"))


def case_path(root, backend, scenario, name):
    return root / backend / scenario / name


def database_hashes(root):
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in DATABASE_FILES}


def lower(program, target):
    import tvm
    from tvm import relax

    with target:
        mod = tvm.transform.Sequential([
            relax.transform.DecomposeOpsForInference(),
            relax.transform.CanonicalizeBindings(),
            relax.get_pipeline("zero"),
        ])(program.mod)
    if target.kind.name in ("opencl", "cuda"):
        _inline_shared_reshape(mod)
    return mod


def _inline_shared_reshape(mod):
    """Keep every split output valid when the GPU schedule inlines a reshape."""
    from tvm import tir

    for gv, func in list(mod.functions.items()):
        if not isinstance(func, tir.PrimFunc) or "split" not in gv.name_hint:
            continue
        sch = tir.Schedule(func)
        blocks = sch.get_child_blocks(sch.get_block("root", func_name="main"))
        if len(blocks) < 3 or sch.get(blocks[0]).name_hint != "T_reshape":
            continue
        if not all(sch.get(b).name_hint.startswith("T_split") for b in blocks[1:]):
            continue
        if len(sch.get_consumers(blocks[0])) == len(blocks) - 1:
            # Reverse-inlining just one output can leave the other reads unbound.
            sch.compute_inline(blocks[0])
            mod.update_func(gv, sch.mod["main"])


def load_search(root, report):
    """Check the baseline before invoking a potentially paid generator."""
    case = case_path(root, report["backend"], report["scenario"], report["task_id"])
    if not (case / "result.json").is_file():
        raise ValueError(f"Missing TVM baseline for {report['task_id']}. Run ekb tune for this profile first.")
    receipt = (case / "result.json").read_bytes()
    tuned = json.loads(receipt)
    keys = ("backend", "scenario", "task_id", "source_sha256", "profile_sha256",
            "parameter_seed", "target", "host_target", "host_tvm")
    if (any(tuned[k] != report[k] for k in keys)
            or tuned["status"] != "tuned" or tuned["baseline"] != "TVM"
            or tuned["baseline_correct"] is not True or tuned["baseline_compiled"] is not True
            or not tuned["hardware"] or tuned["tvm"] != report["host_tvm"]
            or [(c["role"], c["seed"]) for c in tuned["checks"]] != [("baseline", i) for i in range(3)]):
        raise ValueError("The tuning result is incomplete or belongs to another workload")
    search = tuned["search"]
    mode = search.get("mode", "metaschedule")
    if mode == NO_SEARCH:
        if (search["reason"] != NO_SEARCH_REASON or search["records"] != 0 or search["database_rows"] != 0
                or search["selection"] != {"kernels": [], "traces": {}}
                or search["rejected"] or search["database_sha256"]
                or any((case / name).exists() for name in DATABASE_FILES)):
            raise ValueError("Invalid TVM no-workload record")
    else:
        if (mode != "metaschedule" or type(search["records"]) is not int
                or not 0 < search["records"] <= search["budget"]["max_trials_global"]
                or len(search["rejected"]) >= 8):
            raise ValueError("Invalid TVM search budget or selection")
        if search["database_sha256"] != database_hashes(case):
            raise ValueError("The tuning database changed after selection")
    return case, tuned, hashlib.sha256(receipt).hexdigest()


def schedule(program, report, root, expected_receipt):
    """Require complete workload coverage and the checked selection."""
    import tvm

    case, tuned, receipt = load_search(root, report)
    if receipt != expected_receipt:
        raise ValueError("TVM baseline changed during program generation")
    search = tuned["search"]
    target = tvm.target.Target(report["target"], host=report["host_target"])
    mod = lower(program, target)
    if report.get("reference_lowering", {}).get("baseline"):
        from .compiler import lower_reference_remainder
        mod = lower_reference_remainder(mod, report["backend"], for_search=True)
    proof = dict(mode=search.get("mode", "metaschedule"), selection=search["selection"],
                 receipt_sha256=receipt, hardware=tuned["hardware"], budget=search["budget"],
                 database_sha256=search["database_sha256"], records=search["records"])
    if proof["mode"] == NO_SEARCH:
        proof["reason"] = NO_SEARCH_REASON
    return selected(mod, target, case, search), proof


def selected(mod, target, case, search):
    """Rebuild the complete schedule that passed the device checks."""
    from .tuning import ranked, apply, verify_no_workloads

    if search.get("mode") == NO_SEARCH:
        verify_no_workloads(mod, target)
        return mod
    for index, choice in enumerate(ranked(mod, target, case)):
        scheduled, selection = apply(mod, target, choice)
        if index < len(search["rejected"]):
            rejected = search["rejected"][index]
            if rejected["selection"] != selection or not rejected["error"]:
                raise ValueError("Missing evidence for rejecting a faster TVM schedule")
        else:
            if selection != search["selection"]:
                raise ValueError("Selected TVM records differ from the checked baseline")
            return scheduled
    raise ValueError("Missing selected TVM records")
