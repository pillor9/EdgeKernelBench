# LEKA

The Layered Edge Kernel Agent refines a program across three representations. The hardware-sensing agent uses device measurements to guide the search.

| Agent | Scope |
| --- | --- |
| [L0 · Graph](prompts/L0.md) | Relax graph, layout and fixed weights |
| [L1 · Schedule](prompts/L1.md) | TensorIR loops, parallelism and storage |
| [L2 · Kernel](prompts/L2.md) | CUDA, OpenCL C or LLVM IR kernel bodies |
| [HW · Hardware](prompts/HW.md) | Read-only analysis of correctness, latency and memory |

**Skills** &nbsp; [Wiki](skills/wiki/SKILL.md) · [Jetson / NCU](skills/jetson-ncu/SKILL.md) · [Mali / OpenCL](skills/mali-opencl/SKILL.md) · [Arm / LLVM](skills/arm-llvm/SKILL.md)

## Prepare an agent prompt

From the repository root, run [context.py](context.py) for one role and target. It combines the workload, its memory budget when available, and the relevant sections of the wiki and device guide. Supply the current program alongside the prompt. Use `--run DIR` for feedback from the original `ekb eval` directory. For [memory budgets](../EdgeKernelBench/README.md#memory-budgets), pass the same `--tvm-db` and `--memory-budget` options as in evaluation.

```bash
python LEKA/context.py --role L1 --backend rk3588_gpu --task ekb_l1_069_globalaveragepool_2d --reference
```

## Optimize a kernel

[T01](lowering.py) turns a Relax builder into an editable TensorIR schedule. [T12](../EdgeKernelBench/pipeline/bench/worker.py) compiles the selected schedule for the device. The [worktree](worktree.py) keeps a local Git history for this workload.

```bash
task=ekb_l1_001_abs
backend=jetson_gpu
python LEKA/lowering.py t01 --backend "$backend" --task "$task" --candidate examples/abs.py --out runs/l1
# Inspect canonical.py and edit schedule_tir in runs/l1/builder.py.
python LEKA/lowering.py t12 --backend "$backend" --task "$task" --candidate runs/l1/builder.py --out runs/l2
python LEKA/worktree.py runs/history base runs/l2

# Edit the kernel body in runs/l2/candidate_0.cu.
ekb eval --backend "$backend" --task "$task" --candidate runs/l2/builder.py --native runs/l2 --out runs/device
python LEKA/worktree.py runs/history edit runs/l2 --parent base --evaluation runs/device
git -C runs/history diff base edit -- candidate_0.cu
```

To try a different edit, restore `base` into `runs/retry` with `git -C runs/history worktree add --detach ../retry base`. Save it under a new name with `--parent base`.

For a tuned comparison, pass the same `--tvm-db` to T12 and evaluation. Native runs report diagnostic timings and the parent IR memory estimate.
