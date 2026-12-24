---
name: arm-llvm
description: Optimize Android CPU workloads on the iQOO Neo9S Pro+ with TensorIR, AArch64 LLVM IR, NDK linking and device measurements over RPC.
---

# Android · AArch64

## Shared · Trace one output

Use `vivo_cpu` for Mobile and Personal Intelligence. The host targets generic AArch64 Android. The phone runs eight TVM workers. Identify a contiguous axis, the independent output tiles and the longest dependency chain. Follow them from `scheduled.py` to `candidate_0.ll` and the assembly.

In the commands below, set `task` to the current task ID and `builder` to its Python candidate. For tuned comparisons, use the same `--tvm-db` for export and evaluation.

## L0 · Account for layout costs

For a tensor with `N` elements of `s` bytes each, a full copy adds at least `2 × N × s` logical bytes of traffic. Small batches offer few opportunities to amortize that cost.

- Compare a view, indexing in the consumer and a contiguous copy. Check whether the resulting inner loop still has unit stride.
- Pack only fixed state ahead of time. Count each conversion of a dynamic tensor inside the measured entry.
- For a value with several consumers, trace the last use in each layout. Two live layouts may raise the peak even if one consumer gets faster.

Check the resulting call sequence and the allocation at the peak before choosing a new layout for the next region.

## L1 · Partition work and vectorize

1. Count independent tiles. With `T` equal-cost tiles, a balanced partition across eight workers gives each worker either `floor(T/8)` or `ceil(T/8)` tiles. Check how the schedule handles the remainder and how much work reaches the last worker.
2. Parallelize an outer loop with disjoint writes. Neighboring workers that update the same cache line can slow each other down. Compare wider contiguous chunks and measure the cost of dispatch for short loops.
3. Trace the stride of each inner-loop operand. A 128-bit vector holds four FP32 values. For width `W`, check the `W // 4` complete vectors and the `W % 4` remaining elements. Keep loop-carried dependencies out of the vectorized axis.
4. For private scratch, count the bytes per worker and the number of workers that may hold them concurrently. Compare the estimate with the workspace bounds in the compiler plan.

Inspect `scheduled.py` for the parallel region and the final predicate. Confirm vector instructions in assembly.

## L2 · Rewrite the compute loop

Use LLVM 18 to inspect the target code.

```bash
python LEKA/lowering.py t12 --backend vivo_cpu --task "$task" \
  --candidate "$builder" --out runs/arm-l2
llc -mtriple=aarch64-linux-android -relocation-model=pic -filetype=asm \
  runs/arm-l2/candidate_0.ll -o runs/arm-l2/kernel.s
```

Find the inner loop in the compute function. Separate wrapper checks and prologue saves from repeated operations.

| Assembly evidence | Candidate change | Verify |
| --- | --- | --- |
| Scalar loads at adjacent addresses | Combine independent lanes | Row bounds, offset alignment and tail coverage |
| Repeated broadcasts | Reuse a value across independent vectors | Live ranges and register pressure |
| Long dependent arithmetic chain | Interleave independent operations | Floating-point order and output error |
| Repeated stack traffic in the loop | Shorten live ranges | Spill traffic and instruction count |

Keep the exported signatures, target triple, data layout and packed imports. Use only alignment and aliasing properties guaranteed by the inputs. Rebuild the edited LLVM IR with the NDK before testing on the phone.

```bash
ekb export --backend vivo_cpu --task "$task" --candidate runs/arm-l2/builder.py \
  --native runs/arm-l2 --link --out runs/arm-link
```

## HW · Measure on the phone

Follow the Android setup in `docs/DEVICES.md`. Check RPC connectivity and run the selected builder.

```bash
ekb doctor --backend vivo_cpu
ekb eval --backend vivo_cpu --task "$task" --candidate "$builder" --out runs/arm-device
ekb feedback runs/arm-device
```

For a native edit, use the exported builder with `--native runs/arm-l2`. Its memory estimate describes the parent IR.

- Check `hardware.threads` in `result.json` and inspect the 20 retained pairs. Compare candidate and baseline drift alongside available frequency and thermal readings.
- Read `memory.evidence` and workspace bounds separately. The RPC path uses the compiler plan for intermediate storage.
- If only host assembly or a link result is available, report the instruction-level observation and request a timed phone run. If both timings drift, repeat under similar thermal conditions before assigning a cause.
