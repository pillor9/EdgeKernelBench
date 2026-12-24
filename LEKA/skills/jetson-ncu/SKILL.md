---
name: jetson-ncu
description: Optimize CUDA workloads on Jetson AGX Orin. Use for SM 87 launch mapping, CUDA body rewrites and Nsight Compute analysis of EdgeKernelBench runs.
---

# Jetson AGX Orin · CUDA

## Shared · Trace the launch sequence

Use `jetson_gpu` for Embodied Robotics. The compiler targets `sm_87`. Check connectivity with `ekb doctor --backend jetson_gpu`. Follow one output from `scheduled.py` to the CUDA definition and its consumers.

Record the grid, block dimensions and logical bytes per output. If a trace is available, distinguish the duration of one call from the total contribution of repeated calls to an entry.

## L0 · Find costly launch boundaries

Rank candidate regions by the number of launches, the size of intermediate tensors and their last use. A single-use tensor of `S` bytes written and read in full accounts for `2 × S` logical bytes of traffic.

- For a chain of short launches, test a closed producer-consumer region. Verify that lowering actually removes a launch and a materialization.
- For a shared producer, identify every consumer. Count any work duplicated by fusion, including recomputation across neighboring tiles.
- For a layout change, include the boundary conversions and inspect the downstream strides.

Compare the old and new allocation peaks. A faster region can still increase the whole program's temporary storage if other intermediates stay live longer.

## L1 · Size the grid and tile

For an output with extents `M × N` and one `H × W` tile per block, each independent plane needs `ceil(M/H) × ceil(N/W)` blocks. Divide useful elements by allocated tile slots to estimate edge waste. Check how tile growth affects both the block count and reuse.

1. Map consecutive lanes of a warp to addresses in the hottest load and store. Check whether row crossings introduce a stride or leave many lanes inactive.
2. Count shared bytes for each live tile, padding and pipeline stage. Compare direct loads with staging when data has few consumers. Account for barriers before reading and reusing shared storage.
3. Inspect generated predicates and unrolling. If larger tiles save loads but slow the entry, compare a smaller tile while holding the other schedule choices fixed.

Keep block-local resource use separate from global intermediate allocation. Use the lowered plan for the temporary memory budget.

## L2 · Rewrite CUDA within a launch

Preserve the exported `__global__` signatures, launch bounds, grid and buffer bindings. Redistribute work inside a block or replace its compute body. Coordinate changes to launch geometry with L1.

- Substitute adjacent thread indices into the address expressions. Look for redundant reads and opportunities to reuse a value across independent instructions.
- For vector width `V` bytes, check `(base + row × stride + offset) % V` in bytes for every row. A nonzero remainder calls for a narrower access or a scalar prefix. Bound the final vector load and store independently.
- Trace the last partial block through every barrier and warp collective. Match each participant mask to the lanes that execute the operation.
- Check whether more independent work increases live values and register pressure. Compare the entire entry with the parent after validating the edited export.

## HW · Profile with Nsight Compute

Use a Jetson SSH account with counter access. Set `task` to the current task ID and `builder` to the Python file used in the timed evaluation.

```bash
ekb eval --backend jetson_gpu --task "$task" --candidate "$builder" \
  --check-only --ncu --out runs/jet-profile
python LEKA/skills/jetson-ncu/scripts/ncu.py runs/jet-profile/ncu.csv
```

Match the timed run's `--tvm-db` and, for a native edit, `--native DIR`. NCU collects up to 32 launches during correctness checks with clock and cache control disabled. Multiple seeds may repeat a launch and a long program may exceed the capture.

The reader groups samples by kernel name, grid and block. Match the group to its source and inspect the available sample count for each metric.

| Field | NCU metric | Interpretation |
| --- | --- | --- |
| `duration_us` | `gpu__time_duration.sum` | Median launch duration. Check call frequency in an entry trace. |
| `sm_pct` | `sm__throughput.avg.pct_of_peak_sustained_elapsed` | High throughput warrants checking redundant instructions and arithmetic reuse. |
| `l2_pct` | `lts__throughput.avg.pct_of_peak_sustained_elapsed` | Cache throughput. Check intermediate traffic and lane addresses. Hit rate requires a separate metric. |
| `active_warps_pct` | `sm__warps_active.avg.pct_of_peak_sustained_active` | Low activity warrants checking grid size and per-block resources. |

If counters are unavailable or multiple call sites share a group, state what remains unresolved. Use the unprofiled 20-pair evaluation for latency. Record `timing.valid`, `paper_clock_verified` and `memory.within_budget` separately.
