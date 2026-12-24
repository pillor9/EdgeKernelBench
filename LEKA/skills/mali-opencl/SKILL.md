---
name: mali-opencl
description: Optimize OpenCL kernels on the RK3588 Mali-G610, estimate temporary storage and diagnose timing drift across measurement sessions.
---

# RK3588 · Mali-G610

## Shared · Trace the OpenCL launch

Use `rk3588_gpu` for Smart AIoT. Check the board with `ekb doctor --backend rk3588_gpu`. Read the scheduled thread bindings and definitions in `candidate_*.cl`. A declaration may appear in several files. Match each buffer to its writer and consumers.

For host inspection, set `task` to the current task ID and `builder` to its Python candidate.

```bash
python LEKA/lowering.py t12 --backend rk3588_gpu --task "$task" \
  --candidate "$builder" --offline --out runs/mali-code
```

For native edits, export on the board by omitting `--offline` and choosing a fresh output directory. Use the same target and TVM database for export and evaluation.

## L0 · Trace global traffic

A tensor of `S` bytes written once and read in full by `R` consumers causes `(1 + R) × S` logical bytes of traffic. Use this estimate to rank intermediates. Actual DRAM traffic depends on cache reuse.

- For one consumer, check whether both stages can share an output tile and eliminate the global write.
- For multiple consumers, count repeated work at tile boundaries and any remaining materialization. Compare recomputation with keeping the value live.
- For a layout conversion, follow the new strides through the next launch and include any conversion back to the entry layout.

Use `memory.peak_event` and the lowered allocation plan to locate overlapping buffers. Removing a large buffer outside that interval may reduce traffic while leaving the peak unchanged.

## L1 · Map work-items and storage

For a flat output of `N` elements, `V` outputs per item and `G` items per group, the launch needs `ceil(N / (V × G))` groups. Check how many groups remain after increasing `V`. Count active items in the final group and test alignment at row boundaries.

Write out the addresses for consecutive local IDs. Compare contiguous access across items against contiguous access within each item. Use the target's work-group limits and inspect the emitted local size.

| Storage | Scope | Cost to inspect |
| --- | --- | --- |
| TensorIR `local` | Private to a work-item | Live values and spill risk |
| TensorIR `shared`, OpenCL `__local` | One work-group | Cooperative loads, barriers and reuse |
| Global temporary | Between launches | Materialization, overlapping lifetimes and extra launches |

If each of `O` outputs needs `P` partials of `s` bytes, their global buffer alone occupies `O × P × s` bytes. Add overlapping storage at the same point in execution. Compare the full plan with the workload budget.

## L2 · Rewrite the OpenCL body

Keep entry signatures, address spaces and launch dimensions. Within a group, redistribute work among items if every output still has a unique writer or a defined combination rule. Request a new group size or launch sequence from L1.

1. Trace `get_group_id` and `get_local_id` through the first and last active tiles. Check both the input and output index ranges.
2. For `vload4`, a row offset `j` must satisfy `j + 4 <= width`. Handle the remaining elements with bounded scalar accesses. Check each row's base when using aligned vector pointers.
3. Keep every work-item on the same sequence of group barriers. Guard data accesses in partial groups. A dependency across groups requires a separate synchronization mechanism.
4. Compare the compiled launch sequence and full-entry latency with the parent. Report any new global storage to L1.

## HW · Diagnose timing drift

Set `run` to a completed timed evaluation directory.

```bash
ekb feedback "$run"
python LEKA/skills/mali-opencl/scripts/sessions.py "$run"
```

The evaluator retains ten pairs in each of ten sessions after discarding the first pair of each session. A is the candidate and B is the baseline. For either program, `ab_over_ba` divides its AB median by its BA median. Values above one mean that program took longer in AB order.

| Observation | Next check |
| --- | --- |
| Both programs have low within-session rCV and high between-session rCV | Compare session medians, clock samples, temperature and `rk_allocator`. |
| Candidate AB/BA exceeds one and baseline AB/BA falls below one | Both run slower when first. Inspect warmup and launch order. |
| Only the candidate varies | Compare launch counts, temporary storage and edge groups with the parent. |
| Speedup is steady but either latency has rCV above 5% | Retain all sessions and request a repeat. |

Read `timing.valid`, `paper_clock_verified` and `memory.within_budget` independently. Match the `--rk-big-cores` setting across runs. The memory-controller readings bracket each session. If the only evidence is a change in those snapshots, request another run before attributing the drift.
