---
name: wiki
description: Plan an EdgeKernelBench optimization from the task contract, parent run and memory budget. Use to choose L0, L1 or L2, route hardware evidence, or decide when to revisit an earlier candidate.
---

# LEKA optimization wiki

Use the [role prompt](../../README.md#prepare-an-agent-prompt) with the current program and the device guide for [Jetson](../jetson-ncu/SKILL.md), [RK3588](../mali-opencl/SKILL.md) or [Android](../arm-llvm/SKILL.md).

## Shared · Define the experiment

1. Read `get_inputs()`, `get_init_inputs()` and `forward`. Write down dynamic tensors, fixed parameters, output order, shapes, dtypes and reduction axes. For a module, follow the actual evaluation path including residuals, padding and activation order.
2. Identify the parent by task, backend, profile, builder and any edited source hashes. Compare the parent with the closest sibling that tested the same idea. Use the current workload’s `budget_bytes` and `budget_source`. A missing limit leaves memory as a diagnostic. A missing verdict leaves feasibility unknown.
3. Predict how the proposed change affects a launch, an allocation or a dependency. Check the prediction in the lowered program and measure the whole entry.
4. Check all three seeds. Time a correct candidate against the same TVM search on the same target. Accept a latency improvement only with valid paired timing. Check budget eligibility separately.

Benchmark levels describe program size. The LEKA role follows the representation that controls the bottleneck.

### Choose the next role

| First unresolved issue | Evidence to inspect | Owner |
| --- | --- | --- |
| Missing speedup | Stage, seed checks, clock policy, unstable series | HW |
| Tensor crosses several launches or stays live across a skip | Relax consumers and the allocation peak | L0 |
| Sparse output ownership, reduction bottleneck or excess workspace | Canonical block, loop extents and partial buffers | L1 |
| A specific hot body still issues redundant loads | Generated kernel, address sequence and available device evidence | L2 |

When a change crosses a layer boundary, send the owning role the affected region, the evidence and the intended effect. Compare with an earlier branch if the current one has exhausted that opportunity.

## L0 · Graph and live storage

Draw the producer and all consumers of the largest live temporary. For a tensor of B bytes, materializing once and reading once costs B bytes of storage and at least 2B logical bytes of traffic. Cache reuse can reduce external traffic. A view can have zero extra storage. Check the lowered plan before claiming savings.

| Observation | First experiment | Reason to revert |
| --- | --- | --- |
| A fixed projection weight is transposed on every call | Pack it once with `task.parameter` and pass it in builder parameter order | A conversion still executes in the hot path |
| Layout alternates between adjacent operators | Keep the consumer layout across a closed region | Boundary conversions consume the gain |
| A large producer has two consumers | Compare sharing the result with recomputing only a cheap branch | Each output tile now repeats an expensive reduction |
| A skip connection dominates the live set | Shorten other overlapping lifetimes and delay concatenation | The skip still needs the original bytes, or another peak grows |

Prepare fixed state using the parameter and buffer names in the task. Anything derived from a dynamic input stays inside the measured computation. Check whether a weight comes from the module state or the input list before packing it.

Return a complete builder. After changing graph topology or parameter packing, run T01 again. Verify the new operator boundaries before asking L1 to tune them.

## L1 · Scheduling a region

Start with `canonical.py`. Match a Relax call to its PrimFunc, identify spatial and reduction loops and record each buffer's strides. Read the consumer before deciding where a tile should live.

- **Map or broadcast.** Compute adjacent output addresses for adjacent lanes. Fuse a single-use epilogue if it removes a full pass. Respect broadcast axes of extent one.
- **Reduction.** Define who owns one result, how each partial is initialized, which lanes combine it and where the final division occurs. Choose neutral elements independently for maximum, sum and product.
- **Contraction.** Count independent output tiles, reuse per load and accumulator values per worker. Test a narrower tile when the batch is small. Include any extra launch or merge introduced by splitting K.
- **Window or stencil.** Trace one interior point and a padded corner. Account for halos, stride, dilation and grouping. Move input data to shared storage only when several consumers reuse it.
- **Gather or scatter.** Verify the index domain, axis, repeated indices and write ownership. Check the reference before assuming updates commute.

Start with one complete tile and work the last tile by hand. Estimate global workspace as the number of simultaneously live partials times bytes per partial. Verify `scheduled.py` and the generated device loops after T12. If the operation you need to remove still has an external consumer, return the dependency to L0.

## L2 · Target code and data access

Read every entry in `result.json` under `sources`. Map the hot operation to its definition, output address and callers. Start with a small edit to a repeated load, dependency chain or instruction sequence. You can replace the full body within its exported interface.

Preserve the entry signature, buffer bindings, launch geometry and synchronization requirements. Prove alignment for every row and offset. A vector access must stay inside its valid region even when masked stores will discard the result. Check signed values, cancellation, tails and partial workgroups.

Keep the original export as a parent. Edit a working copy and evaluate it with `--native` and the identical builder. A launch change belongs to L1. Deleting a producer generally requires L0. Re-export after either change.

## HW · Interpret evidence

Read `feedback.json` first. For valid timings the speedup is the median of paired baseline-to-candidate ratios. Robust CV is 1.4826 times the median absolute deviation divided by the median. Both latency series and the ratio must each stay at or below 5%. Check `baseline` and `score_scope` before comparing runs. Open `result.json` only for missing context, raw sessions and environment readings.

| Observation | Follow-up |
| --- | --- |
| Compilation failed | Locate the first failing stage and the offending binding, block or signature. Send it to the owner of the edit. |
| Incorrect output | Report the seed, output index and maximum error. Check the first boundary tile or reduction where the parent and child diverge. |
| Correct, `timing.valid=false` | Distinguish a check-only run, unverified clocks and unstable samples. Inspect `timing.unstable_series` before changing code. |
| Correct, valid, slow | Compare entry time and the local change. If the kernel got faster but the entry did not, inspect launches, conversions and other consumers. |
| Budget exceeded | Inspect `memory.peak_event`. Large intermediate bytes point to lifetime and fusion. Large workspace bytes point to partials, tiling or scratch storage. |
| Budget unknown | Check `budget_bytes`, `status`, bounds and `evidence`. Report which evidence is missing. |

Peak temporary memory covers live intermediates and dynamic operator workspaces during one call. Inputs, fixed state and outputs are excluded. `vm_checked` compares the intermediate peak with VM allocations. `plan_only` uses the compiler estimate. For a native edit, `parent_ir` describes the original builder and leaves the budget verdict open.

Check `paper_clock_verified` separately from `timing.valid` for GPU runs. Report what the measurement supports and which layer can act on it. If the cause is unclear, request the smallest measurement that would distinguish the alternatives.

## Keeping the search history

Use the [worktree](../../worktree.py) to compare branches and retrieve the feedback attached to a candidate.

```bash
git -C runs/history log --graph --all --oneline
git -C runs/history diff base edit -- builder.py scheduled.py
git -C runs/history show edit:feedback.json
```

Use `git worktree add` to resume from an earlier candidate. The `--parent` argument records ancestry. For `context.py --run`, pass the original evaluation directory containing the complete `result.json`.
