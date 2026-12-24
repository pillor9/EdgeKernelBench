# EdgeKernelBench

Run `ekb` from the [repository root](../README.md). Each [task](tasks/) has a PyTorch reference and a [scenario](shapes/) that defines its inputs.

```bash
task=ekb_l1_061_gemm
ekb reference --task "$task" --out runs/reference
```

The output contains `task.py`, fixed weights in `state.npz` and three sets of inputs and expected outputs in `reference.npz`. The default backend runs on the host. Use `--backend jetson_gpu`, `rk3588_gpu` or `vivo_cpu` for a device workload.

## Candidates

Submit a Python file defining `build(task)`. Read input specs from `task.input_specs` and fixed state with `task.parameter(name)` or `task.buffer(name)`.

| Interface | Input | Example |
| --- | --- | --- |
| `from_relax` | Expression builder, Relax function or module | [GEMM](../examples/gemm.py) |
| `from_tir` | TensorIR PrimFunc, schedule or single-kernel module | [GEMM](../examples/gemm_tir.py) |
| `BuildResult` | IRModule with a Relax entry and optional PrimFuncs | [Abs](../examples/abs.py) |

Pass dynamic inputs in task order, then fixed arrays in parameter order. TensorIR takes output buffers last. Keep input-dependent work inside the entry.

```bash
ekb eval --task "$task" --candidate examples/gemm_tir.py --check-only --out runs/check
ekb feedback runs/check
```

For a model or agent, replace `--candidate FILE` with `--generator "python examples/agent.py"`. The [generator](../examples/agent.py) reads JSON from stdin and writes Python source to stdout. Use `--feedback-from runs/check` to include the previous result. Run untrusted programs in isolation on both host and device.

## Suites

Use one `<task_id>.py` per task with `--candidates DIR` or pass a generator. Tune each selected workload into the [same database](../docs/TVM.md#tvm-baseline). With no baseline option, the evaluator uses the default TVM build.

```bash
ekb suite --backend jetson_gpu --tasks ekb_l1_001_abs ekb_l1_061_gemm \
  --generator "python examples/agent.py" --tvm-db runs/tvm --out runs/suite
ekb summarize runs/suite
```

## Results

- `feedback.json` reports correctness on three seeds, latency and peak temporary memory. Speedup is the median of the paired ratios `baseline latency / candidate latency`. Both latency series and their ratio must have a robust coefficient of variation (rCV) ≤ 5%.
- The compiler estimates peak temporary memory usage from live intermediate tensors and dynamic operator workspaces. Inputs, fixed state and outputs are excluded. GPU runs check intermediate allocations against VM traces.
- `summary.json` reports Compile@1, Correct@1 and Fast@1.0 over all selected tasks, plus geometric mean speedup over valid runs.

### Memory budgets

`ekb tune` records the selected TVM baseline's peak in `baseline_memory.peak_bytes`. With `--tvm-db`, each agent task uses its own TVM peak as the default budget. To set individual limits, export the available budgets and edit `budget_bytes` in bytes.

```bash
ekb budgets --backend jetson_gpu --tvm-db runs/tvm > budgets.json
ekb eval --backend jetson_gpu --task "$task" --candidate examples/gemm.py \
  --tvm-db runs/tvm --memory-budget budgets.json --out runs/budget-check
```

Unlisted agent tasks use their TVM peak. Use `--memory-budget paper` for the paper's fixed budgets. `ekb suite --agent-set` reports the memory budget satisfaction rate (MBSR) once all 23 tasks have a verdict. A task passes when its peak is at or below its budget.

## Code export

```bash
ekb export --backend rk3588_gpu --task "$task" --candidate examples/gemm.py --offline --out runs/code
```

The export includes Relax, scheduled TensorIR and target code (`.cl`, `.cu` or `.ll`). CUDA export runs on Jetson. To export the tuned TVM baseline, pass `--tvm-db runs/tvm` and omit `--candidate`.
