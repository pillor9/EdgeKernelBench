# Adding hardware

EdgeKernelBench shares the same PyTorch tasks and correctness checks across devices.
Start with the backend closest to your target.

| Backend | Target | Execution |
| --- | --- | --- |
| `jetson_gpu` | CUDA on Jetson | SSH worker |
| `rk3588_gpu` | OpenCL on Mali | SSH worker |
| `vivo_cpu` | LLVM on Android AArch64 | Host cross-compilation and RPC over ADB |

For a compatible device, follow the [device setup](DEVICES.md). Use `--ssh ALIAS`
for a Linux board or set `VIVO_SERIAL` for Android.

## Adapt an existing backend

1. **Compilation.** Register the TVM target and workload scenario in [compiler.py](../EdgeKernelBench/pipeline/bench/compiler.py). Set the device limits and host target in [baselines.py](../EdgeKernelBench/pipeline/bench/baselines.py).
2. **Execution.** Follow the existing backend through `cli.py`, `doctor.py`, `transport.py` and `worker.py` in [pipeline/bench](../EdgeKernelBench/pipeline/bench/). Adapt the connection, device selection and runtime settings.
3. **Evaluation.** Configure the [tuning runner](../EdgeKernelBench/pipeline/bench/tuning.py) and clock checks. Keep the worker's paired timing protocol consistent with [measurement.py](../EdgeKernelBench/pipeline/workflow/measurement.py) and [suite.py](../EdgeKernelBench/pipeline/bench/suite.py).

For `--agent-set`, register the scenario and 23 matching task profiles in [pipeline/memory](../EdgeKernelBench/pipeline/memory/).
For LEKA, map the backend to a [device skill](../LEKA/skills/) in [context.py](../LEKA/context.py).

## Check the port

From the repository root, set `backend` to the registered name and run a small task.

```bash
backend=jetson_gpu
ekb doctor --backend "$backend"
ekb eval --backend "$backend" --task ekb_l1_001_abs \
  --candidate examples/abs.py --check-only --out runs/device-check
ekb feedback runs/device-check
```

Check all three seeds and the peak temporary memory estimate. Then [tune the TVM baseline and measure latency](../README.md#evaluation) on the new device.
