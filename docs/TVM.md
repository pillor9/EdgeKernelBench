# Compiler setup

Use TVM 0.23.0 with matching FFI sources on the host and boards. Install CMake, Ninja, a C++ compiler and LLVM 18 with AArch64 support. Put `llvm-config` on `PATH` and run from the repository root in your Python 3.11 environment.

```bash
export EDGEKERNELBENCH_ROOT="$(pwd)"
export TVM_ROOT="$HOME/tvm-ekb"
git clone --recursive https://github.com/apache/tvm.git "$TVM_ROOT"
git -C "$TVM_ROOT" checkout 75ce1b4d46053b28fa926a6e29aa715b2463dc92
git -C "$TVM_ROOT" submodule update --init --recursive
git -C "$TVM_ROOT" apply --check "$EDGEKERNELBENCH_ROOT/patches/tvm-worker-errors.patch"
git -C "$TVM_ROOT" apply "$EDGEKERNELBENCH_ROOT/patches/tvm-worker-errors.patch"
cmake -S "$TVM_ROOT" -B "$TVM_ROOT/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DUSE_LLVM="$(command -v llvm-config)" \
  -DUSE_RPC=ON -DUSE_CUDA=OFF -DUSE_OPENCL=OFF
cmake --build "$TVM_ROOT/build" --parallel 4
python -m pip install -e "$TVM_ROOT/3rdparty/tvm-ffi" -e "$TVM_ROOT/python"
python -c 'import tvm; from tvm import relax, dlight; from tvm.script import tir; print(tvm.__version__)'
```

The [compiler patch](../patches/README.md) handles build failures in worker
threads. The host uses LLVM. Enable CUDA or OpenCL on the corresponding
[Linux board](DEVICES.md#linux-boards).

## TVM baseline

Install the search dependencies on the Linux board for Jetson or RK3588,
or on the host for Android and local LLVM.

```bash
python3 -m pip install xgboost scipy psutil cloudpickle
```

Run [tuning and evaluation](../README.md#evaluation) on the same device. The paper assigns a budget to each extracted task by backend and computation class. Set `--trials` to the sum of these budgets and `--max-trials-per-task` to the largest one.

MetaSchedule ranks schedules by measured latency. The evaluator checks up to eight combinations in order of weighted cost and selects the first complete graph that matches PyTorch on all three seeds.

Reuse the database root for all workloads in one experiment. Use a fresh directory to retune. Each `result.json` records the trial count in `search.records` and the selected graph’s [peak temporary memory](../EdgeKernelBench/README.md#memory-budgets) in `baseline_memory.peak_bytes`. Increase the budget if a workload has no valid schedule. Graphs without tunable kernels use the native build.
