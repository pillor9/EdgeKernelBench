# Running on a device

The host prepares the PyTorch inputs and expected outputs.
The target executes the compiled program and measures latency.
For other targets, see [Adding hardware](HARDWARE.md).

| Target | Install on the device | Connection |
| --- | --- | --- |
| Jetson AGX Orin | Python 3.10+, NumPy, TVM with CUDA and LLVM, CUDA toolkit and driver | SSH |
| RK3588 | Python 3.10+, NumPy, C++ linker, TVM with OpenCL and LLVM, Mali driver and OpenCL loader | SSH |
| Android | Matching arm64 TVM C++ RPC server, runtime libraries and shell utilities | ADB |

For the [TVM baseline](TVM.md#tvm-baseline), install MetaSchedule dependencies
on the Linux boards or on the host for Android.

## Linux boards

Use the [same TVM and FFI sources](TVM.md) on the host and board. In the
board's TVM checkout, choose the configuration for your target.

```bash
# Jetson, inside the board's TVM checkout
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_LLVM="$(command -v llvm-config)" -DUSE_CUDA=/usr/local/cuda -DUSE_RPC=ON

# RK3588, inside its TVM checkout, with OpenCL development headers installed
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_LLVM="$(command -v llvm-config)" -DUSE_OPENCL=ON -DUSE_RPC=ON
```

Build and install on that board.

```bash
cmake --build build --parallel 2
python3 -m pip install numpy -e ./3rdparty/tvm-ffi -e ./python
python3 -c 'import tvm, numpy; print(tvm.__version__, numpy.__version__)'
```

Set up SSH keys and verify host keys for the aliases `jetson` or `rk3588`.
To override an alias, use `--ssh ALIAS` or set `EKB_JETSON_SSH` or
`EKB_RK3588_SSH`. Run from the host, substituting `jetson_gpu` for Jetson.

```bash
backend=rk3588_gpu
ekb doctor --backend "$backend"
ekb eval --backend "$backend" --task ekb_l1_001_abs --candidate examples/abs.py --out runs/board-abs
```

The SSH user runs a temporary worker with IR, parameters and all three
references. Allow room in `/tmp` for these files plus 256 MiB. Choose
`--remote-tmp DIR` to stage elsewhere. The worker removes its staging
directory after the run. Inspect `worker.log` on the host for errors.

### RK3588

Use `--rk-big-cores` to pin the worker to cores 4–7. The evaluator runs ten OpenCL sessions with ten retained pairs each. Increase `--timeout` for long runs (default 7,200 seconds on RK3588 and 600 elsewhere).

## Android CPU

Install ADB, NDK r26d and LLVM 18 on the host. Build TVM's Android runtime
and RPC server from the pinned source using the same FFI revision. From the
TVM root, with `ANDROID_NDK_HOME` set, use a separate Android build tree.

```bash
cmake -S . -B build-android -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared \
  -DCMAKE_BUILD_TYPE=Release -DUSE_LLVM=OFF -DUSE_RPC=ON -DUSE_CPP_RPC=ON -DUSE_RANDOM=ON
cmake --build build-android --target tvm_rpc --parallel 4
```

Collect `tvm_rpc`, `libtvm_runtime.so` and all their non-system dependencies in
a host folder, for example `android-runtime/`. Include `libtvm_ffi.so` and
`libc++_shared.so` if dynamically linked. Use the NDK's `llvm-readelf -d` to
inspect each binary. Return to the benchmark root. Enable USB debugging,
authorize the host, then choose the serial shown by ADB. On Linux replace
`darwin-x86_64` with `linux-x86_64`.

```bash
adb devices -l
export VIVO_SERIAL=YOUR_SERIAL
export VIVO_NUM_THREADS=8
export VIVO_RPC_PORT=9490
export TVM_NDK_CC="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android28-clang"
adb -s "$VIVO_SERIAL" shell mkdir -p /data/local/tmp/vivo_tvm
adb -s "$VIVO_SERIAL" push android-runtime/. /data/local/tmp/vivo_tvm/
adb -s "$VIVO_SERIAL" shell chmod 755 /data/local/tmp/vivo_tvm/tvm_rpc
ekb doctor --backend vivo_cpu
bash EdgeKernelBench/tools/vivo_rpc.sh
ekb eval --backend vivo_cpu --task ekb_l1_001_abs --candidate examples/abs.py --out runs/phone-abs
```

The helper forwards RPC through ADB and requests eight CPU threads. To cross-compile and link without the phone, run

```bash
ekb export --backend vivo_cpu --task ekb_l1_001_abs --link --out runs/android-link
```

## Comparing measurements

Use an idle target and record power mode, clocks and temperature. The
reference settings are Jetson MAXN at approximately 1.3 GHz and RK3588 at
1 GHz. The worker reads GPU clock controls before and after timing and
leaves them unchanged. Add `--require-clock` to a timed GPU evaluation
or suite to reject missing or out-of-range readings.
