"""Observe the VM's actual global storage requests in an untimed device run.

Match calls to register writes, so losing the storage handle does not release
a block still referenced by a tensor or view. Outputs are excluded by identity.
Only linear VM programs with an unambiguous storage ABI qualify.
"""

import math
import re

import numpy as np

_CALL = re.compile(r"call\s+(\S+)\s+in:\s*(.*?)\s+dst:\s*(%\w+)")


def observe(ex, dev, args, entry, options):
    import tvm

    lines = ex.as_text().split(f"@{entry}:\n", 1)[1].split("\n\n", 1)[0].splitlines()
    calls = []
    for line in lines:
        if line.strip().startswith("ret "):
            break
        match = _CALL.fullmatch(line.strip())
        if not match:
            raise ValueError("Nonlinear or unknown VM instruction")
        name, inputs, dest = match.groups()
        calls.append((name, re.findall(r"%\w+", inputs), dest, inputs))
    else:
        raise ValueError("No explicit VM return")
    output = line.split()[1]
    cursor = 0
    registers = {}
    blocks = []
    live = []

    def step(func, symbol, before, ret, *actual):
        nonlocal cursor
        if before:
            return
        name, refs, dest, inputs = calls[cursor]
        cursor += 1
        if name != symbol:
            raise ValueError("Executed call does not match VM listing")
        ids = set()
        if name == "vm.builtin.alloc_storage":
            _, shape, device_id, dtype, scope = actual
            if str(scope) not in ("", "global") or int(device_id) not in (0, -1):
                raise ValueError("Unrecognized VM storage scope")
            size = math.prod(int(x) for x in shape) * np.dtype(str(dtype)).itemsize
            ids.add(len(blocks))
            blocks.append({"bytes": int(size), "allocated_at": cursor, "device_index": int(device_id)})
        elif name in {"vm.builtin.alloc_tensor", "vm.builtin.reshape", "vm.builtin.copy",
                      "vm.builtin.view", "runtime.TVMTensorCreateView"}:
            # Shape and offset operands do not own the underlying tensor storage.
            if refs and inputs.split(",", 1)[0].strip().startswith("%"):
                ids.update(registers.get(refs[0], ()))
        elif name == "vm.builtin.make_tuple":
            for ref in refs:
                ids.update(registers.get(ref, ()))
        elif dest != "%void" and name != "vm.builtin.null_value":
            raise ValueError(f"Unsupported value-producing instruction {name}")
        if dest != "%void":
            registers[dest] = ids
        live.append(set().union(*registers.values()))

    vm = tvm.relax.VirtualMachine(ex, dev, **options)
    vm.set_instrument(step)
    value = vm[entry](*args)
    dev.sync()
    if cursor != len(calls):
        raise ValueError("Incomplete VM trace")
    excluded = registers.get(output, set())
    for idx, block in enumerate(blocks):
        block.update(output=idx in excluded, last_live_at=max(i for i, group in enumerate(live, 1) if idx in group))
    peak = max((sum(blocks[i]["bytes"] for i in group - excluded) for group in live), default=0)
    return {"method": "vm.set_instrument", "intermediate_peak_bytes": peak,
            "storage_requests": blocks, "calls": cursor,
            "scope": "VM global storage only. Operator-internal workspaces are not visible to this trace."}
