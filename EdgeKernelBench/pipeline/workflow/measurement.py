"""Recompute latency and stability from complete device session evidence."""

import math
import statistics

from .stability import robust_coefficient_of_variation


def recompute(sessions, backend):
    mali = backend == "rk3588_gpu"
    count = 10 if mali else 20
    if len(sessions) != (10 if mali else 1):
        raise ValueError("Missing timing session")
    seen = set()
    identity = None
    values = {"candidate": [], "baseline": []}
    for session in sessions:
        domain = dict(session["domain"])
        token = domain.pop("session_id")
        if token in seen or not token or domain["backend"] != backend:
            raise ValueError("Duplicate session or wrong backend")
        seen.add(token)
        if identity is None:
            identity = domain
        config = session["config"]
        if (domain != identity or session["environment"]["eligible"] is not True
                or config["scored_pair_count"] != count or config["outer_pairs"] != count + 1
                or config["discard_first_outer_pair"] is not True or config["first_order"] != "AB"
                or config["max_rcv"] != 0.05 or len(session["samples"]) != 2 * (count + 1)):
            raise ValueError("Unexpected timing domain, protocol or sample count")
        basis = "fixed_dispatch_count" if mali else "matched_scored_measurement_budget"
        floor = config["minimum_warmup_duration_ms_per_side"]
        if (config["evaluator_target_window_ms"] != 100 or config["warmup_duration_basis"] != basis
                or config["evaluator_maximum_number"] != (1 if mali else 1000)
                or config["warmup_minimum_invocations"] != (10 if mali else 5)
                or floor not in ((0,) if mali else (0, 100))
                or session["warmup"]["duration_basis"] != basis
                or domain["measurement_boundary"] != "relax_entry_closure"):
            raise ValueError("Unexpected timing policy")
        for arm in values:
            warm = session["warmup"][arm]
            probe = session["non_scored_probe"][arm + "_ms"]
            if not math.isfinite(probe) or probe <= 0:
                raise ValueError("Invalid latency probe")
            expected_number = 1 if mali else min(1000, math.ceil(100 / probe))
            expected_warmup = 0 if mali else max(floor, probe * expected_number * count)
            number = session["evaluator_numbers"][arm]
            if (type(number) is not int or number != expected_number
                    or type(warm["invocations"]) is not int or (mali and warm["invocations"] != 10)
                    or not math.isclose(warm["target_duration_ms"], expected_warmup, rel_tol=1e-12)
                    or warm["invocations"] < (10 if mali else 5) or warm["invocations"] % number
                    or not math.isfinite(warm["elapsed_ms"]) or warm["elapsed_ms"] <= 0
                    or not warm["elapsed_ms"] >= warm["target_duration_ms"]):
                raise ValueError("Incomplete warmup")
        for i, sample in enumerate(session["samples"]):
            pair, offset = divmod(i, 2)
            order = "AB" if pair % 2 == 0 else "BA"
            leg = "candidate" if order[offset] == "A" else "baseline"
            ms = sample["latency_ms"]
            if (sample["sequence_index"] != i or sample["pair_index"] != pair
                    or sample["order"] != order or sample["leg"] != leg
                    or sample["discarded"] is not (pair == 0) or sample["repetition_index"] != 0
                    or type(ms) not in (float, int) or not math.isfinite(ms) or ms <= 0):
                raise ValueError(f"Inconsistent pair {pair}")
            if pair:
                values[leg].append(ms)
    a, b = values["candidate"], values["baseline"]
    ratios = [y / x for x, y in zip(a, b, strict=True)]
    rcv = {name: robust_coefficient_of_variation(series)
           for name, series in dict(values, speedup=ratios).items()}
    return dict(pairs=len(a), candidate_ms=statistics.median(a), baseline_ms=statistics.median(b),
                median_speedup=statistics.median(ratios), rcv=rcv, stable=max(rcv.values()) <= .05)
