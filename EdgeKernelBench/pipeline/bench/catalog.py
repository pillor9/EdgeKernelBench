"""Read templates and profiles in the source distribution."""

import hashlib
import importlib.util
from pathlib import Path
from functools import lru_cache

TOOLS = Path(__file__).resolve().parents[2] / "tools"
if not (TOOLS / "materialize.py").exists():
    raise RuntimeError("Use the source checkout and install with pip install -e ./EdgeKernelBench")
_spec = importlib.util.spec_from_file_location("ekb_materialize", TOOLS / "materialize.py")
catalog = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(catalog)
index = lru_cache(None)(catalog.task_index)
profiles = lru_cache(None)(catalog.scenario_profiles)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def get_task(scenario, name):
    if name not in profiles(scenario):
        raise ValueError(f"{name} unavailable for {scenario}. Run ekb list --scenario {scenario}")
    template = index()[name].read_text()
    profile = profiles(scenario)[name]
    source = catalog.render(template, profile, scenario=scenario)
    return source, profile, catalog.profile_sha256(profile)


def load(path, name):
    import torch
    from pipeline.workflow import load_task, TaskLoadConfig
    torch.set_num_threads(1)
    return load_task(path, TaskLoadConfig(task_id=name, parameter_seeds=(0,))).variants[0]
