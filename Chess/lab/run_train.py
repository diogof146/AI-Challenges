"""Train a built agent file with chosen hyperparameters: run_train.py FILE '{"minutes": 30, "alpha": 0.005}'."""
import importlib.util
import json
import sys

path, kwargs = sys.argv[1], json.loads(sys.argv[2])
spec = importlib.util.spec_from_file_location("agent", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.train(**kwargs)
