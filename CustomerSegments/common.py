"""Shared pieces for bench.py, compare.py, build_submission.py and the tests (not part of the submission).

An approach file in approaches/ holds only the STUDENT SECTION (the two functions). build_text() puts
it back into the teacher's starter. Lines ending in "# dev" are only for the experiments: they are
dropped from the built file.
"""

import importlib.util
import os
import sys
import types

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ORIGINAL = os.path.join(HERE, "Segments_original.py")
BEGIN = "# STUDENT SECTION - change only the code between these two banners\n"
END = "# SUPPLIED HELPERS - do not change (the evaluator uses its own copy)\n"
RULE = "# " + "=" * 70 + "\n"
API = ("prepare_features", "cluster_customers")


def _official():
    spec = importlib.util.spec_from_file_location("Segments_original", ORIGINAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


official = _official()


def section(text):
    """Start and end offsets of the student section inside a full Segments file."""
    a = text.index(BEGIN) + len(BEGIN) + len(RULE)
    b = text.index(END) - len(RULE)
    assert text[a - len(RULE):a] == RULE and text[b:b + len(RULE)] == RULE
    return a, b


def build_text(path, final=True):
    with open(ORIGINAL, encoding="utf-8") as f:
        original = f.read()
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    if final:
        lines = [ln for ln in lines if not ln.rstrip().endswith("# dev")]
    a, b = section(original)
    return original[:a] + "\n\n" + "\n".join(lines).strip("\n") + "\n\n\n" + original[b:]


def resolve(spec):
    """'mixture+legacy=no' -> (path, {'legacy': 'no'}). Names are looked up in approaches/."""
    parts = spec.split("+")
    for cand in (parts[0], os.path.join(HERE, "approaches", parts[0] + ".py"), os.path.join(HERE, parts[0])):
        if os.path.isfile(cand):
            path = os.path.abspath(cand)
            break
    else:
        raise FileNotFoundError(spec)
    opts = {}
    for p in parts[1:]:
        k, v = p.split("=", 1)
        try:
            opts[k] = int(v)
        except ValueError:
            opts[k] = v
    return path, opts


def load(spec, **extra):
    """A fresh module with the two functions."""
    path, opts = resolve(spec)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if BEGIN not in text:
        text = build_text(path, final=False)
    mod = types.ModuleType("candidate")
    mod.__file__ = os.path.join(HERE, "Segments.py")
    exec(compile(text, path, "exec"), mod.__dict__)
    mod._SEG_CFG = dict(opts, **extra)
    return mod


def run(mod, df):
    """What the evaluator does with one dataset. Returns the checked labels."""
    X = mod.prepare_features(df.copy())
    return official.check_output(X, mod.cluster_customers(np.asarray(X)), len(df))


def ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    return adjusted_rand_score(a, b)


def paired(a, b):
    """Mean of a - b and its standard error over paired samples."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return float(d.mean()), float(d.std(ddof=1) / len(d) ** 0.5) if len(d) > 1 else 0.0


if __name__ == "__main__":
    sys.stdout.write(build_text(resolve(sys.argv[1])[0], final="--dev" not in sys.argv))
