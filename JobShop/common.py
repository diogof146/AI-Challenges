"""Shared helpers for the benchmarks (not part of the submission)."""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import JobShopMH_original as official  # noqa: E402

PUBLIC = ["tiny3x3", "workshop6x6", "ta01", "ta11"]
SMALL_OPTIMA = {"tiny3x3": 11, "workshop6x6": 149}  # proven with an exact search
OFFICIAL_SEEDS = [7, 42, 2026]


def load_refs():
    with open(os.path.join(HERE, "cases", "refs.json")) as f:
        refs = json.load(f)
    for name, opt in SMALL_OPTIMA.items():
        refs[name] = {"optimum": opt, "upper": opt, "lower": opt}
    return refs


def suite(spec):
    """[(name, path)] for a comma list of suites: public, ta, classic or any folder in cases/.

    A suffix filters by size: "classic:big" keeps instances with at least 200 operations,
    "classic:mid" 100-199, "classic:small" fewer than 100.
    """
    out = []
    for part in spec.split(","):
        name, _, size = part.partition(":")
        if name == "public":
            items = [(n, os.path.join(HERE, "instances", n + ".txt")) for n in PUBLIC]
        else:
            d = os.path.join(HERE, "cases", name)
            items = [(f[:-4], os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".txt")]
        if size:
            keep = []
            for n, path in items:
                with open(path) as f:
                    j, m = map(int, f.readline().split())
                ops = j * m
                if (size == "big" and ops >= 200) or (size == "mid" and 100 <= ops < 200) or \
                        (size == "small" and ops < 100):
                    keep.append((n, path))
            items = keep
        out += [it for it in items if it[0] not in {n for n, _ in out}]
    return out


def gap(makespan, lb):
    return 100.0 * (makespan / lb - 1)


def official_score(runs):
    """Mean normalized gap over runs, rounded like the ranking (3 decimals of a percent)."""
    return round(sum(gap(r["makespan"], r["lb"]) for r in runs) / len(runs), 3)
