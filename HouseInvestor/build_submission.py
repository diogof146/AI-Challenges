"""Build the submission: the teacher's starter with only the STUDENT SECTION replaced.

    python build_submission.py                  # approaches/investor2.py -> HouseAI.py + the W09 file
    python build_submission.py --no-memory      # same, without the memory of earlier listings
    python build_submission.py X out.py         # approaches/X.py -> out.py
    python build_submission.py --check          # are HouseAI.py and the W09 file up to date?

The section comes from the approach file, with its helpers copied into each function that uses
them. Everything else is byte for byte HouseAI_original.py. The result is then verified: same text
outside the section, it compiles, the three signatures are the starter's, each function also runs
when it is taken out of the file on its own, and the teacher's local evaluation is 60/60 valid.
"""

import inspect
import io
import os
import sys
import types
from contextlib import redirect_stdout

import common

SUBMISSION = "AI_2026_G07_51084_51529_51258_W09.py"
MEMORY_ON = '"memory": True'


def build(approach, memory=True):
    text = common.build_text(common.resolve(approach)[0], final=True)
    if not memory:
        assert text.count(MEMORY_ON) == 1
        text = text.replace(MEMORY_ON, '"memory": False')
    return text


def module_from(text, name="built"):
    mod = types.ModuleType(name)
    mod.__file__ = os.path.join(common.HERE, "HouseAI.py")
    exec(compile(text, name, "exec"), mod.__dict__)
    return mod


def verify(text, quick=False):
    with open(common.ORIGINAL) as f:
        original = f.read()
    a, b = common.section(original)
    c, d = common.section(text)
    assert text[:c] == original[:a] and text[d:] == original[b:], "text outside the section changed"
    assert "# dev" not in text[c:d] and "# uses:" not in text[c:d] and "_HOUSE_CFG" not in text[c:d]
    mod, ref = module_from(text), common.official
    for name in common.API:
        assert str(inspect.signature(getattr(mod, name))) == str(inspect.signature(getattr(ref, name))), name
    # each function on its own, with nothing else from the file around it
    import numpy as np
    import pandas as pd
    alone = {}
    for name in common.API:
        start = text.index("def %s(" % name)
        rest = [text.index("def %s(" % o) for o in common.API if text.index("def %s(" % o) > start] + [d]
        space = {"np": np, "pd": pd}
        exec(compile("from __future__ import annotations\n" + text[start:min(rest)], name, "exec"), space)
        alone[name] = space[name]
    X, y = ref.load_training_data()
    Xs, ys = X.iloc[::9], y.iloc[::9]
    model = alone["train_model"](Xs.copy(), ys.copy())
    pred = np.asarray(alone["predict_values"](model, X.iloc[1:2000:3].copy()), dtype=float)
    assert pred.shape == (len(X.iloc[1:2000:3]),) and np.all(np.isfinite(pred))
    rows, asking = ref.make_market(y.to_numpy(dtype=float)[1:2000:3], np.random.default_rng(1))
    for budget in ref.BUDGETS:
        ref.check_portfolio(alone["choose_houses"](pred[rows].copy(), asking.copy(), budget), asking, budget)
    if quick:
        return "ok (quick)"
    out = io.StringIO()
    with redirect_stdout(out):
        module_from(text).local_evaluation(1)
    tail = [ln for ln in out.getvalue().splitlines() if ln.strip()][-2:]
    assert tail[0].strip() == "Valid runs: 60/60", tail
    return "ok, local evaluation seed 1: " + " | ".join(t.strip() for t in tail)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    memory = "--no-memory" not in sys.argv
    approach = args[0] if args else "investor2"
    targets = [args[1]] if len(args) > 1 else ["HouseAI.py", SUBMISSION]
    text = build(approach, memory)
    if "--check" in sys.argv:
        for t in targets:
            path = os.path.join(common.HERE, t)
            same = os.path.exists(path) and open(path).read() == text
            print("%s: %s" % (t, "up to date" if same else "DIFFERENT from approaches/%s" % approach))
        return
    print(verify(text, quick="--quick" in sys.argv))
    for t in targets:
        with open(os.path.join(common.HERE, t), "w") as f:
            f.write(text)
        print("wrote %s (%d lines, memory %s)" % (t, text.count("\n"), "on" if memory else "off"))


if __name__ == "__main__":
    main()
