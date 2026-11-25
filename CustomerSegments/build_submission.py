"""Build the submission: the teacher's starter with only the STUDENT SECTION replaced.

    python build_submission.py                  # approaches/mixture.py -> Segments.py + the W10 file
    python build_submission.py X out.py         # approaches/X.py -> out.py
    python build_submission.py --check          # are Segments.py and the W10 file up to date?

Everything outside the section stays byte for byte Segments_original.py. The result is then verified:
same text outside the section, it compiles, the signatures are the starter's, each function also works
when it is taken out of the file on its own, it groups the public data exactly like the approach file,
and the teacher's local check runs.
"""

import inspect
import io
import os
import sys
import types
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

import common

SUBMISSION = "AI_2026_G07_51084_51529_51258_W10.py"


def module_from(text, name="built"):
    mod = types.ModuleType(name)
    mod.__file__ = os.path.join(common.HERE, "Segments.py")
    exec(compile(text, name, "exec"), mod.__dict__)
    return mod


def verify(text, approach):
    with open(common.ORIGINAL, encoding="utf-8") as f:
        original = f.read()
    a, b = common.section(original)
    c, d = common.section(text)
    assert text[:c] == original[:a] and text[d:] == original[b:], "text outside the section changed"
    assert "# dev" not in text[c:d] and "_SEG_" not in text[c:d], "experiment lines left in the section"
    text.encode("ascii")
    mod, ref = module_from(text), common.official
    for name in common.API:
        assert str(inspect.signature(getattr(mod, name))) == str(inspect.signature(getattr(ref, name))), name
    # each function on its own, with nothing else from the file around it
    alone = {}
    for name in common.API:
        start = text.index("def %s(" % name)
        stop = min([text.index("def %s(" % o) for o in common.API if text.index("def %s(" % o) > start] + [d])
        space = {"np": np, "pd": pd}
        exec(compile("from __future__ import annotations\n" + text[start:stop], name, "exec"), space)
        alone[name] = space[name]
    df, y = ref.load_public()
    X = alone["prepare_features"](df.copy())
    labels = ref.check_output(X, alone["cluster_customers"](np.asarray(X)), len(df))
    assert np.array_equal(labels, common.run(common.load(approach), df)), "different answer from the approach file"
    out = io.StringIO()
    with redirect_stdout(out):
        mod.local_check()
    return "ok | " + " | ".join(ln.strip() for ln in out.getvalue().splitlines()[:2])


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    approach = args[0] if args else "mixture"
    targets = [args[1]] if len(args) > 1 else ["Segments.py", SUBMISSION]
    text = common.build_text(common.resolve(approach)[0])
    if "--check" in sys.argv:
        for t in targets:
            path = os.path.join(common.HERE, t)
            same = os.path.exists(path) and open(path, encoding="utf-8").read() == text
            print("%s: %s" % (t, "up to date" if same else "DIFFERENT from approaches/%s" % approach))
        return
    print(verify(text, approach))
    for t in targets:
        with open(os.path.join(common.HERE, t), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print("wrote %s (%d lines)" % (t, text.count("\n")))


if __name__ == "__main__":
    main()
