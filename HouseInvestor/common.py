"""Shared pieces for bench.py, build_submission.py and the tests (not part of the submission).

An approach file in approaches/ holds only the STUDENT SECTION. build_text() puts it back into the
teacher's starter. Helpers written between the two "# --- helpers" marker lines are copied into
every function that names them on a "# uses:" line, so each of the three functions works alone.
"""

import importlib.util
import os
import re
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ORIGINAL = os.path.join(HERE, "HouseAI_original.py")
BEGIN = "# STUDENT SECTION - change only the code between these two banners\n"
END = "# SUPPLIED HELPERS - do not change (the evaluator uses its own copy)\n"
RULE = "# " + "=" * 70 + "\n"
HELPERS_BEGIN = "# --- helpers"
HELPERS_END = "# --- end helpers"
API = ("train_model", "predict_values", "choose_houses")


def _official():
    spec = importlib.util.spec_from_file_location("HouseAI_original", ORIGINAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


official = _official()


def section(text):
    """Start and end offsets of the student section inside a full HouseAI file."""
    a = text.index(BEGIN) + len(BEGIN) + len(RULE)
    b = text.index(END) - len(RULE)
    assert text[a - len(RULE):a] == RULE and text[b:b + len(RULE)] == RULE
    return a, b


def expand(code, final=True):
    """Turn an approach file into the section text: helpers inlined, dev-only lines dropped."""
    lines = code.splitlines()
    helpers, kept, inside, name = {}, [], False, None
    for line in lines:
        if line.startswith(HELPERS_BEGIN):
            inside = True
            continue
        if line.startswith(HELPERS_END):
            inside = False
            continue
        if inside:
            m = re.match(r"def (\w+)\(", line)
            if m:
                name = m.group(1)
                helpers[name] = []
            if name:
                helpers[name].append(line)
        else:
            kept.append(line)
    for name in helpers:
        while helpers[name] and not helpers[name][-1].strip():
            helpers[name].pop()
    out = []
    for line in kept:
        if final and line.rstrip().endswith("# dev"):
            continue
        m = re.match(r"(\s*)# uses: (.+)$", line)
        if not m:
            out.append(line)
            continue
        pad, used = m.group(1), m.group(2).split()
        for other in helpers:
            for u in used:
                body = "\n".join(helpers[u][1:])
                if other not in used and re.search(r"\b%s\(" % other, body):
                    raise ValueError("%s needs %s on the same uses line" % (u, other))
        for u in used:
            out.extend(pad + h if h.strip() else "" for h in helpers[u])
            out.append("")
    text = "\n".join(out).strip("\n")
    return "\n\n" + text + "\n\n\n"


def build_text(approach_path, final=True):
    with open(ORIGINAL) as f:
        original = f.read()
    with open(approach_path) as f:
        code = f.read()
    a, b = section(original)
    return original[:a] + expand(code, final) + original[b:]


def resolve(spec):
    """'investor+memory=0' -> (path, {'memory': 0}). Names are looked up in approaches/."""
    parts = spec.split("+")
    path = parts[0]
    if not os.path.exists(path):
        for cand in (os.path.join(HERE, "approaches", path + ".py"), os.path.join(HERE, path)):
            if os.path.exists(cand):
                path = cand
                break
        else:
            raise FileNotFoundError(spec)
    opts = {}
    for p in parts[1:]:
        k, v = p.split("=", 1)
        try:
            opts[k] = int(v)
        except ValueError:
            try:
                opts[k] = float(v)
            except ValueError:
                opts[k] = v
    return os.path.abspath(path), opts


def source_of(spec):
    path, _ = resolve(spec)
    with open(path) as f:
        text = f.read()
    return text if BEGIN in text else build_text(path, final=False)


def load(spec):
    """A fresh module with the three functions (and empty memory)."""
    path, opts = resolve(spec)
    mod = types.ModuleType("candidate")
    mod.__file__ = os.path.join(HERE, "HouseAI.py")
    exec(compile(source_of(spec), path, "exec"), mod.__dict__)
    mod._HOUSE_CFG = opts
    return mod


def paired(a, b):
    """Mean of a - b, its standard error and t over paired samples."""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / max(n - 1, 1)
    se = (var / n) ** 0.5
    return mean, se, (mean / se if se > 0 else 0.0)


if __name__ == "__main__":
    sys.stdout.write(build_text(resolve(sys.argv[1])[0], final="--dev" not in sys.argv))
