"""Turn a built agent (engine at module level) into one whose extract_features works on its own.

    python lab/selfcontain.py IN.py OUT.py [NAME=value ...]

Everything the student section defines for playing (features, quiescence, search, the
copies of the supplied helpers it calls, and a copy of the weights) moves inside
extract_features and is built on its first call, so the function works even if it is
the only thing taken from the file. train() stays at module level and reaches the
engine through _engine_names(). NAME=value pairs change engine constants (lab only,
e.g. ROOT_BUDGET=1e9 to compare two builds at a fixed depth).
"""
import re
import sys

IND = " " * 12


def cut(lines, start, end):
    return lines[start:end]


def find(lines, pred, start=0):
    for i in range(start, len(lines)):
        if pred(lines[i]):
            return i
    raise ValueError("marker not found")


def indent(block, pad=IND):
    return [(pad + ln) if ln.strip() else "\n" for ln in block]


def supplied_copy(lines):
    """The supplied helpers the engine calls, copied (with their constants)."""
    out = []
    for i, ln in enumerate(lines):
        if re.match(r"(MAX_PLIES|ADJUDICATION_MARGIN|PIECE_VALUES) = ", ln):
            out.append(ln)
    out.append("\n")
    for name in ("_material", "_natural_result", "game_result"):
        s = find(lines, lambda ln: ln.startswith(f"def {name}("))
        e = s + 1
        while e < len(lines) and (lines[e].startswith((" ", "\n")) and not lines[e].startswith("def ")):
            e += 1
        while lines[e - 1].strip() == "":
            e -= 1
        out += [plain_def(lines[s])] + lines[s + 1:e] + ["\n", "\n"]
    return out


def plain_def(line):
    """A def line without annotations (Python 3.9 evaluates them when the function alone is run)."""
    head, params = line.split("(", 1)
    params, _ = params.rsplit(")", 1)
    params = ", ".join(p.split(":")[0].strip() for p in params.split(","))
    return f"{head}({params}):\n"


def main():
    src, dst, *sets = sys.argv[1:]
    lines = open(src, encoding="utf-8").read().splitlines(keepends=True)
    start = find(lines, lambda ln: ln.startswith("# STUDENT SECTION")) + 3      # after the banner
    end = find(lines, lambda ln: ln.startswith("# SUPPLIED HELPERS")) - 1        # the closing banner
    wrap = find(lines, lambda ln: ln.startswith("def extract_features("), start)
    ext = find(lines, lambda ln: ln.startswith("def _extract("), wrap)
    trn = find(lines, lambda ln: ln.startswith("def train("), ext)
    engine = ["import time\n", "\n", "import chess\n"] + lines[start:wrap] + lines[ext:trn]
    while engine and engine[-1].strip() == "":
        engine.pop()
    text = "".join(engine)
    for kv in sets:
        k, v = kv.split("=", 1)
        text, n = re.subn(rf"^{k} = [^#\n]*?(\s*#|\n)", lambda m: f"{k} = {v}{m.group(1)}", text, flags=re.M)
        assert n == 1, k
    for a, b in (("    global _boost\n", "    nonlocal _boost\n"),
                 ("    w = _W if _W is not None else WEIGHTS\n", "    w = _W if _W is not None else _weights()\n")):
        assert text.count(a) == 1, a
        text = text.replace(a, b)
    assert "global " not in text, "a global statement is left in the engine"
    engine = text.splitlines(keepends=True)

    g = {}
    exec(compile("".join(l for l in lines if l.startswith("WEIGHTS = ")), src, "exec"), g)
    weights = g["WEIGHTS"]
    n_features = len(weights)

    old = lines[wrap:ext]
    doc_end = find(old, lambda ln: ln.strip() == '"""', 1)
    body = old[doc_end + 1:]
    while body and body[-1].strip() == "":
        body.pop()

    new = ["\n", "\n"]
    new.append('def extract_features(board: "chess.Board", _engine={}) -> "list[float]":\n')
    new += old[1:doc_end]
    new += ["\n",
            "    Everything it uses is defined in here and built on the first call (kept in\n",
            "    _engine), so this one function works wherever it is called from.\n",
            '    """\n',
            "    if not _engine:\n",
            "        try:\n"]
    new += indent(engine)
    new += ["\n", "\n", IND + "# copies of the supplied helpers above (identical), so nothing outside is needed\n"]
    new += indent(supplied_copy(lines[:start] + lines[end:]))
    new += [IND + "_OWN_WEIGHTS = " + repr(weights) + "   # copy of WEIGHTS, used only if WEIGHTS is not there\n",
            "\n",
            IND + "def _weights():\n",
            IND + "    try:\n",
            IND + "        w = WEIGHTS\n",
            IND + "    except NameError:\n",
            IND + "        w = None\n",
            IND + "    return w if w is not None and len(w) == N_FEATURES else _OWN_WEIGHTS\n",
            "\n",
            IND + "def _set_training_weights(w):\n",
            IND + "    nonlocal _W\n",
            IND + "    _W = w\n",
            "\n",
            IND + "def _play(board):\n"]
    new += indent(body, IND)
    new += ["\n",
            IND + "names = dict(locals())\n",
            IND + 'del names["board"], names["_engine"]\n',
            IND + "_engine.update(names)\n",
            "        except Exception:          # never expected: still a legal answer of the right length\n",
            f"            _engine[\"_play\"] = lambda b: [0.0] * {n_features}\n",
            "    if board is None:              # train() only wants the engine built\n",
            "        return None\n",
            '    return _engine["_play"](board)\n',
            "\n", "\n",
            "def _engine_names():\n",
            '    """The names defined inside extract_features (training uses its search)."""\n',
            "    extract_features(None)\n",
            "    return extract_features.__defaults__[0]\n",
            "\n", "\n"]

    train = "".join(lines[trn:end])
    while train.endswith("\n\n\n"):
        train = train[:-1]
    for a, b in (("    global _W\n",
                  "    E = _engine_names()\n"
                  "    N_FEATURES, MAX_NODES, _Budget, _search_root, _dot = (\n"
                  '        E["N_FEATURES"], E["MAX_NODES"], E["_Budget"], E["_search_root"], E["_dot"])\n'),
                 ("    _W = w\n", '    E["_set_training_weights"](w)\n'),
                 ("    _W = None\n", '    E["_set_training_weights"](None)\n')):
        assert train.count(a) == 1, a
        train = train.replace(a, b)
    out = "".join(lines[:start]) + "".join(new) + train + "".join(lines[end:])
    open(dst, "w", encoding="utf-8").write(out)
    print(f"{dst}: {len(engine)} engine lines inside extract_features, {n_features} features")


if __name__ == "__main__":
    main()
