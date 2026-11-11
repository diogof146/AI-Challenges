"""Build the submission: the teacher's starter with only the STUDENT SECTION replaced.

    python3 build_submission.py                 # approaches/submission.py -> JobShopMH.py
    python3 build_submission.py X out.py        # approaches/X.py -> out.py
    python3 build_submission.py --check         # is JobShopMH.py up to date?

The text between the two STUDENT SECTION marker lines comes from the approach file. Everything else
is copied byte for byte from JobShopMH_original.py, and the result is verified: same text outside
the section, compiles, defines student_solver(problem, seed=42, time_limit=1.5), prints nothing,
and the official run is valid on all public cases for the three classroom seeds.
"""

import ast
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORIGINAL = os.path.join(HERE, "JobShopMH_original.py")
BEGIN = "# ======================== STUDENT SECTION ========================\n"
END = "# ====================== END STUDENT SECTION ======================\n"
OPTIMA = {"tiny3x3": 11, "workshop6x6": 149}


def section(text):
    return text.index(BEGIN) + len(BEGIN), text.index(END)


def build_text(agent_path):
    with open(ORIGINAL) as f:
        original = f.read()
    with open(agent_path) as f:
        agent = f.read()
    a, b = section(agent)
    o0, o1 = section(original)
    return original[:o0] + agent[a:b] + original[o1:]


def verify(path):
    with open(ORIGINAL) as f:
        original = f.read()
    with open(path) as f:
        built = f.read()
    o0, o1 = section(original)
    b0, b1 = section(built)
    assert built[:b0] == original[:o0], "text before the student section differs from the original"
    assert built[b1:] == original[o1:], "text after the student section differs from the original"
    tree = ast.parse(built)
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "student_solver"]
    assert len(fns) == 1, "exactly one student_solver expected"
    args = fns[0].args
    assert [a.arg for a in args.args] == ["problem", "seed", "time_limit"], "signature changed"
    assert [ast.literal_eval(d) for d in args.defaults] == [42, 1.5], "defaults changed"
    assert not args.kwonlyargs and not args.vararg and not args.kwarg, "signature changed"
    student = built[b0:b1]
    for word in ("open(", "import os", "subprocess", "threading", "multiprocessing"):
        assert word not in student.lower(), "forbidden text in the student section: %r" % word
    compile(built, path, "exec")
    lines = []
    for seed in (7, 42, 2026):
        out = subprocess.run([sys.executable, path, "--case", "all", "--seed", str(seed)],
                             capture_output=True, text=True, cwd=HERE, timeout=120)
        assert out.returncode == 0, out.stdout + out.stderr
        rows = [r for r in out.stdout.strip().splitlines() if "valid=" in r]
        assert len(rows) == 4 and all("valid=True" in r for r in rows), out.stdout
        for name, opt in OPTIMA.items():
            row = [r for r in rows if r.startswith(name + ":")][0]
            assert "makespan=%d " % opt in row, row
        lines.append("seed %d: " % seed + " | ".join(r.split(" baseline")[0] for r in rows))
    return "\n".join(lines)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    agent = args[0] if args else "submission"
    target = args[1] if len(args) > 1 else "JobShopMH.py"
    agent_path = agent if agent.endswith(".py") else os.path.join(HERE, "approaches", agent + ".py")
    target_path = os.path.join(HERE, target)
    text = build_text(agent_path)
    if "--check" in sys.argv:
        with open(target_path) as f:
            same = f.read() == text
        print("%s is %s" % (target, "up to date" if same else "STALE: rebuild it"))
        sys.exit(0 if same else 1)
    with open(target_path, "w") as f:
        f.write(text)
    print("wrote %s from %s" % (target, os.path.relpath(agent_path, HERE)))
    print(verify(target_path))


if __name__ == "__main__":
    main()
