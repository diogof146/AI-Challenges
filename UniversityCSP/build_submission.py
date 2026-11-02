"""Build the submission: the teacher's starter with only the STUDENT SECTION replaced.

    python3 build_submission.py                 # approaches/submission.py -> UniversityCSP.py
    python3 build_submission.py X out.py        # approaches/X.py -> out.py
    python3 build_submission.py --check         # is UniversityCSP.py up to date?

The text between the two STUDENT SECTION marker lines comes from the approach file (its own
student section if it has the markers, otherwise its student_scheduler function). Everything
else is copied byte for byte from UniversityCSP_original.py, and the result is verified: same
text outside the section, compiles, defines student_scheduler(problem) with exactly that one
parameter, and the official run gives VALID on all three public cases at the optimum.
"""

import ast
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORIGINAL = os.path.join(HERE, "UniversityCSP_original.py")
BEGIN = "# ======================== STUDENT SECTION ========================\n"
END = "# ====================== END STUDENT SECTION ======================\n"
OPTIMA = {"tiny": 10, "campus": 10, "busy": 13}


def section(text):
    a = text.index(BEGIN) + len(BEGIN)
    b = text.index(END)
    return a, b


def function_text(text, name="student_scheduler"):
    tree = ast.parse(text)
    lines = text.splitlines(keepends=True)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return "".join(lines[node.lineno - 1:node.end_lineno])
    raise ValueError("no top-level %s()" % name)


def build_text(agent_path):
    with open(ORIGINAL) as f:
        original = f.read()
    with open(agent_path) as f:
        agent = f.read()
    if BEGIN in agent and END in agent:
        a, b = section(agent)
        body = agent[a:b]
    else:
        body = function_text(agent) + "\n\n"
    o0, o1 = section(original)
    return original[:o0] + body + original[o1:]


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
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "student_scheduler"]
    assert len(fns) == 1, "exactly one student_scheduler expected"
    args = fns[0].args
    assert [a.arg for a in args.args] == ["problem"] and not args.kwonlyargs and not args.vararg \
        and not args.kwarg, "signature must be student_scheduler(problem)"
    compile(built, path, "exec")
    out = subprocess.run([sys.executable, path, "--case", "all"], capture_output=True, text=True,
                         cwd=HERE, timeout=60)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = out.stdout.splitlines()
    for name, opt in OPTIMA.items():
        row = [i for i, line in enumerate(lines) if line.startswith(name + ":")]
        assert row and "VALID" in lines[row[0]] and "NOT VALID" not in lines[row[0]], out.stdout
        assert lines[row[0] + 1].strip().startswith("Penalty: %d " % opt), out.stdout
    return out.stdout.strip()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    agent = args[0] if args else "submission"
    target = args[1] if len(args) > 1 else "UniversityCSP.py"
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
