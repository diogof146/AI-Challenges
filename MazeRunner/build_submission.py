"""Build a submission file: the teacher's maze_original.py with only student_agent
replaced by the one from an approaches/ file (not part of the submission).

    python3 build_submission.py                          # submission -> maze.py
    python3 build_submission.py mo_bidir maze_methods_only.py
    python3 build_submission.py --check                  # is maze.py up to date?

Everything outside the student_agent function is copied byte for byte, and the result
is checked: same text as the original outside the function, compiles, 5/5 public
examples pass.
"""

import ast
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORIGINAL = os.path.join(HERE, "maze_original.py")


def function_span(text, name="student_agent"):
    """(start, end) character offsets of the top-level function `name`."""
    tree = ast.parse(text)
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            start = offsets[node.lineno - 1]
            end = offsets[node.end_lineno]
            return start, end
    raise ValueError("no top-level %s()" % name)


def build_text(agent_path):
    with open(ORIGINAL) as f:
        original = f.read()
    with open(agent_path) as f:
        agent = f.read()
    a0, a1 = function_span(agent)
    o0, o1 = function_span(original)
    return original[:o0] + agent[a0:a1] + original[o1:]


def verify(path):
    with open(ORIGINAL) as f:
        original = f.read()
    with open(path) as f:
        built = f.read()
    o0, o1 = function_span(original)
    b0, b1 = function_span(built)
    assert built[:b0] == original[:o0], "text before student_agent differs from the original"
    assert built[b1:] == original[o1:], "text after student_agent differs from the original"
    compile(built, path, "exec")
    out = subprocess.run([sys.executable, path], capture_output=True, text=True, cwd=HERE)
    last = [line for line in out.stdout.splitlines() if "results:" in line]
    assert out.returncode == 0 and last and last[-1].endswith("5/5"), out.stdout + out.stderr
    return last[-1]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    agent = args[0] if args else "submission"
    target = args[1] if len(args) > 1 else "maze.py"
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
    print("verified:", verify(target_path))


if __name__ == "__main__":
    main()
