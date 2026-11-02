"""Shared helpers for the experiments (not part of the submission).

The official validator, domains and objective come from UniversityCSP_original.py, the
teacher's starter kept byte for byte. Agents are loaded either normally (the whole file
is imported) or isolated: only student_scheduler is compiled, with nothing but builtins
around it, in case the evaluator copies just the function.
"""

import ast
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORIGINAL = os.path.join(HERE, "UniversityCSP_original.py")


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


official = _load_module(ORIGINAL, "csp_official")
validate_schedule = official.validate_schedule
public_problems = official.public_problems


def resolve(spec):
    """'name' -> approaches/name.py; a path stays a path."""
    if spec.endswith(".py"):
        return os.path.abspath(spec)
    return os.path.join(HERE, "approaches", spec + ".py")


def load_agent(spec):
    path = resolve(spec)
    name = "agent_" + os.path.splitext(os.path.basename(path))[0]
    return _load_module(path, name).student_scheduler


def load_isolated(spec):
    """Compile only the student_scheduler function, with builtins and nothing else."""
    path = resolve(spec)
    with open(path) as f:
        text = f.read()
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "student_scheduler":
            module = ast.Module(body=[node], type_ignores=[])
            code = compile(module, path, "exec")
            namespace = {"__builtins__": __builtins__, "__name__": "isolated"}
            exec(code, namespace)
            return namespace["student_scheduler"]
    raise ValueError("no student_scheduler in " + path)


_PATCH_CACHE = {}


def load_constants(spec):
    """Wrapper around a file whose student_scheduler(problem) reads constants such as
    TIME_LIMIT = 3.0 and SEED = 1: calling wrapper(problem, time_limit=T, seed=K, NAME=V) compiles
    (and caches) the function with those assignments replaced, then calls it on problem only.
    The submitted code is benchmarked as is, without extra parameters."""
    import re
    path = resolve(spec.split("@")[0])
    with open(path) as f:
        text = f.read()
    tree = ast.parse(text)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "student_scheduler")
    lines = text.splitlines(keepends=True)
    src = "".join(lines[node.lineno - 1:node.end_lineno])

    def wrapper(problem, time_limit=None, seed=None, **consts):
        if time_limit is not None:
            consts["TIME_LIMIT"] = time_limit
        if seed is not None:
            consts["SEED"] = seed
        key = tuple(sorted(consts.items()))
        fn = _PATCH_CACHE.get((path, key))
        if fn is None:
            code = src
            for name, value in consts.items():
                code, k = re.subn(r"(?m)^(\s+%s = ).*$" % name, r"\g<1>%r" % (value,), code, count=1)
                if k != 1:
                    raise ValueError("constant %s not found in %s" % (name, path))
            ns = {"__builtins__": __builtins__, "__name__": "patched"}
            exec(compile(code, path, "exec"), ns)
            fn = ns["student_scheduler"]
            _PATCH_CACHE[(path, key)] = fn
        return fn(problem)

    return wrapper


def penalty_of(problem, assignment):
    """Official penalty, or None if the assignment is not a valid complete timetable."""
    report = validate_schedule(problem, assignment)
    return report["penalty"] if report["valid"] else None


if __name__ == "__main__":
    print(sys.version)
    print(sorted(public_problems()))
