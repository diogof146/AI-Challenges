"""Shared helpers for tests and benchmarks (not part of the submission)."""

import ast
import builtins
import heapq
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_loaded = {}


def load_module(path, name=None):
    path = os.path.abspath(path)
    if path in _loaded:
        return _loaded[path]
    name = name or "agent_" + os.path.splitext(os.path.basename(path))[0].replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    _loaded[path] = mod
    return mod


_official = load_module(os.path.join(HERE, "maze_original.py"), "maze_original")
Maze = _official.Maze
validate_path = _official.validate_path
path_cost = _official.path_cost
example_cases = _official.example_cases


def resolve(spec):
    """'dial_first' -> approaches/dial_first.py; paths are taken as they are."""
    if spec.endswith(".py") or os.sep in spec:
        return os.path.abspath(spec)
    return os.path.join(HERE, "approaches", spec + ".py")


def load_agent(spec):
    return load_module(resolve(spec)).student_agent


def load_throwaway(spec, tag="discard"):
    """Load an agent file as a separate, uncached module and drop it. The first agent
    module loaded in a process measures 0.2-0.3% slower than identical later copies, so
    timing tools load one of these first."""
    path = resolve(spec)
    s = importlib.util.spec_from_file_location("throwaway_%s" % tag, path)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return mod.student_agent


def load_isolated(spec):
    """Compile only the student_agent function, with nothing but builtins around it
    (what a platform that runs just the function would see)."""
    path = resolve(spec)
    with open(path) as f:
        tree = ast.parse(f.read(), path)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "student_agent"]
    if len(funcs) != 1:
        raise ValueError("expected exactly one student_agent in " + path)
    module = ast.Module(body=funcs, type_ignores=[])
    namespace = {"__builtins__": builtins, "__name__": "isolated"}
    exec(compile(module, path + ":isolated", "exec"), namespace)
    return namespace["student_agent"]


def oracle_cost(grid, costs, start, goal):
    """Independent plain Dijkstra on the raw lists: optimal cost, or None."""
    R, C = len(grid), len(grid[0])
    if grid[start[0]][start[1]] or grid[goal[0]][goal[1]]:
        return None
    if start == goal:
        return 0
    dist = {start: 0}
    heap = [(0, start)]
    while heap:
        d, (r, c) = heapq.heappop(heap)
        if d > dist[(r, c)]:
            continue
        if (r, c) == goal:
            return d
        for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] == 0:
                nd = d + costs[nr][nc]
                if nd < dist.get((nr, nc), 1 << 60):
                    dist[(nr, nc)] = nd
                    heapq.heappush(heap, (nd, (nr, nc)))
    return None


def check(maze, start, goal, path, optimal):
    """Tournament-style verdict: (solved, quality, message).
    quality is optimal/returned for reachable maps, None for unreachable ones."""
    if optimal is None:
        ok = isinstance(path, list) and not path
        return ok, None, "ok" if ok else "expected [] for an unreachable goal"
    if not isinstance(path, list):
        return False, 0.0, "not a list"
    valid, reason = validate_path(maze, start, goal, path)
    if not valid:
        return False, 0.0, reason
    cost = path_cost(maze, path)
    if cost == 0:
        return True, 1.0, "ok"
    q = optimal / cost
    return True, q, "ok" if cost == optimal else "suboptimal %d vs %d" % (cost, optimal)
