#!/usr/bin/env python3
"""Week 8 2026/27: Job Shop Scheduling with a metaheuristic.

Python 3.10+, standard library only. Edit the STUDENT SECTION.
Return a list of job IDs, NOT (job, machine) pairs or a reported makespan.
The supplied baseline is valid, but does not implement a metaheuristic.

    python JobShopMH.py --case tiny3x3 --html tiny.html
    python JobShopMH.py --case all --seed 42 --time-limit 1.5
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter
import html
import json
from pathlib import Path
import random
import time


def check_problem(problem):
    """Reject malformed instances. Each job visits every machine exactly once."""
    if type(problem) is not dict:
        raise ValueError("The problem must be a dictionary.")
    n, m = problem.get("num_jobs"), problem.get("num_machines")
    if type(n) is not int or type(m) is not int or not (1 <= n <= 100 and 1 <= m <= 20):
        raise ValueError("Expected 1-100 jobs and 1-20 machines.")
    jobs = problem.get("jobs")
    if type(jobs) is not list or len(jobs) != n:
        raise ValueError("jobs must contain num_jobs lists.")
    for job in jobs:
        if type(job) is not list or len(job) != m:
            raise ValueError("Each job must contain num_machines operations.")
        for op in job:
            if type(op) not in (list, tuple) or len(op) != 2:
                raise ValueError("Each operation is [machine_id, duration].")
            machine, duration = op
            if type(machine) is not int or not 0 <= machine < m:
                raise ValueError("Machine IDs must be integers from 0 to M-1.")
            if type(duration) is not int or duration <= 0:
                raise ValueError("Durations must be positive integers.")
        if sorted(op[0] for op in job) != list(range(m)):
            raise ValueError("Each job must visit every machine exactly once.")


def load_instance(path):
    """Read the supplied pair format (not the original Taillard matrix format).

    First line: J M. Next J lines: machine duration ... (M pairs per line).
    Blank lines and comments starting with # are ignored; machine IDs start at 0.
    """
    path = Path(path)
    lines = [line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line]
    if not lines or len(lines[0].split()) != 2:
        raise ValueError("The first line must contain J M.")
    n, m = map(int, lines[0].split())
    if len(lines) != n + 1:
        raise ValueError("Expected exactly J operation rows.")
    jobs = []
    for line in lines[1:]:
        values = list(map(int, line.split()))
        if len(values) != 2 * m:
            raise ValueError("Each row must contain exactly M machine-duration pairs.")
        jobs.append([values[i:i + 2] for i in range(0, len(values), 2)])
    problem = {"name": path.stem, "num_jobs": n, "num_machines": m, "jobs": jobs}
    check_problem(problem)
    return problem


def sequence_errors(problem, sequence):
    """A complete sequence contains job j exactly len(jobs[j]) times."""
    if type(sequence) not in (list, tuple):
        return ["Return a list of job IDs, not a tuple (schedule, makespan)."]
    expected = sum(len(job) for job in problem["jobs"])
    if len(sequence) != expected:
        return [f"Expected {expected} job IDs; received {len(sequence)}."]
    n = problem["num_jobs"]
    if any(type(j) is not int or not 0 <= j < n for j in sequence):
        return [f"Every job ID must be an integer from 0 to {n - 1} (no booleans)."]
    counts = Counter(sequence)
    if any(counts[j] != len(job) for j, job in enumerate(problem["jobs"])):
        return ["Wrong job counts: include every operation exactly once."]
    return []


def decode_sequence(problem, sequence):
    """Decode a complete sequence into a feasible append-only schedule.

    The kth occurrence of job j schedules its kth operation. Start it at
    max(job_ready[j], machine_ready[m]); never insert into earlier machine gaps.
    Returns (makespan, operation_records). Invalid sequences raise ValueError.
    """
    errors = sequence_errors(problem, sequence)
    if errors:
        raise ValueError(" ".join(errors))
    next_op = [0] * problem["num_jobs"]
    job_ready = [0] * problem["num_jobs"]
    machine_ready = [0] * problem["num_machines"]
    records = []
    for job in sequence:
        op = next_op[job]
        machine, duration = problem["jobs"][job][op]
        start = max(job_ready[job], machine_ready[machine])
        end = start + duration
        records.append({"job": job, "operation": op, "machine": machine,
                        "start": start, "end": end})
        next_op[job] += 1
        job_ready[job] = machine_ready[machine] = end
    return max(job_ready), records


def compute_makespan(problem, sequence):
    """Official objective: lower is better. Does not change the inputs."""
    return decode_sequence(problem, sequence)[0]


def lower_bound(problem):
    """max(longest job workload, busiest machine workload), not an optimum."""
    machines = [0] * problem["num_machines"]
    for job in problem["jobs"]:
        for machine, duration in job:
            machines[machine] += duration
    return max(max(sum(duration for _, duration in job) for job in problem["jobs"]),
               max(machines))


def baseline_sequence(problem):
    """Round-robin reference: 0,1,...,J-1 repeated M times; no optimization."""
    return [j for k in range(problem["num_machines"])
            for j in range(problem["num_jobs"]) if k < len(problem["jobs"][j])]


def random_sequence(problem, rng):
    """Return a valid random job-ID sequence using your random.Random(seed)."""
    sequence = baseline_sequence(problem)
    rng.shuffle(sequence)
    return sequence


# ======================== STUDENT SECTION ========================
def student_solver(problem, seed=42, time_limit=1.5):
    """Return your best complete job-ID sequence; treat problem as read-only.

    TODO: implement ONE metaheuristic (e.g. simulated annealing, tabu search,
    or a genetic algorithm) and compare it with baseline_sequence(problem).
    Create rng = random.Random(seed) and keep the best sequence seen.
    A swap of two positions with different job IDs preserves the job counts.
    Evaluate candidates using compute_makespan(problem, candidate).
    Use time.perf_counter() to return before time_limit seconds elapse.
    Add your helpers in this section. Do not hard-code instances or solutions.

    This starter runs successfully but contains NO metaheuristic yet.
    """
    return baseline_sequence(problem)


# ====================== END STUDENT SECTION ======================


def validate_solution(problem, sequence):
    """Same validator and objective as the teacher's parent process."""
    errors = sequence_errors(problem, sequence)
    if errors:
        return {"valid": False, "errors": errors, "makespan": None,
                "lower_bound": lower_bound(problem), "gap_percent": None}
    makespan = compute_makespan(problem, sequence)
    bound = lower_bound(problem)
    return {"valid": True, "errors": [], "makespan": makespan,
            "lower_bound": bound, "gap_percent": 100 * (makespan / bound - 1)}


def render_gantt(problem, sequence, path):
    """Write an offline SVG Gantt chart inside an HTML page."""
    makespan, records = decode_sequence(problem, sequence)
    n_machines = problem["num_machines"]
    width, label, plot, row = 1100, 90, 970, 42
    height = 65 + row * n_machines
    palette = ["#2563eb", "#d97706", "#059669", "#dc2626", "#7c3aed", "#0891b2",
               "#db2777", "#4d7c0f", "#9333ea", "#b45309"]
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Job shop schedule">']
    for i in range(11):
        x = label + plot * i / 10
        parts.append(f'<line x1="{x}" y1="30" x2="{x}" y2="{height - 20}" stroke="#d1d5db"/>')
        parts.append(f'<text x="{x}" y="20" text-anchor="middle">{makespan * i / 10:.0f}</text>')
    for machine in range(n_machines):
        y = 40 + machine * row
        parts.append(f'<text x="8" y="{y + 21}">M{machine}</text>')
    for op in records:
        x = label + plot * op["start"] / makespan
        w = plot * (op["end"] - op["start"]) / makespan
        y = 40 + op["machine"] * row
        title = f'J{op["job"]} / operation {op["operation"]}: {op["start"]}-{op["end"]}'
        parts.append(f'<g><title>{title}</title><rect x="{x:.3f}" y="{y}" width="{w:.3f}" '
                     f'height="30" fill="{palette[op["job"] % len(palette)]}" stroke="white"/>')
        if w > 24:
            parts.append(f'<text x="{x + w / 2:.3f}" y="{y + 20}" text-anchor="middle" '
                         f'fill="white">J{op["job"]}</text>')
        parts.append('</g>')
    parts.append('</svg>')
    title = html.escape(str(problem["name"]))
    content = ('<!doctype html><html lang="en"><meta charset="utf-8">'
               f'<title>{title} - Job Shop</title><style>body{{font:16px system-ui;max-width:1200px;'
               'margin:32px auto;padding:0 18px;color:#172033}}svg{width:100%;min-width:720px}'
               '.chart{overflow:auto}svg text{font:12px system-ui}</style>'
               f'<h1>{title}</h1><p>Makespan: <b>{makespan}</b> | Lower bound: {lower_bound(problem)}'
               f' | Jobs: {problem["num_jobs"]} | Machines: {n_machines}</p>'
               '<p>Each colour identifies a job (colours repeat after 10 jobs). '
               'Hover over an operation for its job, index and times. Machine and job IDs start at 0.</p>'
               '<div class="chart">' + ''.join(parts) + '</div></html>')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", default="tiny3x3", help="tiny3x3, workshop6x6, ta01, ta11, or all")
    parser.add_argument("--instance", type=Path, help="An additional instance in the same pair format")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--time-limit", type=float, default=1.5, help="Requested search seconds; local run has no forced timeout")
    parser.add_argument("--html", type=Path, help="Gantt output (single instance only)")
    parser.add_argument("--json", type=Path, help="Save metrics and sequences")
    args = parser.parse_args()
    if args.time_limit <= 0:
        parser.error("--time-limit must be positive")
    names = ["tiny3x3", "workshop6x6", "ta01", "ta11"] if args.case == "all" else [args.case]
    paths = [args.instance] if args.instance else [Path(__file__).resolve().parent / "instances" / (name + ".txt") for name in names]
    if args.html and len(paths) != 1:
        parser.error("--html requires one instance")
    results = []
    for path in paths:
        problem = load_instance(path)
        original = copy.deepcopy(problem)
        started = time.perf_counter()
        sequence = student_solver(problem, seed=args.seed, time_limit=args.time_limit)
        elapsed = time.perf_counter() - started
        if problem != original:
            raise ValueError("student_solver changed the input problem.")
        result = validate_solution(original, sequence)
        result.update({"instance": original["name"], "seed": args.seed, "runtime_seconds": elapsed,
                       "baseline_makespan": compute_makespan(original, baseline_sequence(original)),
                       "sequence": sequence})
        results.append(result)
        print(f'{result["instance"]}: valid={result["valid"]} makespan={result["makespan"]} '
              f'baseline={result["baseline_makespan"]} LB={result["lower_bound"]} time={elapsed:.4f}s')
        for error in result["errors"]:
            print("  " + error)
        if args.html and result["valid"]:
            render_gantt(original, sequence, args.html)
            print(f"Gantt: {args.html}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    return 0 if all(result["valid"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
