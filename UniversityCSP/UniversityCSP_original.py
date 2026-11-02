#!/usr/bin/env python3
"""Week 7 2026/27 — university timetabling as a CSP.

Python 3.10+, standard library only. Implement student_scheduler and any helpers
inside the STUDENT SECTION. The supplied scheduler is deliberately incomplete.

Contract: student_scheduler(problem) -> {course_id: (room_id, start_slot_index)}.
Every course has one fixed teacher and one student group. One slot is two hours.
Inputs are read-only. Do not hard-code the public instances.

Run: python UniversityCSP.py --case tiny --html tiny.html
The classroom evaluator uses this same validator, domains and objective.
"""

from __future__ import annotations

import argparse
import copy
import html
import json
from pathlib import Path
import time


def occupied_slots(problem, course_id, placement):
    """Return the occupied slot indices, or () for a malformed placement.

    A two-slot course must remain in the same room and day and cover consecutive
    clock hours (e.g. 08:00 and 10:00, never Mon 14:00 and Tue 08:00).
    """
    courses = {c["id"]: c for c in problem["courses"]}
    if course_id not in courses:
        return ()
    if not isinstance(placement, (tuple, list)) or len(placement) != 2:
        return ()
    room, start = placement
    if not isinstance(room, str) or type(start) is not int:
        return ()
    if room not in {r["id"] for r in problem["rooms"]}:
        return ()
    duration = courses[course_id]["duration"]
    slots = problem["slots"]
    if not 0 <= start < len(slots) or start + duration > len(slots):
        return ()
    block = tuple(range(start, start + duration))
    first = slots[start]
    if any(slots[s]["day"] != first["day"] or
           slots[s]["start"] != first["start"] + 2 * offset
           for offset, s in enumerate(block)):
        return ()
    return block


def legal_placements(problem, course_id):
    """Unary domain: room suitability, capacity, duration and availability.

    These placements do not yet account for other courses. Teacher availability
    is a list of allowed slot INDICES, and must cover the whole course.
    """
    courses = {c["id"]: c for c in problem["courses"]}
    c = courses[course_id]
    available = set(problem["availability"][c["teacher"]])
    values = []
    for room in problem["rooms"]:
        if room["type"] != c["room_type"] or room["capacity"] < c["students"]:
            continue
        for start in range(len(problem["slots"])):
            placement = (room["id"], start)
            block = occupied_slots(problem, course_id, placement)
            if block and set(block) <= available:
                values.append(placement)
    return values


def is_consistent(problem, assignment, course_id, placement):
    """Check one proposed value against an already valid PARTIAL assignment.

    Tests all hard constraints involving this course. It does not modify inputs.
    If course_id is already present, its old value is ignored (for local moves).
    """
    block = occupied_slots(problem, course_id, placement)
    if not block or tuple(placement) not in legal_placements(problem, course_id):
        return False
    courses = {c["id"]: c for c in problem["courses"]}
    c = courses[course_id]
    block = set(block)
    for other_id, other in assignment.items():
        if other_id == course_id:
            continue
        if other_id not in courses:
            return False
        other_block = occupied_slots(problem, other_id, other)
        if not other_block:
            return False
        if block.intersection(other_block):
            oc = courses[other_id]
            if placement[0] == other[0] or c["teacher"] == oc["teacher"] or c["group"] == oc["group"]:
                return False
    return True


# ======================== STUDENT SECTION ========================
def student_scheduler(problem):
    """Return a COMPLETE valid timetable, or {} if none was found.

    Suggested steps:
      1. Build a domain for each course with legal_placements(problem, course_id).
      2. Select an unassigned course and try its domain values.
      3. Use is_consistent(problem, assignment, course_id, placement).
      4. Assign, recurse and undo the assignment when necessary (backtracking).
      5. Return a COPY of the complete assignment.

    Extensions: MRV, forward checking, or keeping the best complete timetable
    found within your own time budget. Optimality is not required. The evaluator
    allows five seconds per instance; return before the deadline. Returning {}
    means 'no timetable found', and does NOT prove infeasibility.
    """
    # TODO: implement your CSP search here. Add your own helpers in this section.
    return {}


# ====================== END STUDENT SECTION ======================


def timetable_metrics(problem, assignment):
    """For a VALID complete timetable, return days and internal idle 2h blocks.

    Days: sum distinct teaching/attendance days per teacher and per group.
    Gaps: for each teacher/group and each day separately, count empty two-hour
    blocks between the first occupied block and the END of the last one.
    Empty time before/after classes and overnight time do not count.
    """
    courses = {c["id"]: c for c in problem["courses"]}
    metrics = {}
    for kind, field in (("teacher", "teacher"), ("group", "group")):
        by_person_day = {}
        for cid, placement in assignment.items():
            for s in occupied_slots(problem, cid, placement):
                slot = problem["slots"][s]
                key = (courses[cid][field], slot["day"])
                by_person_day.setdefault(key, set()).add(slot["start"])
        metrics[kind + "_days"] = len(by_person_day)
        metrics[kind + "_gaps"] = sum(
            (max(hours) + 2 - min(hours)) // 2 - len(hours)
            for hours in by_person_day.values()
        )
    return metrics


def validate_schedule(problem, assignment):
    """Single source of truth for local tests and classroom comparison.

    Partial results, extra course IDs, malformed output and every hard-constraint
    violation are invalid. Soft metrics are computed only for valid timetables.
    """
    courses = {c["id"]: c for c in problem["courses"]}
    total = len(courses)
    result = {"valid": False, "errors": [], "scheduled": 0, "total": total,
              "metrics": None, "penalty": None}
    errors = result["errors"]
    if not isinstance(assignment, dict):
        errors.append("Return a dictionary {course_id: (room_id, start_slot_index)}.")
        return result
    result["scheduled"] = len(set(assignment).intersection(courses))
    missing = set(courses) - set(assignment)
    extra = set(assignment) - set(courses)
    if missing:
        errors.append("Missing courses: " + ", ".join(sorted(missing)))
    if extra:
        errors.append("Unknown course IDs: " + ", ".join(sorted(map(str, extra))))
    valid_blocks = {}
    domains = {cid: legal_placements(problem, cid) for cid in courses}
    for cid, placement in assignment.items():
        if cid not in courses:
            continue
        block = occupied_slots(problem, cid, placement)
        if not block:
            errors.append(f"{cid}: malformed placement or non-consecutive/day-crossing slots.")
            continue
        if tuple(placement) not in domains[cid]:
            errors.append(f"{cid}: room type/capacity or teacher availability violated.")
        valid_blocks[cid] = set(block)
    ids = sorted(valid_blocks)
    for pos, cid in enumerate(ids):
        c = courses[cid]
        for oid in ids[pos + 1:]:
            if not valid_blocks[cid].intersection(valid_blocks[oid]):
                continue
            oc = courses[oid]
            shared = []
            if assignment[cid][0] == assignment[oid][0]:
                shared.append("room")
            if c["teacher"] == oc["teacher"]:
                shared.append("teacher")
            if c["group"] == oc["group"]:
                shared.append("student group")
            if shared:
                errors.append(f"{cid} / {oid}: overlapping " + ", ".join(shared) + ".")
    if not errors:
        result["valid"] = True
        result["metrics"] = timetable_metrics(problem, assignment)
        result["penalty"] = sum(result["metrics"].values())
    return result


def public_problems():
    """Independent copies of three public, verified feasible cases (6/10/14 courses)."""
    return copy.deepcopy(_PUBLIC_PROBLEMS)


def render_timetable(problem, assignment, path):
    """Write an offline, printable HTML timetable using the canonical validator."""
    report = validate_schedule(problem, assignment)
    esc = html.escape
    courses = {c["id"]: c for c in problem["courses"]}
    rows = []
    for s, slot in enumerate(problem["slots"]):
        cells = [f"<th>{esc(slot['day'])} {slot['start']:02d}:00–{slot['start']+2:02d}:00</th>"]
        for room in problem["rooms"]:
            events = []
            if isinstance(assignment, dict):
                for cid, value in assignment.items():
                    if cid in courses and s in occupied_slots(problem, cid, value) and value[0] == room["id"]:
                        c = courses[cid]
                        events.append(f"<b>{esc(cid)}</b><br>{esc(c['teacher'])} · {esc(c['group'])}")
            cells.append(f"<td class='{'collision' if len(events)>1 else 'occupied' if events else ''}'>" + "<hr>".join(events) + "</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    status = "VALID" if report["valid"] else "NOT VALID"
    details = (f"Penalty {report['penalty']} · " + esc(str(report["metrics"]))) if report["valid"] else "<br>".join(esc(e) for e in report["errors"])
    headers = "".join(f"<th>{esc(r['id'])}<br>{r['capacity']} · {esc(r['type'])}</th>" for r in problem["rooms"])
    page = f"""<!doctype html><html lang='en'><meta charset='utf-8'>
<meta name='viewport' content='width=device-width'><title>{esc(problem['name'])}</title>
<style>body{{font:17px system-ui;margin:30px;color:#15283b}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #becbd4;padding:10px;min-width:120px}}td{{height:42px}}th{{background:#edf2f6}}.occupied{{background:#e0f2ed}}.collision{{background:#ffcdcd}}p{{line-height:1.5}}@media print{{body{{margin:0;font-size:11px}}}}</style>
<h1>{esc(problem['name'])}</h1><p><b>{status}</b> · {report['scheduled']}/{report['total']} courses</p>
<p>{details}</p><table><thead><tr><th>Time</th>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table>
<p>Each row is one two-hour block. A two-block course appears in both rows. Teacher and group conflicts are listed above even when they occur in different rooms.</p></html>"""
    Path(path).write_text(page, encoding="utf-8")


_PUBLIC_PROBLEMS = {'tiny': {'name': '6 courses on 2 days',
          'slots': [{'day': 'Mon', 'start': 8},
                    {'day': 'Mon', 'start': 10},
                    {'day': 'Mon', 'start': 12},
                    {'day': 'Mon', 'start': 14},
                    {'day': 'Tue', 'start': 8},
                    {'day': 'Tue', 'start': 10},
                    {'day': 'Tue', 'start': 12},
                    {'day': 'Tue', 'start': 14}],
          'rooms': [{'id': 'R40', 'capacity': 40, 'type': 'theory'},
                    {'id': 'R80', 'capacity': 80, 'type': 'theory'},
                    {'id': 'Lab32', 'capacity': 32, 'type': 'lab'}],
          'courses': [{'id': 'C01',
                       'teacher': 'T4',
                       'group': 'G2',
                       'students': 30,
                       'room_type': 'theory',
                       'duration': 2},
                      {'id': 'C03',
                       'teacher': 'T3',
                       'group': 'G2',
                       'students': 30,
                       'room_type': 'theory',
                       'duration': 1},
                      {'id': 'C04',
                       'teacher': 'T2',
                       'group': 'G1',
                       'students': 28,
                       'room_type': 'lab',
                       'duration': 1},
                      {'id': 'C02',
                       'teacher': 'T3',
                       'group': 'G1',
                       'students': 28,
                       'room_type': 'theory',
                       'duration': 2},
                      {'id': 'C06',
                       'teacher': 'T1',
                       'group': 'G2',
                       'students': 30,
                       'room_type': 'theory',
                       'duration': 1},
                      {'id': 'C05',
                       'teacher': 'T2',
                       'group': 'G1',
                       'students': 28,
                       'room_type': 'lab',
                       'duration': 2}],
          'availability': {'T1': [5],
                           'T2': [3, 4, 6, 7],
                           'T3': [0, 1, 3, 4, 6, 7],
                           'T4': [0, 2, 3, 4, 6, 7]}},
 'campus': {'name': '10 courses on 3 days',
            'slots': [{'day': 'Mon', 'start': 8},
                      {'day': 'Mon', 'start': 10},
                      {'day': 'Mon', 'start': 12},
                      {'day': 'Mon', 'start': 14},
                      {'day': 'Tue', 'start': 8},
                      {'day': 'Tue', 'start': 10},
                      {'day': 'Tue', 'start': 12},
                      {'day': 'Tue', 'start': 14},
                      {'day': 'Wed', 'start': 8},
                      {'day': 'Wed', 'start': 10},
                      {'day': 'Wed', 'start': 12},
                      {'day': 'Wed', 'start': 14}],
            'rooms': [{'id': 'R40', 'capacity': 40, 'type': 'theory'},
                      {'id': 'R80', 'capacity': 80, 'type': 'theory'},
                      {'id': 'Lab32', 'capacity': 32, 'type': 'lab'}],
            'courses': [{'id': 'C07',
                         'teacher': 'T2',
                         'group': 'G1',
                         'students': 28,
                         'room_type': 'theory',
                         'duration': 1},
                        {'id': 'C06',
                         'teacher': 'T4',
                         'group': 'G2',
                         'students': 30,
                         'room_type': 'lab',
                         'duration': 1},
                        {'id': 'C09',
                         'teacher': 'T2',
                         'group': 'G2',
                         'students': 30,
                         'room_type': 'lab',
                         'duration': 1},
                        {'id': 'C03',
                         'teacher': 'T2',
                         'group': 'G3',
                         'students': 38,
                         'room_type': 'theory',
                         'duration': 2},
                        {'id': 'C02',
                         'teacher': 'T1',
                         'group': 'G1',
                         'students': 28,
                         'room_type': 'theory',
                         'duration': 1},
                        {'id': 'C08',
                         'teacher': 'T1',
                         'group': 'G1',
                         'students': 28,
                         'room_type': 'theory',
                         'duration': 1},
                        {'id': 'C01',
                         'teacher': 'T1',
                         'group': 'G2',
                         'students': 30,
                         'room_type': 'lab',
                         'duration': 1},
                        {'id': 'C04',
                         'teacher': 'T2',
                         'group': 'G1',
                         'students': 28,
                         'room_type': 'theory',
                         'duration': 1},
                        {'id': 'C10',
                         'teacher': 'T2',
                         'group': 'G1',
                         'students': 28,
                         'room_type': 'theory',
                         'duration': 1},
                        {'id': 'C05',
                         'teacher': 'T2',
                         'group': 'G3',
                         'students': 38,
                         'room_type': 'theory',
                         'duration': 2}],
            'availability': {'T1': [3, 4, 9, 10], 'T2': [0, 1, 2, 3, 5, 6, 7, 8, 9, 10], 'T4': [5, 6, 7]}},
 'busy': {'name': '14 courses on 3 days',
          'slots': [{'day': 'Mon', 'start': 8},
                    {'day': 'Mon', 'start': 10},
                    {'day': 'Mon', 'start': 12},
                    {'day': 'Mon', 'start': 14},
                    {'day': 'Tue', 'start': 8},
                    {'day': 'Tue', 'start': 10},
                    {'day': 'Tue', 'start': 12},
                    {'day': 'Tue', 'start': 14},
                    {'day': 'Wed', 'start': 8},
                    {'day': 'Wed', 'start': 10},
                    {'day': 'Wed', 'start': 12},
                    {'day': 'Wed', 'start': 14}],
          'rooms': [{'id': 'R40', 'capacity': 40, 'type': 'theory'},
                    {'id': 'R80', 'capacity': 80, 'type': 'theory'},
                    {'id': 'Lab32', 'capacity': 32, 'type': 'lab'}],
          'courses': [{'id': 'C01',
                       'teacher': 'T4',
                       'group': 'G2',
                       'students': 30,
                       'room_type': 'theory',
                       'duration': 1},
                      {'id': 'C13',
                       'teacher': 'T2',
                       'group': 'G2',
                       'students': 30,
                       'room_type': 'lab',
                       'duration': 1},
                      {'id': 'C05',
                       'teacher': 'T1',
                       'group': 'G1',
                       'students': 28,
                       'room_type': 'theory',
                       'duration': 1},
                      {'id': 'C09',
                       'teacher': 'T3',
                       'group': 'G4',
                       'students': 24,
                       'room_type': 'lab',
                       'duration': 1},
                      {'id': 'C07',
                       'teacher': 'T3',
                       'group': 'G4',
                       'students': 24,
                       'room_type': 'theory',
                       'duration': 1},
                      {'id': 'C10',
                       'teacher': 'T1',
                       'group': 'G4',
                       'students': 24,
                       'room_type': 'lab',
                       'duration': 1},
                      {'id': 'C04',
                       'teacher': 'T4',
                       'group': 'G3',
                       'students': 38,
                       'room_type': 'theory',
                       'duration': 1},
                      {'id': 'C12',
                       'teacher': 'T3',
                       'group': 'G1',
                       'students': 28,
                       'room_type': 'theory',
                       'duration': 2},
                      {'id': 'C08',
                       'teacher': 'T3',
                       'group': 'G4',
                       'students': 24,
                       'room_type': 'theory',
                       'duration': 2},
                      {'id': 'C11',
                       'teacher': 'T1',
                       'group': 'G4',
                       'students': 24,
                       'room_type': 'lab',
                       'duration': 1},
                      {'id': 'C14',
                       'teacher': 'T4',
                       'group': 'G4',
                       'students': 24,
                       'room_type': 'lab',
                       'duration': 1},
                      {'id': 'C02',
                       'teacher': 'T3',
                       'group': 'G3',
                       'students': 38,
                       'room_type': 'theory',
                       'duration': 1},
                      {'id': 'C06',
                       'teacher': 'T2',
                       'group': 'G2',
                       'students': 30,
                       'room_type': 'theory',
                       'duration': 2},
                      {'id': 'C03',
                       'teacher': 'T4',
                       'group': 'G3',
                       'students': 38,
                       'room_type': 'theory',
                       'duration': 1}],
          'availability': {'T1': [5, 9, 10, 11],
                           'T2': [0, 1, 3, 4, 5, 6, 7, 10],
                           'T3': [0, 1, 2, 5, 7, 8, 9, 10, 11],
                           'T4': [0, 2, 3, 5, 7, 8, 10]}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("tiny", "campus", "busy", "all"), default="all")
    parser.add_argument("--html", help="Export one case to an offline HTML file (requires --case != all).")
    parser.add_argument("--json", help="Export one case, assignment and validation report as JSON.")
    args = parser.parse_args()
    if (args.html or args.json) and args.case == "all":
        parser.error("Select one case when exporting HTML/JSON.")
    cases = public_problems()
    for name, problem in cases.items():
        if args.case not in ("all", name):
            continue
        before = copy.deepcopy(problem)
        started = time.perf_counter()
        try:
            assignment = student_scheduler(problem)
            elapsed = time.perf_counter() - started
            report = validate_schedule(before, assignment)
            if before != problem:
                report.update(valid=False, metrics=None, penalty=None)
                report["errors"].append("Input was modified; treat problem as read-only.")
        except Exception as exc:
            assignment = {}
            elapsed = time.perf_counter() - started
            report = {"valid": False, "errors": [f"{type(exc).__name__}: {exc}"],
                      "scheduled": 0, "total": len(before["courses"]), "metrics": None, "penalty": None}
        print(f"{name}: {'VALID' if report['valid'] else 'NOT VALID'} · {report['scheduled']}/{report['total']} · {elapsed:.4f}s")
        if report["valid"]:
            print("  Penalty:", report["penalty"], report["metrics"])
        else:
            for error in report["errors"]:
                print(" ", error)
        if args.html:
            render_timetable(before, assignment, args.html)
        if args.json:
            Path(args.json).write_text(json.dumps({"problem": before, "assignment": assignment,
                                                  "report": report}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
