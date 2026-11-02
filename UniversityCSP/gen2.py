"""Instance styles that differ from gen.py (not part of the submission).

gen.py copies the public cases: regular 2-hour days, availability = planted slots + random extra
slots. These families vary what a different generator might do:

  irregular  6-block days 8-18 h, lunch breaks (8,10,14,16), days with different block counts
  blocks     availability in whole days / mornings / afternoons, decided before planting
  teachers   many teachers (6-8) with few courses each, 2-3 groups
  groups     few teachers (2-3) teaching many groups (5-8)
  rooms5     5 rooms of mixed types and sizes, big groups that need big rooms, many labs
  dense2     2 days x 6 blocks with 16-18 courses
  max        18 courses, 5 days x 6 blocks, block-style availability

Every instance is built around a planted timetable that satisfies the official rules
(occupied_slots: consecutive indices, same day, +2 h), so all are feasible.

    python3 gen2.py --family irregular -n 100 --seed 21 -o results/s_irregular.json
"""

import argparse
import json
import random

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
ROOM_POOL = [("R30", 30, "theory"), ("R40", 40, "theory"), ("R60", 60, "theory"),
             ("R80", 80, "theory"), ("R120", 120, "theory"), ("Lab24", 24, "lab"),
             ("Lab32", 32, "lab"), ("Lab40", 40, "lab")]


def day_hours(rng, style, n_blocks):
    if style == "regular":
        return [8 + 2 * b for b in range(n_blocks)]
    if style == "six":
        return [8, 10, 12, 14, 16, 18][:n_blocks]
    if style == "lunch":
        return [8, 10, 14, 16, 18][:n_blocks]
    if style == "odd":
        return [9 + 2 * b for b in range(n_blocks)]
    raise ValueError(style)


def make_slots(rng, family, n_days):
    slots = []
    if family == "irregular":
        kind = rng.choice(["six", "lunch", "odd", "uneven"])
        for d in DAYS[:n_days]:
            if kind == "uneven":
                hours = day_hours(rng, "regular", rng.randint(3, 6))
            elif kind == "lunch":
                hours = day_hours(rng, "lunch", rng.randint(4, 5))
            else:
                hours = day_hours(rng, kind, 6 if kind == "six" else rng.randint(4, 6))
            slots += [{"day": d, "start": h} for h in hours]
    else:
        n_blocks = 6 if family in ("dense2", "max") else rng.randint(4, 6)
        for d in DAYS[:n_days]:
            slots += [{"day": d, "start": h} for h in day_hours(rng, "regular", n_blocks)]
    return slots


def block_of(slots, start, dur):
    """Official occupied_slots rule on slot indices."""
    if start + dur > len(slots):
        return None
    first = slots[start]
    b = list(range(start, start + dur))
    for off, s in enumerate(b):
        if slots[s]["day"] != first["day"] or slots[s]["start"] != first["start"] + 2 * off:
            return None
    return b


def block_availability(rng, slots, mode):
    days = sorted({s["day"] for s in slots}, key=DAYS.index)
    by_day = {d: [i for i, s in enumerate(slots) if s["day"] == d] for d in days}
    if mode == "days":
        chosen = rng.sample(days, rng.randint(max(1, len(days) // 2), len(days)))
        return {i for d in chosen for i in by_day[d]}
    if mode in ("mornings", "afternoons"):
        out = set()
        for d in days:
            idx = by_day[d]
            half = (len(idx) + 1) // 2
            out.update(idx[:half] if mode == "mornings" else idx[len(idx) - half:])
        return out
    if mode == "mixed":
        out = set()
        for d in days:
            idx = by_day[d]
            r = rng.random()
            if r < 0.4:
                out.update(idx)
            elif r < 0.7:
                half = (len(idx) + 1) // 2
                out.update(idx[:half] if rng.random() < 0.5 else idx[len(idx) - half:])
        return out or set(by_day[days[0]])
    raise ValueError(mode)


def params_for(rng, family):
    if family == "irregular":
        return dict(n_days=rng.randint(2, 5), n_courses=rng.randint(10, 18), n_teachers=rng.randint(3, 6),
                    n_groups=rng.randint(2, 5), n_rooms=rng.randint(3, 5), p_two=rng.uniform(0.15, 0.5),
                    p_lab=rng.uniform(0.15, 0.4), avail="extra")
    if family == "blocks":
        return dict(n_days=rng.randint(3, 5), n_courses=rng.randint(10, 18), n_teachers=rng.randint(3, 6),
                    n_groups=rng.randint(2, 5), n_rooms=rng.randint(3, 5), p_two=rng.uniform(0.15, 0.5),
                    p_lab=rng.uniform(0.15, 0.4), avail="blocks")
    if family == "teachers":
        return dict(n_days=rng.randint(2, 5), n_courses=rng.randint(12, 18), n_teachers=rng.randint(6, 8),
                    n_groups=rng.randint(2, 3), n_rooms=rng.randint(3, 5), p_two=rng.uniform(0.15, 0.5),
                    p_lab=rng.uniform(0.15, 0.4), avail="extra")
    if family == "groups":
        return dict(n_days=rng.randint(3, 5), n_courses=rng.randint(12, 18), n_teachers=rng.randint(2, 3),
                    n_groups=rng.randint(5, 8), n_rooms=rng.randint(3, 5), p_two=rng.uniform(0.15, 0.5),
                    p_lab=rng.uniform(0.15, 0.4), avail="extra")
    if family == "rooms5":
        return dict(n_days=rng.randint(2, 5), n_courses=rng.randint(12, 18), n_teachers=rng.randint(3, 6),
                    n_groups=rng.randint(3, 6), n_rooms=5, p_two=rng.uniform(0.2, 0.5),
                    p_lab=rng.uniform(0.3, 0.6), avail="extra", big_groups=True)
    if family == "dense2":
        return dict(n_days=2, n_courses=rng.randint(16, 18), n_teachers=rng.randint(4, 6),
                    n_groups=rng.randint(4, 6), n_rooms=rng.randint(3, 5), p_two=rng.uniform(0.1, 0.35),
                    p_lab=rng.uniform(0.15, 0.4), avail="extra")
    if family == "max":
        return dict(n_days=5, n_courses=18, n_teachers=rng.randint(3, 6), n_groups=rng.randint(3, 6),
                    n_rooms=rng.randint(3, 5), p_two=rng.uniform(0.15, 0.5), p_lab=rng.uniform(0.15, 0.4),
                    avail="blocks")
    raise ValueError(family)


def make(rng, family, name):
    for _ in range(200):
        prm = params_for(rng, family)
        slots = make_slots(rng, family, prm["n_days"])
        n_slots = len(slots)
        if prm.get("big_groups"):
            rooms_def = [("R40", 40, "theory"), ("R80", 80, "theory")] + rng.sample(
                [r for r in ROOM_POOL if r[0] not in ("R40", "R80")], 3)
        else:
            rooms_def = [("R40", 40, "theory"), ("R80", 80, "theory"), ("Lab32", 32, "lab")] + rng.sample(
                [r for r in ROOM_POOL if r[0] not in ("R40", "R80", "Lab32")], prm["n_rooms"] - 3)
        rooms = [{"id": i, "capacity": c, "type": t} for i, c, t in rooms_def]
        rng.shuffle(rooms)
        sizes = [22, 24, 26, 28, 30, 33, 35, 38]
        if prm.get("big_groups"):
            sizes += [45, 55, 70]
        groups = {"G%d" % g: rng.choice(sizes) for g in range(1, prm["n_groups"] + 1)}
        teachers = ["T%d" % t for t in range(1, prm["n_teachers"] + 1)]
        if prm["avail"] == "blocks":
            pre = {t: block_availability(rng, slots, rng.choice(["days", "mornings", "afternoons", "mixed"]))
                   for t in teachers}
        else:
            pre = {t: set(range(n_slots)) for t in teachers}
        busy_r = {r["id"]: set() for r in rooms}
        busy_t = {t: set() for t in teachers}
        busy_g = {g: set() for g in groups}
        courses = []
        ok = True
        for k in range(1, prm["n_courses"] + 1):
            placed = False
            for _try in range(80):
                t = rng.choice(teachers)
                g = rng.choice(sorted(groups))
                rtype = "lab" if rng.random() < prm["p_lab"] else "theory"
                dur = 2 if rng.random() < prm["p_two"] else 1
                fits = [r for r in rooms if r["type"] == rtype and r["capacity"] >= groups[g]]
                options = []
                for r in fits:
                    for s in range(n_slots):
                        b = block_of(slots, s, dur)
                        if b and all(x in pre[t] and x not in busy_r[r["id"]] and x not in busy_t[t]
                                     and x not in busy_g[g] for x in b):
                            options.append((r["id"], s, b))
                if not options:
                    continue
                rid, s, b = rng.choice(options)
                courses.append({"id": "C%02d" % k, "teacher": t, "group": g, "students": groups[g],
                                "room_type": rtype, "duration": dur})
                busy_r[rid].update(b)
                busy_t[t].update(b)
                busy_g[g].update(b)
                placed = True
                break
            if not placed:
                ok = False
                break
        if not ok:
            continue
        used = sorted({c["teacher"] for c in courses}, key=lambda x: int(x[1:]))
        availability = {}
        for t in used:
            if prm["avail"] == "blocks":
                availability[t] = sorted(pre[t])
            else:
                pe = rng.choice([0.0, 0.1, 0.25, 0.4, 0.6, 0.8])
                av = set(busy_t[t]) | {s for s in range(n_slots) if rng.random() < pe}
                availability[t] = sorted(av)
        rng.shuffle(courses)
        return {"name": name, "slots": slots, "rooms": rooms, "courses": courses,
                "availability": availability}
    raise RuntimeError("could not plant " + name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    data = [{"problem": make(rng, args.family, "%s-%d-%d" % (args.family, args.seed, i))}
            for i in range(args.n)]
    with open(args.out, "w") as f:
        json.dump(data, f)
    print("wrote %d %s instances to %s" % (len(data), args.family, args.out))


if __name__ == "__main__":
    main()
