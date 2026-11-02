"""Random feasible timetabling instances in the official schema (not part of the submission).

Every instance is built around a planted valid timetable, so it is feasible by construction,
like the teacher's "verified feasible" cases. Availability is each teacher's planted slots plus
random extra slots. Families:

  likely  - looks like the public cases: rooms R40/R80/Lab32 (+ extras for 4-5 rooms), groups
            G1=28, G2=30, G3=38, G4=24 (+ random sizes), teachers T1.., 6-18 courses,
            2-5 days x 4-6 blocks, ~30% two-block courses, ~30% labs
  big     - the announced maximum: 16-18 courses, the rest as in likely
  tight   - dense: few days, many courses, little spare availability
  loose   - lots of spare availability (large search spaces, many optima)
  rooms   - room-bound: few rooms, mostly one room type, many two-block courses
  huge    - 18 courses, 5 days x 6 blocks, 40-100% spare availability (largest search spaces)
  wide    - 16-18 courses, 4-5 days x 5-6 blocks, likely-style availability

    python3 gen.py --family likely -n 200 --seed 1 -o results/likely.json
"""

import argparse
import json
import random

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
GROUP_SIZES = {"G1": 28, "G2": 30, "G3": 38, "G4": 24}
BASE_ROOMS = [("R40", 40, "theory"), ("R80", 80, "theory"), ("Lab32", 32, "lab")]
EXTRA_ROOMS = [("R60", 60, "theory"), ("R30", 30, "theory"), ("R120", 120, "theory"),
               ("Lab24", 24, "lab"), ("Lab40", 40, "lab"), ("Lab30", 30, "lab")]


def family_params(rng, family):
    if family in ("likely", "big"):
        n_days = rng.randint(2, 5)
        n_blocks = rng.randint(4, 6)
        n_courses = rng.randint(16, 18) if family == "big" else rng.randint(6, 18)
        return dict(n_days=n_days, n_blocks=n_blocks, n_courses=n_courses,
                    n_rooms=rng.randint(3, 5), n_teachers=rng.randint(3, 6),
                    n_groups=rng.randint(2, 6), p_two=rng.uniform(0.15, 0.5),
                    p_lab=rng.uniform(0.15, 0.45), p_extra=None)
    if family == "huge":
        # the announced maximum everywhere: 18 courses, 5 days x 6 blocks, generous availability
        return dict(n_days=5, n_blocks=6, n_courses=18, n_rooms=rng.randint(3, 5),
                    n_teachers=rng.randint(3, 6), n_groups=rng.randint(3, 6),
                    p_two=rng.uniform(0.15, 0.5), p_lab=rng.uniform(0.15, 0.45),
                    p_extra=rng.uniform(0.4, 1.0))
    if family == "wide":
        # 16-18 courses on 4-5 days x 5-6 blocks with likely-style availability
        return dict(n_days=rng.randint(4, 5), n_blocks=rng.randint(5, 6),
                    n_courses=rng.randint(16, 18), n_rooms=rng.randint(3, 5),
                    n_teachers=rng.randint(3, 6), n_groups=rng.randint(2, 6),
                    p_two=rng.uniform(0.15, 0.5), p_lab=rng.uniform(0.15, 0.45), p_extra=None)
    if family == "tight":
        n_days = rng.randint(2, 4)
        n_blocks = rng.randint(4, 6)
        return dict(n_days=n_days, n_blocks=n_blocks, n_courses=rng.randint(12, 18),
                    n_rooms=rng.randint(3, 4), n_teachers=rng.randint(3, 5),
                    n_groups=rng.randint(2, 4), p_two=rng.uniform(0.3, 0.6),
                    p_lab=rng.uniform(0.2, 0.4), p_extra=rng.uniform(0.0, 0.25))
    if family == "loose":
        return dict(n_days=rng.randint(3, 5), n_blocks=rng.randint(5, 6),
                    n_courses=rng.randint(12, 18), n_rooms=rng.randint(3, 5),
                    n_teachers=rng.randint(3, 6), n_groups=rng.randint(3, 6),
                    p_two=rng.uniform(0.15, 0.5), p_lab=rng.uniform(0.15, 0.45),
                    p_extra=rng.uniform(0.6, 1.0))
    if family == "rooms":
        return dict(n_days=rng.randint(2, 4), n_blocks=rng.randint(4, 6),
                    n_courses=rng.randint(12, 18), n_rooms=3, n_teachers=rng.randint(4, 6),
                    n_groups=rng.randint(4, 6), p_two=rng.uniform(0.4, 0.7),
                    p_lab=rng.uniform(0.0, 0.15), p_extra=rng.uniform(0.2, 0.8))
    raise ValueError(family)


def make_instance(rng, name, n_days, n_blocks, n_courses, n_rooms, n_teachers, n_groups,
                  p_two, p_lab, p_extra):
    slots = [{"day": d, "start": 8 + 2 * b} for d in DAYS[:n_days] for b in range(n_blocks)]
    extras = rng.sample(EXTRA_ROOMS, n_rooms - 3)
    rooms = [{"id": i, "capacity": c, "type": t} for i, c, t in BASE_ROOMS + extras]
    rng.shuffle(rooms)
    groups = {}
    for g in range(1, n_groups + 1):
        gid = "G%d" % g
        groups[gid] = GROUP_SIZES.get(gid, rng.choice([22, 25, 26, 33, 35, 36, 45]))
    teachers = ["T%d" % t for t in range(1, n_teachers + 1)]
    n_slots = len(slots)

    def block(start, dur):
        if start + dur > n_slots:
            return None
        b = list(range(start, start + dur))
        if any(slots[s]["day"] != slots[start]["day"] for s in b):
            return None
        return b

    for _attempt in range(20):
        busy_room = {r["id"]: set() for r in rooms}
        busy_t = {t: set() for t in teachers}
        busy_g = {g: set() for g in groups}
        courses, planted = [], {}
        ok = True
        for k in range(1, n_courses + 1):
            placed = False
            for _try in range(60):
                t = rng.choice(teachers)
                g = rng.choice(sorted(groups))
                rtype = "lab" if rng.random() < p_lab else "theory"
                dur = 2 if rng.random() < p_two else 1
                fits = [r for r in rooms if r["type"] == rtype and r["capacity"] >= groups[g]]
                if not fits:
                    continue
                options = []
                for r in fits:
                    for s in range(n_slots):
                        b = block(s, dur)
                        if b and not any(x in busy_room[r["id"]] or x in busy_t[t] or x in busy_g[g]
                                         for x in b):
                            options.append((r["id"], s, b))
                if not options:
                    continue
                rid, s, b = rng.choice(options)
                cid = "C%02d" % k
                courses.append({"id": cid, "teacher": t, "group": g, "students": groups[g],
                                "room_type": rtype, "duration": dur})
                planted[cid] = (rid, s)
                busy_room[rid].update(b)
                busy_t[t].update(b)
                busy_g[g].update(b)
                placed = True
                break
            if not placed:
                ok = False
                break
        if ok:
            break
    else:
        return None, None

    used_teachers = sorted({c["teacher"] for c in courses}, key=lambda x: int(x[1:]))
    availability = {}
    for t in used_teachers:
        pe = p_extra if p_extra is not None else rng.choice([0.0, 0.1, 0.25, 0.4, 0.6, 0.8])
        avail = set(busy_t[t])
        for s in range(n_slots):
            if s not in avail and rng.random() < pe:
                avail.add(s)
        availability[t] = sorted(avail)
    rng.shuffle(courses)
    problem = {"name": name, "slots": slots, "rooms": rooms, "courses": courses,
               "availability": availability}
    return problem, planted


def generate(family, n, seed):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        while True:  # dense parameter draws can be impossible to plant: draw again
            params = family_params(rng, family)
            problem, planted = make_instance(rng, "%s-%d-%d" % (family, seed, i), **params)
            if problem is not None:
                break
        out.append({"problem": problem, "planted": planted, "params": params})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="likely")
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()
    data = generate(args.family, args.n, args.seed)
    with open(args.out, "w") as f:
        json.dump(data, f)
    print("wrote %d %s instances to %s" % (len(data), args.family, args.out))


if __name__ == "__main__":
    main()
