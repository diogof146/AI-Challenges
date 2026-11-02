# University timetabling CSP (PL7)

My scheduler for the PL7 classroom comparison of the Artificial Intelligence course. Each course has
a fixed teacher and student group, and the scheduler picks a room and a start slot for every course,
`student_scheduler(problem) -> {course_id: (room_id, start_slot)}`. Hard constraints: no shared
room, teacher or group at the same time, the right room type with enough seats, consecutive blocks
on one day, and the teacher available in every block.

The ranking is: (1) number of valid complete timetables, (2) total penalty P = teacher days + group
days + teacher gaps + group gaps over all cases. Runtime is officially diagnostic only, but each
case has a hard 5-second limit, and speed has broken ties in every challenge so far. So the goal is
the **optimal** timetable on every case, as fast as possible, with no risk of an invalid answer or
a timeout. The scheduler proves the optimum on the three public cases in about 1 ms each (tiny 10,
campus 10, busy 13), and reaches the optimum computed by OR-Tools CP-SAT on all 3,253 test
instances.

The submitted file is `UniversityCSP.py`, renamed `AI_2026_G07_<N1>_<N2>_<N3>_W07.py`: the
teacher's starter with only the STUDENT SECTION filled in. It is generated from
`approaches/submission.py` by `build_submission.py`, which checks that everything outside the
student section is byte-identical to the starter.

## Running it

```bash
python3 UniversityCSP.py --case all                       # public cases: VALID 10 / 10 / 13
python3 build_submission.py                               # rebuild UniversityCSP.py and verify it
python3 build_submission.py --check                       # is UniversityCSP.py up to date?
python3 tests/test_agent.py const:UniversityCSP.py --quick    # safety suite (~20 s)
python3 bench.py const:UniversityCSP.py --suite all --time 0  # all test sets against the optima
python3 compare.py UniversityCSP.py other.py --suite public,likely,v_likely --limit 40
```

`const:FILE` loads only `student_scheduler` from the file, with nothing but builtins around it,
because the platform may copy just the function. Everything lives inside it, standard library only.
OR-Tools is used only offline, to compute the reference optima (`ref_cpsat.py`).

## How it works

**The model.** One variable per course, with (room, start slot) values from the official domain
(room type and capacity, consecutive same-day blocks, teacher availability). Two courses that share
a room, teacher or group can't overlap. The search only branches on the start slot: the rooms are
assigned on the side, so equivalent rooms never multiply the search tree. For the objective, one
person's days + gaps on one day equals `1 + span - blocks`. The load is fixed, so minimising P is
the same as minimising the sum of `1 + span` over person-days, and that sum can only grow as
classes are added. This is what makes the lower bounds below valid.

**Branch and bound.** Each teacher and group is one integer with a bit per slot. The course with
the fewest free slots goes first (MRV), forward checking removes slots taken by the same teacher,
group or by full rooms, and values are tried in order of their lower bound. The bound adds, for
every person, the least extra cost of fitting their remaining classes into the slots still open to
them, from exact per-day tables and a small DP over the days. Identical courses must take
increasing slots, which removes symmetric copies of the same timetable. Each day keeps a valid room
plan, re-solved exactly when a new course doesn't fit. Checking rooms only at the end was a bad
idea: two-block courses must keep one room, and one instance produced 430,000 dead ends without a
single timetable. If this search finishes in its 150 ms, the timetable is optimal, which covers
most public-like cases.

**Large neighbourhood search** otherwise. It frees most of the courses (one person's, two days'
or random ones), re-solves them with the same branch and bound under a 50-node limit and random
tie-breaking, and keeps the result if it is at least as good. About 2,000 of these quick rebuilds
run per second. Re-solving almost everything worked much better than small, targeted changes:
the hard misses were always "someone uses one day more than needed", which takes many courses
moving together.

**Two exact searches to prove the optimum.** While LNS runs, two complete searches bounded by the
best penalty so far try to show that nothing better exists:

- The same branch and bound, once, for 30% of the time, starting when LNS has stalled for 500
  iterations. With a good bound it is much faster than the first time.
- A branch and bound over the **day** of each course, in 30 ms turns with 15 ms of LNS. Once every
  course has a day, each day can be solved on its own, so it only needs person-days plus the
  fewest gaps of each day, with bounds from each person scheduled alone and from days that a
  person's remaining classes force.

The slot search is faster on most public-like cases, the day search on the largest ones. If
either one finishes, the timetable is proven optimal and the scheduler returns.

**Safety.** Every new best timetable is saved as soon as it is found, the final answer is checked
with a copy of the official validator, and an independent plain backtracking solver is kept as a
fallback. The problem is only read, never modified, and the search stops after 3 seconds (the
limit is 5 including import).

## How I tested it

- **Instances** (`gen.py`, `gen2.py`): random cases in the official schema, each built around a
  planted timetable so all are feasible. 1,300 for tuning (seven families: public-like, big,
  tight, loose, room-bound, the 18-course 5×6 maximum, wide), 1,250 with fresh seeds kept for the
  final check only (`results/v_*`), and 700 in other styles in case the teacher's generator differs
  (lunch breaks and odd hours, availability in whole days, many teachers or many groups, 5 rooms,
  18 courses on 2 days).
- **True optimum** of every instance from OR-Tools CP-SAT with an exact model of the official
  rules (`ref_cpsat.py`), every solution re-checked with the official validator.
- **Benchmarks** (`bench.py`, `compare.py`): each problem is deep-copied, the scheduler is called,
  the input is checked for changes, the result goes through the official `validate_schedule` and
  its penalty is compared with the optimum. `compare.py` runs every case in a fresh interpreter
  and times only the call, the way the starter's `main()` does.
- **Safety suite** (`tests/test_agent.py`): the public cases, 200 tiny instances against a brute-
  force optimum, every test instance inside the time limit, and 19 odd inputs (no courses, missing
  availability, duplicate or non-string ids, lunch breaks, a 3-block course, an infeasible case, an
  oversized one). It passes on Python 3.9 to 3.14.
- **Evaluator mimic** (`evaluator_mimic.py`): a fresh process per case imports the file and calls
  the function, killed at 5 s, to measure the full time the limit covers.
- **Fixed node budgets** (`ttt.py`) for strategy comparisons, because the PC was in use during
  the runs and time-based comparisons were noisy.

## Results

The submitted function on Python 3.12, against the CP-SAT optimum:

| Instances | Valid | At the optimum | Mean time |
|---|---|---|---|
| public: tiny, campus, busy | 3/3 | 3/3 | 0.001 s |
| fresh validation set, never tuned on (7 families) | 1,250/1,250 | 1,250/1,250 | 0.11 s |
| other instance styles (7 families) | 700/700 | 700/700 | 0.10 s |
| tuning set (7 families) | 1,300/1,300 | 1,300/1,300 | 0.10 s |

- Public-like cases take 0.02 s on average, the 18-course maximum 0.34 s. Only 18 of the 3,253
  instances use the full 3 s, and those already have the optimum without a proof.
- In a fresh process per case, the slowest full run (start-up, import and call) was 3.04 s, with no
  timeouts and no input changes. With 36 processes at once on 12 cores, every answer was still
  valid and optimal.
- Python 3.12 is the fastest version for this code, about 7% faster than 3.14 and 10-15% faster
  than 3.11 and 3.13.

## What I tried

| Approach | Idea | Result | Verdict |
|---|---|---|---|
| `bnb1` | branch and bound on start slots, rooms checked at the end | 999/1,000 valid | ✗ one case found no timetable in 10 s |
| `bnb2` | + symmetry breaking, bound on slots still reachable | campus 871 → 124 nodes | |
| `bnb3` | + exact room plan during the search | 1,000/1,000 valid, 984 optimal | |
| `lns1` | branch and bound, then LNS with large exact repairs | fixed 6 of 8 hard misses | |
| `hyb1` | rewritten engine (+40% nodes per second) + LNS | 996/1,000 optimal | |
| `day1` | assign days first, then solve each day exactly | proved 2 of 12 huge cases (hyb1: 7) | ✗ alone; see the day search below |
| `hyb2` | targeted neighbourhoods, adaptive weights | 124 misses on the hard set (hyb1: 39) | ✗ |
| `sa1` | simulated annealing | 182 misses on the hard set | ✗ |
| random ties | random tie-breaking inside the LNS repairs | 39 → 11 misses | the biggest single gain |
| repair size | 25 to 1,500 nodes per repair | 50 best | |
| portfolio | 50-node LNS + one complete search bounded by LNS | 0 misses on the hard set | kept |
| restarts, accepting worse moves, value noise, more time | | no better or worse | ✗ |
| `submission_v2` | the hot loop tightened | 13% less CPU, same search | |
| `submission_v3` | bound tables built on first use, longer first search | public-like -13% | |
| shorter time limit | 2.5 s / 2.0 s | public-like +30%, 2.0 s also missed two optima | ✗ |
| **`submission`** | **+ day search over the day of each course, taking turns with LNS** | **3 misses → 0, total time -58%** | **submitted** |

`approaches/` keeps every version; `hyb1` has every option as a parameter for the experiments.

## Files

| File | What it is |
|---|---|
| `UniversityCSP.py` | **The submission** (generated) |
| `UniversityCSP_original.py` | The teacher's starter, untouched |
| `PL_07.pdf` | The assignment |
| `approaches/` | `submission.py` and every earlier version and experiment |
| `build_submission.py` | Builds `UniversityCSP.py` from the starter and an approach, and verifies it |
| `tests/test_agent.py` | Safety suite |
| `bench.py`, `compare.py` | Benchmarks against the optima; `compare.py` runs each case in a fresh process |
| `evaluator_mimic.py` | Fresh-process runs with the 5 s kill, like the classroom |
| `ttt.py` | Time to reach the optimum, with fixed node budgets |
| `gen.py`, `gen2.py` | Instance generators |
| `ref_cpsat.py` | Reference optima with OR-Tools CP-SAT (offline only) |
| `common.py` | Shared helpers |
| `results/` | Test instances and their optima |
