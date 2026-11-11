# Job shop scheduling (PL8)

My solver for the PL8 challenge of the Artificial Intelligence course. Each of the n jobs has an
ordered list of operations, one on every machine, and a machine runs one operation at a time.
`student_solver(problem, seed, time_limit)` has to return a list of job IDs, where the k-th time a
job appears schedules its k-th operation. The official decoder starts each operation as soon as
its job and its machine are free, and the makespan is when the last job finishes.

The ranking is: (1) number of valid runs out of 18 (6 instances, seeds 7, 42 and 2026), (2) the
mean gap `100 × (makespan / lower bound - 1)`, where the lower bound is the longest job or the
busiest machine. Each run has 2 seconds including the import, and the time is not part of the
score, so the solver uses all of the `time_limit` it is given.

The submitted file is `AI_2026_G07_51084_51529_51258_W08.py`, a copy of `JobShopMH.py`: the
teacher's starter with only the STUDENT SECTION filled in. It is generated from
`approaches/submission.py` by `build_submission.py`, which checks that everything outside the
student section is unchanged. The whole solver is inside `student_solver`, helpers and imports
included. Each call also prints two lines of a song before it starts, a joke for the classroom
tournament.

## Running it

```bash
python3 JobShopMH.py --case all --seed 42                 # public cases
python3 JobShopMH.py --case ta01 --html ta01.html         # Gantt chart of one case
python3 build_submission.py                               # rebuild JobShopMH.py and verify it
python3 tests/test_agent.py JobShopMH.py                  # safety suite (~1 min)
python3 tests/same_search.py approaches/sub7.py JobShopMH.py   # a faster version must search the same
python3 bench.py JobShopMH.py,ts_n5 --suite ta --seeds 7,42,2026   # race solvers like the classroom
```

## How it works

**What is searched.** The list of job IDs is only the output format. Inside, the solver keeps the
order of the operations on every machine. Together with the job order this is a graph, and the
makespan is its longest path (the critical path). At the end the operations are listed by start
time, and the official decoder turns that list back into exactly the same schedule. Nothing is
lost: an optimal schedule can always be written this way.

**Start.** A Giffler-Thompson schedule: at each step it finds the operation that could finish
first, and among the operations on that machine that could start before that time, the one whose
job has the most work left goes first.

**Tabu search.** Every iteration takes one critical path and cuts it into blocks, runs of
operations on the same machine. Only moves inside these blocks can shorten the makespan: an
operation of a block is moved to the front or to the back of its block (the N6 neighbourhood).
Each move is scored without rebuilding the schedule, by recomputing the start and the remaining
time of the moved operations only (the Balas-Vazacopoulos estimate), and moves that could create a
cycle are skipped. The best move is applied, and the pairs of operations it reversed are tabu for
7 to 11 iterations, unless a move would beat the best makespan so far. Ties are broken at random,
which is where the seed comes in.

**Restarts.** After 3,000 iterations without a new best schedule, the search goes back to the best
one and swaps 2 to 6 random pairs of neighbouring operations on its critical path. After 12 such
restarts in a row without beating the best schedule of the run, it starts again from a new
Giffler-Thompson schedule with random priorities, and keeps the best of the run aside.

**Speed.** Python is slow, so the number of iterations decides a lot: on the Taillard cases twice
the time brings the distance to the optimum from 1.50% to 1.28%. After a move, the earliest end
times are recomputed only from the moved block onwards and the tails only from it backwards, in an
order of the operations sorted by start time that is repaired just around the block. These two
passes are about half of the time; they start a list iterator at the right position instead of
copying a slice of the order. Scoring a move stops as soon as it cannot win, and most moves would
create a cycle (16 of the 27 per iteration on ta11), so that test comes first, against values that
are the same for the whole block. The tabu test of a move first looks at one number per operation,
an upper bound on all its tabu entries, and reads the pairs only when that is not enough. On my PC
(Python 3.14) that is about 68,000 iterations per second on a 15×15 case and 50,000 on a 20×15 one.

**Safety.** The problem is only read. The solver decodes its own result before returning and
falls back to the round-robin list if anything is wrong. The search stops 50 ms before
`time_limit`, and from its last look at the clock to the return it needs less than 1 ms.

That leaves the operating system. When other programs take the CPU, the loop sees a long gap
between two looks at the clock. It then stops earlier, by 1.5 times the longest gap it has seen
(only gaps over 10 ms count, and at most 150 ms earlier). On a quiet PC nothing changes. With 14
busy processes on my 12 cores, 198 runs stayed below 1.84 s. Without this rule the slowest valid
run took 1.97 s and one was killed at 2.01 s.

## How I tested it

- **Instances** (`cases/`): the 82 benchmark instances from the literature that fit the size range
  (Taillard ta01-ta20, Fisher and Thompson, Lawrence, Adams, Balas and Zawack, Applegate and Cook,
  Storer, Wu and Vaccari) with their known optima, and 110 random instances of every shape from
  `gen.py`, with optimal or best makespans from OR-Tools CP-SAT (`ref_cpsat.py`, offline only).
- **Benchmarks** (`bench.py`): every run is a fresh interpreter that imports the file and gets the
  same `time_limit` as in the classroom (2 s minus the import, minus 0.15 s), killed after 2 s. The
  returned list goes through the official validator, and the input is checked for changes.
- **Safety suite** (`tests/test_agent.py`): the public cases with the three seeds, sizes from 1×1
  to 100×20, zero and negative time limits, input mutation and plain-int output. It passes on
  Python 3.9 to 3.14.
- **Same search** (`tests/same_search.py`): a change that only makes the code faster is accepted
  when, with a clock that counts iterations, the old and the new file return the same schedule
  and leave the random generator in the same state. The last one was checked on all 194 instances
  and on 1,600 random ones.

## Results

Classroom seeds 7, 42 and 2026, on my PC (Python 3.14):

| Case | Lower bound | Optimum | Round-robin | This solver |
|---|---|---|---|---|
| tiny3x3 | 10 | 11 | 11 | 11, 11, 11 |
| workshop6x6 | 126 | 149 | 165 | 149, 149, 149 |
| ta01 | 977 | 1231 | 1596 | 1231, 1241, 1231 |
| ta11 | 1139 | 1357 | 2034 | 1377, 1369, 1388 |
| **mean gap** | | **18.35%** | **45.72%** | **18.89%** |

The search makes no decision based on the clock: with the same seed it always takes the same path,
and the clock only decides where it stops. On my PC the results above are reached between 15% and
75% of the time, so on a slower PC the same runs just stop earlier:

| Speed of the PC (mine = 100%) | 75% or more | 67% | 60% | 50% | 45% | 27-44% |
|---|---|---|---|---|---|---|
| mean gap on the public cases | 18.89% | 18.90% | 19.05% | 19.19% | 19.29% | 19.36% |

The seed matters more: over 30 other seeds, ta01 ends between 1231 and 1248 (mean 1240.8) and ta11
between 1366 and 1405 (mean 1384.7), a mean gap of 19.21%. tiny3x3 is the one case the solver
cannot improve: round-robin is already optimal there.

Distance to the optimum (or best known makespan) over 194 instances and the three seeds, next to
two simpler solvers: `ts_n5`, a textbook tabu search, and `sa_seq`, simulated annealing on the job
list:

| Instances | This solver | `ts_n5` | `sa_seq` |
|---|---|---|---|
| Taillard 15×15 (10) | 0.83% | 1.82% | 6.40% |
| Taillard 20×15 (10) | 1.81% | 3.74% | 11.52% |
| other benchmarks with 20 jobs and 10-15 machines (18) | 2.30% | 4.70% | 11.73% |
| other benchmarks (44) | 0.13% | 0.47% | 1.77% |
| random 15-20 × 10-15 (30) | 0.55% | 1.66% | 6.85% |
| random 10-15 × 8-12 (30) | 0.16% | 0.82% | 2.68% |
| random small, tall and wide (50) | 0.00% | 0.00% | 0.01% |

All 582 runs were valid, and the slowest took 1.87 s from start-up to exit with other programs
open on the PC (1.86 s on Python 3.10). In 13 of them the PC was busy enough for the search to
stop 30 to 110 ms early. `sa_seq` ran out of time in 3 of its runs. With half the time limit (a
little under half of the iterations) the mean gap on the public cases is 19.29%, against 20.41%
for `ts_n5` and 25.80% for `sa_seq`.

## What I tried

On the 20 Taillard cases with five seeds, as distance to the optimum (in brackets: the version it
was compared with, in the same run). The rows with paired runs compare two versions on the same
instances and seeds, over all instance sets.

| Approach | Idea | Result | Verdict |
|---|---|---|---|
| `sa_seq` | simulated annealing on the list (swap and insert) | 8.8% | ✗ |
| `ga_list` | genetic algorithm on the list (POX crossover) | 15.3% | ✗ |
| `sa_n1` | simulated annealing with critical-block moves | 4.6% | ✗ |
| `ts_n5` | textbook tabu search, swaps at block ends, full recomputation | 2.9% | |
| `ts1` | local repair of the order, N5 / N6 / N7 moves | 2.19 / 1.67 / 1.85% | N6 |
| `ts2` | end times and tails stored with the duration, faster | same search, +30% speed | kept |
| `ts3` | random critical path, restarts from a pool of good schedules | 1.60 / 1.59% (1.54%) | ✗ |
| `ts_pop` | population of schedules, recombined, then tabu search | 1.52-1.67% (1.50%) | ✗ |
| back jumps | return to an earlier best and take its next move (TSAB) | 1.50% (1.50%) | ✗ |
| `ts4` | recompute only operations whose neighbours changed | same search, 0.71× speed | ✗ |
| `ts5`, `ts7` | variables bound as locals, pruned move scoring, precomputed index ranges | same search, +12% speed | kept |
| tenure | 5-8 / 7-11 / 10-15 / 14-21 / 20-30 iterations | 1.51 / 1.50 / 1.52 / 1.87 / 2.34% | 7-11 |
| restarts | after 1,000 / 3,000 / 10,000 idle iterations, or never | 1.94 / 1.52 / 1.62 / 1.75% | 3,000 |
| shorter moves | moves of at most 2 / 3 / 4 positions | 1.68 / 1.62 / 1.56% (1.53%) | ✗ |
| other restarts | bigger shakes, tabu shakes, longer tenure after failures, a shuffled time window | no better or worse | ✗ |
| `ts6` | fresh random start after 12 failed restarts | -0.034 points over 884 paired runs (t = -3.5) | kept |
| fresh starts | after 9 or 16 failures, alternating with the best, merged with the best schedule, or with 4,000 idle iterations per restart | no difference over 524-1,048 paired runs | ✗ |
| frequency memory | penalise moves that were applied often (weight 0.5 / 2) | no difference / +0.09 points (t = 3.1) | ✗ |
| ties | equal estimates broken at random / first / last | no difference over 785 paired runs | random |
| more time | 0.5× / 2× / 4× the time | 1.84 / 1.28 / 1.15% | |
| faster scoring | per block, the cycle test before anything else; one expression per operation in the two passes; the tenure drawn from the same random bits as `randint` but without its calls; shakes applied like moves; when the moved operation reaches nothing else in the window (nearly 9 moves in 10), the order is repaired with two slices | same search, +6% speed on Python 3.14 and 3.10, +3 to 6% on 3.11 to 3.13 | kept |
| earlier stop under load | the stop moves forward by 1.5 times the longest gap between two looks at the clock | on an overloaded PC 198 of 198 runs valid (197 without), no change on a quiet one | kept |
| faster bookkeeping | one number per operation above all its tabu entries, read before the pairs; the two passes start an iterator inside the order instead of copying it; a shorter walk along the critical path; no marking when the moved operation reaches nothing else in the window | same search, +4 to 7% speed on Python 3.10 to 3.14: better in 24 of the 582 runs, worse in none | kept |
| other speed ideas | stopping the passes once nothing changes (a move changes about half of the operations after it), no garbage collector, `islice`, a tuple or a record per position (15% faster passes alone, nothing inside the search), `max()`, float times, separate code for blocks of two, one more bound before scoring a move | no gain | ✗ |
| restart point | the latest schedule as good as the best one, instead of the first | -0.04 points on big cases over 1,560 paired runs, but a 15×10 case got stuck on a plateau in 16 of 20 runs (3 before) | ✗ |
| `sub5` | the restart point above and a wait of 32 iterations per operation on cases of 200 operations or more, 16 below | -0.12 points on big cases (t = -3.1), equal on the others and over 30 seeds of the public cases, worse with the classroom seeds | ✗ |
| more restarts | growing shakes, a slightly worse restart point, a whole machine re-sequenced with Schrage's rule, fresh starts on the reversed problem, racing short starts, keeping the tabu list, a wait set from the speed of the PC | no better or worse | ✗ |

I did not take `sub5` although it is better on average: the classroom seeds always give the same
runs on the public cases, and with `sub5` those are worse at any speed of the PC (19.43-19.71%
against 18.89-19.48%), which costs more than it could gain on the two hidden cases.

`approaches/` keeps every version; each takes its options from the `JS_OPTS` variable, for
example `bench.py "ts5+nbr=n7+tmin=7+tmax=11"`. `ts8` to `ts15` add the restart options.

## Files

| File | What it is |
|---|---|
| `JobShopMH.py` | **The submission** (generated) |
| `AI_2026_G07_51084_51529_51258_W08.py` | The same file under the name it was submitted with |
| `JobShopMH_original.py` | The teacher's starter, untouched |
| `PL_08.pdf` | The assignment |
| `approaches/` | `submission.py` and every earlier version and experiment (`sub7`: the same search before the last speed changes) |
| `build_submission.py` | Builds `JobShopMH.py` from the starter and an approach, and verifies it |
| `bench.py` | Races solvers in fresh processes with the classroom time limit |
| `tests/test_agent.py` | Safety suite |
| `tests/same_search.py` | Checks that two solver files run exactly the same search |
| `gen.py`, `ref_cpsat.py` | Random instances and their reference makespans (CP-SAT, offline) |
| `common.py` | Shared helpers |
| `instances/`, `cases/` | Public cases; benchmark and random instances with `refs.json` |
