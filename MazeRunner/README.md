# Maze Runner tournament agent

My agent for the PL6 tournament of the Artificial Intelligence course. A map is a grid of walls and
free cells with terrain costs 1, 3 or 5, and a move costs the cost of the cell you enter. The agent,
`student_agent(maze, start, goal)`, returns a minimum-cost path as a list of `(row, col)`, or `[]` if
the goal can't be reached.

The ranking is: (1) maps solved, (2) path quality, (3) total time. Any correct Dijkstra or A* ties
on the first two, so the tournament is decided by speed. My agent always returns an optimal path
and is about **40× faster than a textbook Dijkstra** and 3–4× faster than a well-tuned heap Dijkstra.

The submitted file is `maze.py`: the teacher's starter with only `student_agent` filled in. It is
generated from `approaches/submission.py` by `build_submission.py`.

## Running it

```bash
python3 maze.py                                   # the five public examples
python3 tests/test_agent.py maze.py --same-rules  # correctness suite (~20 s)
python3 bench.py maze.py ref_ucs heap_int         # timing against the baselines
python3 build_submission.py                       # rebuild maze.py from approaches/submission.py
```

## How it works

**The first discovery is final.** Entering a cell costs the same from every side, and Dijkstra
expands cells in order of cost, so a cell's cost is already final the first time any neighbour
reaches it. Every cell is queued exactly once and the search stops the moment the goal is reached.
Since costs are only 1, 3 or 5, a ring of 6 buckets replaces the priority queue (Dial's algorithm).
This one observation made the search about 2× faster.

On top of that there are three searches, and the agent picks the fastest one for the map:

- **One-sided bucket search**, as above. Best on mazes and short trips.
- **Bit-parallel search**, best on open maps. A set of cells is one Python integer with a bit per
  cell, so moving the whole frontier one step is a few shifts and ANDs/ORs over the entire map,
  done in C. Each step costs the same however many cells it reaches, which is why it's bad in long
  thin mazes.
- **Bidirectional bucket search**, from both ends until they meet in the middle. Best on irregular
  maps in between.

**Choosing.** The agent counts the walls (the costs are joined into one byte string and counted with
`bytes.count`), looks at how far apart start and goal are, and checks whether the walls form long
runs like a maze does. Few walls → bit-parallel, many walls or maze-like → one-sided, in between →
bidirectional. The thresholds were fitted on 600 varied maps and checked on 600 others.

**No-path shortcuts.** Proving there's no path normally means visiting everything reachable, so
before searching it checks for cheap proofs: an endpoint walled in on all four sides, a full wall
row or column between start and goal (found with `bytes.find` on the byte string), or a goal inside
a small closed pocket.

## How I tested it

- **Correctness** (`tests/test_agent.py`): the public examples, edge cases, every grid up to 2×3 with
  every wall/cost combination and every start/goal pair (214,119 cases), 3,000 random maps compared
  with an independent Dijkstra, and 200×200 maps. Every path is checked with the starter's own
  `validate_path` and `path_cost`.
- **Big campaign**: 100,000 random maps and 4.3 million tiny-grid cases, all optimal
  (`results/differential_campaign.txt`).
- **Timing**: `bench.py` times calls the way the tournament does (median of 5 calls per map,
  summed) over a suite of ~50×50 maps of many kinds: open maps, several kinds of mazes, rooms,
  strips, caves and unreachable maps. For small differences `pbench.py` alternates the agents call
  by call and checks itself against an identical copy of the same agent, so I knew how much of a
  difference was just noise (about ±0.3%).

## Results

168 maps, total ms (Python 3.14, Apple M4 Pro), every answer optimal:

| maze.py | best single search | heap Dijkstra | textbook Dijkstra |
|---|---|---|---|
| **15.6** | 18.1 (bidirectional) | 50.9 | 597 |

That's under 0.1 ms per 50×50 map, and it's the fastest on Python 3.9–3.13 too. (Measured before the
wall-line check was added; the check is a couple of `bytes.find` calls.)

## What I tried

| Approach | Idea | ms | Verdict |
|---|---|---|---|
| `ref_ucs` | textbook Dijkstra through `neighbors()` / `move_cost()` | 610 | baseline |
| `heap_int` | heap Dijkstra on a flattened grid | 51.5 | |
| `heap_first` | + first discovery final | 39.5 | |
| `astar_heap`, `astar_bucket` | A* with a Manhattan heuristic | 60.1 / 34.3 | ✗ heuristic too weak for costs ~3 |
| `dial_first2` | bucket queue + first discovery final | 20.6 | best on mazes |
| `bidir3` | bidirectional bucket search | 18.4 | best single search |
| `bitpar4` | bit-parallel search | 26.3 | best on open maps, bad on mazes |
| `hybrid1` | pick a search by walls estimated from a few rows | 20.9 | ✗ the sample misreads mazes |
| `hybrid2–25` | exact wall count, maze detection, cheaper setup, small speed-ups | 15.6 | |
| **`hybrid26`** | **+ full wall row/column between start and goal → `[]`** | | **submitted** |
| decision trees | choosing the search with a model trained on 800 maps | | ✗ no better than the hand rule |
| threads | two searches in parallel | | ✗ slower (Python's GIL) |

`approaches/` keeps the baselines and the searches the hybrid is built from; the other variants were
steps along the way.

## Files

| File | What it is |
|---|---|
| `maze.py` | **The submission** (generated) |
| `maze_methods_only.py` | Alternative submission that only uses `neighbors()` / `move_cost()` |
| `maze_original.py` | The teacher's starter |
| `assignment.pdf` | The assignment |
| `approaches/` | `submission.py` (hybrid26), the baselines and the searches the hybrid uses; `teammate/` has a teammate's versions |
| `build_submission.py` | Builds a submission from the starter and an approach |
| `tests/test_agent.py` | Correctness suite |
| `bench.py`, `pbench.py` | Timing |
| `calibrate.py` | Timings on 600-map sets, for fitting the thresholds |
| `mapgen.py` | Map generators |
| `common.py` | Shared helpers |
| `results/` | Final timings, calibration data, the correctness campaign |
