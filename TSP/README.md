# Travelling Salesman Problem

My solvers for the TSP challenge of the Artificial Intelligence course. Given any set of n cities
(as (x, y) coordinates), `student_solver(env)` has to return a tour that visits every city once and
comes back to the start, as short as possible. `env.evaluate(tour)` gives its length and `env.plot(tour)` draws
it.

This was the first challenge, and I worked on it by writing one solver, seeing where it fell short
and writing the next one. Every file is a complete, runnable copy of the starter
(`starting_point.py`) with its own `student_solver`, so each step of that progression is kept. The
submitted solver is `3optmodified_final.py`.

## Running it

```bash
python3 3optmodified_final.py      # the final solver
python3 genetic_algorithm.py       # the evolutionary alternative
```

Each file has a `MODE` at the bottom: `"fixed"` runs a fixed set of cities, so results can be
compared between solvers (and with other groups), and anything else runs a random instance. Only the
standard library and matplotlib (for the plot) are used.

## How the final solver works

`3optmodified_final.py` does three things:

1. **Farthest Insertion** for the starting tour: take a start city and the city farthest from it,
   then keep adding the city farthest from the tour at the place where it lengthens the tour the
   least. This gives a decent outline straight away.
2. **3-Opt** to improve it: remove three edges and reconnect the pieces in the best of the possible
   ways, repeated until no move shortens the tour. 3-Opt fixes things that 2-Opt can't (2-Opt only
   removes two edges at a time, which untangles crossings but gets stuck quickly).
3. **Double-Bridge kicks** (Iterated Local Search): once 3-Opt is stuck, cut the best tour into four
   segments, reorder them and run 3-Opt again. A double bridge is a change 3-Opt can't undo in one
   move, so the search really leaves the local minimum. As long as the kicks keep finding shorter
   tours it keeps kicking; when one doesn't, it starts over from the next city.

It does this with every city as the start city and keeps the best tour overall.

3-Opt is slow on big maps (each pass is O(n³)), so the whole search runs on a **60-second timer**
(`TIME_LIMIT`, easy to change). When the time is up it returns the best tour found so far, so it
always gives an answer, and on small maps it simply finishes earlier.

## What I tried

| File | Idea | What I learned |
|---|---|---|
| `starting_point.py` | the empty starter from the teacher (`TSPEnvironment` only) | |
| `2opt.py` | plain 2-Opt local search | fast and removes crossing lines, but stops at the first local minimum |
| `3opt.py` | plain 3-Opt local search | much shorter tours than 2-Opt, but scales badly with the number of cities |
| `genetic_algorithm.py` | evolution: tournament selection, Order Crossover (OX), inversion mutation | a different kind of search: a population of tours instead of improving one |
| `2optmodified.py` | 2-Opt + Iterated Local Search with Double-Bridge kicks | the kicks escape the local minima that stopped plain 2-Opt |
| `3optmodified.py` | 3-Opt + Farthest Insertion start + Double-Bridge kicks | first version of the final idea |
| `3optmodified_v2.py` | the same with faster search loops | no time limit, so it can run for too long on big maps |
| `dynamic_hybrid.py` | 3-Opt up to 50 cities, 2-Opt above that, 55 s safety stop | adapts to the map size to avoid timeouts on big maps |
| **`3optmodified_final.py`** | **v2's logic with a 60 s timer** | **the submitted solver** |
| `oropt_final.py` | the same plan with 2-opt + Or-opt instead of 3-opt, extra kicks until 6 s | written after the tournament: same tours, far faster (see below) |

`TSP_presentation.pptx` is the presentation of the results.

## After the tournament

We tied for first place, but the submitted solver went over the time limit (8 s): its 3-opt restarts
the whole O(n³) scan after every improvement, so with every start city it needs about 5 s on 50
cities and 31 to 44 s on 75. `oropt_final.py` keeps the same plan (farthest insertion from every
start city, local search, double-bridge kicks) but the local search is 2-opt + Or-opt (move a run of
1 to 3 cities elsewhere, possibly reversed), only around each city's 10 nearest neighbours. The time
left after the last start city goes to more kicks on the best tour, up to 6 s.

Mean tour length, 5 random maps per size (the fixed map for 25), 8 s limit:

| Cities | Submitted, time to finish | Submitted, stopped at 8 s | New, all starts done | New, at 6 s |
|---|---|---|---|---|
| 25 | 0.2 s | 434.6 | 0.01 s | 434.6 |
| 50 | 5.1 s | 551.2 | 0.07 s | 551.2 |
| 75 | 37.6 s | 680.2 | 0.21 s | 674.8 |
| 100 | over 8 s | 819.8 | 0.49 s | 801.6 |
| 150 | over 8 s | 986.6 | 1.54 s | 948.8 |
| 200 | over 8 s | 1129.8 | 3.58 s | 1064.2 |

```bash
python3 oropt_final.py
```
