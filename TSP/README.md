# TSP (Traveling Salesman Problem) Solvers

This repository contains a collection of Python scripts exploring different algorithmic approaches to solving the Traveling Salesman Problem (TSP). The goal of this project was to progressively improve execution speed and mathematical efficiency to find the shortest possible route across various city datasets.

We have provided a few different solutions to the Traveling Salesman Problem. They yield different results in terms of path structures and total lengths; some prioritize execution speed, while others focus on deep mathematical optimization.

## The Recommendation

If you are looking for the strongest, most competitive solver in this repository, run **`3optmodified_final.py`**.

This script uses a mathematical approach. It builds an initial outline using Farthest Insertion and then relentlessly optimizes it using an Iterated 3-Opt search coupled with Double-Bridge kicks to escape local minimums. Crucially, it includes a strict **60-second execution timer** (which can be edited), ensuring it never times out on heavy datasets while virtually guaranteeing a highly optimized submission.

Alternatively, if you are interested in evolutionary AI approaches, you can review `genetic_algorithm.py`.

---

## File Overview

### Base Algorithms & Templates
*   **`starting_point.py`**
    The initial, empty template file provided at the start of the project containing only the base `TSPEnvironment` class.
*   **`2opt.py`**
    A raw implementation of the 2-Opt local search algorithm. It successfully untangles basic crossing lines but gets stuck in local minimums easily.
*   **`3opt.py`**
    A heavier implementation utilizing 3-Opt edge-swapping. It achieves significantly lower distances than 2-Opt but scales poorly on larger datasets.
*   **`genetic_algorithm.py`**
    An evolutionary approach to the problem using Tournament Selection, Order Crossover (OX), and Inversion Mutation. It explores the map differently than the mathematical solvers but struggles to maintain structural efficiency compared to 3-Opt.

### The Modifications (Progression & Improvements)
*   **`2optmodified.py`**
    An upgraded 2-Opt solver paired with Iterated Local Search (ILS), utilizing Double-Bridge kicks to escape local minimums and find better global routes.
*   **`3optmodified.py`**
    An initial attempt at improving the 3-Opt logic, incorporating Farthest Insertion for better starting states and Double-Bridge kicks.
*   **`3optmodified_v2.py`**
    A refined version of the modified 3-Opt logic, optimizing the search loops. This version does *not* include the safety timer.
*   **`dynamic_hybrid.py`**
    An adaptive solver designed to change its strategy based on dataset size. It uses heavy 3-Opt for small maps ($N \le 50$) and drops down to fast 2-Opt for larger maps to survive execution timeouts.

### The Final Deliverable
*   **`3optmodified_final.py`**
    The ultimate, competition-ready solver. It perfects the logic of the modified 3-Opt algorithm and wraps the search in a strict timer. You can safely unleash this on massive, unknown datasets—it will continually optimize the route until the timer triggers, guaranteeing a safe, heavily optimized submission.
