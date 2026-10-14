# Tic-tac-toe tournament agent

My agent for the PL5 tournament of the Artificial Intelligence course. The game is generalized
tic-tac-toe: an n×n board where you need k in a row (classic 3×3, or 4×4 and bigger with 4 or more
in a row). Every agent plays every other one twice, once as X and once as O, scoring 3 for a win,
1 for a draw and 0 for a loss, with 10 seconds per move. The tournament calls one function,
`student_agent(board, player)`, which returns the move as `(row, col)`.

The submitted file is `tic_tac_toe.py`: the teacher's starter file with only the student section
filled in. It is generated from `agent.py` by `build_submission.py`, so it is never edited by hand.

## Play against it

```bash
python3 play.py                           # classic 3×3, you are X
python3 play.py --size 7 --k 5            # 7×7, 5 in a row
python3 play.py --size 5 --k 4 --me O     # you play O, the agent opens
python3 play.py --size 6 --k 4 --time 2   # the agent thinks 2 s per move instead of 8
```

Moves are a column letter and a row number (`b3`) or `row col` (`3 2`). Type `?` to ask the agent
for a hint and `q` to quit.

## Running it

```bash
python3 tests/test_engine.py              # correctness tests (~1 min)
python3 build_submission.py               # rebuild tic_tac_toe.py from agent.py and test-play it
python3 build_submission.py --check       # is tic_tac_toe.py up to date with agent.py?
python3 timing_check.py                   # how long the built file takes per move (~10 min)
```

Only the Python standard library is used, and the agent itself needs no imports at all.

## How it plays

**Search.** At its core it is minimax with alpha-beta pruning. It deepens the search one level at
a time until its time runs out (8 of the 10 seconds, to keep a safety margin), remembers positions
it has already evaluated (a transposition table), and tries the most promising moves first so that
pruning cuts more. On small boards it usually searches to the end of the game; on big ones it goes
as deep as the time allows.

**Evaluation.** When the search has to stop, a position is scored by looking at every line of k
cells that can still be completed by one player, with lines that already hold more stones counting
much more. Scores are expected tournament points (win 3, draw 1, loss 0), so the search maximizes
exactly what the tournament rewards.

**Choosing vs. checking.** Testing showed something surprising: thinking longer made the agent
win *less*. A long search proves that most moves lead to a draw, they all look equal, and the agent
stops putting pressure on the opponent. So each move is chosen by a 2-second search, which still
sees which moves create problems for the opponent, and the remaining ~6 seconds go to a deeper
search that only overrules that choice if it actually loses or misses a forced win. That
combination scored better than any single search length.

**Traps and resisting.** Among moves that are equally safe, it prefers the ones where the opponent
has more ways to go wrong. When every move loses against perfect play (for example as O on 6×6
with 4 in a row, which the first player always wins), it plays the move whose loss is hardest to
find.

**3×3** is solved exactly: it never loses, and it steers towards lines where typical opponents
make mistakes.

**Openings on 5×5 with 4 in a row.** Many early moves there lose by force, with refutations
deeper than an 8-second search can see. I found them offline with long searches
(`opening_traps.py`) and the agent never plays them.

**Big boards.** From 6×6 up, a separate search that only looks at forcing moves (fours and open
threes, like in gomoku) finds forced wins quickly and checks that the chosen move does not hand the
opponent one. On 9×9 and bigger the main search also recognizes double threats directly.

**Robustness.** The platform runs only the function, so the whole engine lives inside
`student_agent` and is built on its first call. Every import has a fallback, any exception falls
back to a legal move, and it handles any board size and line length (tested up to 100×100 and 20
in a row). Moves stay under 8.1 seconds even on a heavily loaded machine.

## How I tested it

- **Opponents** (`zoo.py`): random, greedy (win/block), a line-scoring agent, minimax at several
  depths, alpha-beta, Monte Carlo, a rule-based player and a stronger gomoku-style agent.
  `harness.py` plays them against each other in parallel, both colours, and logs every game.
- **Every change was a new version**, compared with the previous best on the same games at the
  real time limit, and kept only if it scored at least as well with no new losses. About forty
  versions, listed below; many ideas were rejected along the way.
- **Audits** (`near_miss.py`): every early move from the logged games was re-searched for much
  longer to check that the agent never walked into a forced loss, even when the opponent didn't
  punish it.
- **Theory** tells what is achievable: classic 3×3, 4×4 and 5×5 with 4 in a row, and 5 in a row up
  to 8×8, are draws with perfect play, while 4 in a row on 6×6 or bigger (and 3 in a row on anything
  bigger than 3×3) is a first-player win. Losing as O there against a competent opponent is
  unavoidable; losing a drawable game is a bug.
- **Rapfi**, one of the strongest gomoku engines, was used as a reference opponent (not included in
  the repository).

## Results (final version, run the way the tournament runs it)

- Likely boards (3×3 to 7×7) against the test opponents: no losses except the unavoidable ones as
  O on 6×6 with 4 in a row.
- Drawable boards against the strong gomoku-style agent and against itself: all draws.
- As X on boards the first player wins: every game won.
- 10×10 to 20×20 against weak and medium agents: 213 of 216 points.
- Limits: as O on 10×10 a strong gomoku-style attacker can sometimes squeeze it, top engines like
  Rapfi win on 9×9 and bigger, and boards around 1000×1000 are too slow.

## Versions

`versions/` keeps the milestones (v1, v5, v9, v14, v16, v21, v22, v26, v32); `agent.py` is v40.
Up to v9 the agent wasn't told the win length and had to work it out during the game; from v10 the
updated starter passes it as `board.win_length`.

| Version | Change | Outcome |
|---|---|---|
| v1 | alpha-beta assuming the smallest possible win length | 592/900, 50 losses |
| v4 | unknown win length handled inside the search (chance nodes over k) | 630/900 |
| v5 | trap phase: among equally safe moves, the one the opponent is likeliest to get wrong | 648/900, as good as the same engine told k |
| v6 | stricter opponent model in the trap phase | rejected, worse |
| v7 | mixed opponent model | kept: 840 → 859/1152 against weak agents |
| v8 | fixed the evaluation: a bad but alive position could score below a proven loss | kept (real bug) |
| v9 | safety hardening (fallback move, cache size cap) | kept, final "blind" version |
| v10 | reads `board.win_length` | kept |
| v11–v13 | 8 s of the 10 s per move, one engine in memory at a time, finer clock checks | kept: slowest move 8.003 s |
| v14 | when every move loses, play the one whose loss is hardest to prove | kept: 7×7/4 as O vs minimax 8–0–24 → 32–0–0 |
| v15 | prefer the move a short search liked, if the long search agrees it's safe | rejected (382 vs 396) |
| v16 | two stages: a 2 s search chooses, the remaining 6 s only check that choice | kept: 234 vs 226/378 at the real time limit |
| v17 | trap scores based on models of shallow searchers | rejected: 6 avoidable losses on 5×5/4 |
| v18 | lock so concurrent calls never share an engine | kept |
| v19 | let the deep search switch to a clearly better move | rejected, never triggered |
| v20–v21 | 3×3 solved exactly, plays the draw-keeping move with the most traps | kept: 668 → 820/1344 on 3×3 |
| v22 | table of opening moves proven to lose on 5×5/4, never played | kept: 0 losses in the setting that lost 2/56 before |
| v23 | 5×5/4 as X opens on the edge instead of the centre | tested (see v30) |
| v24 | double-threat rules on boards from 9×9 | kept |
| v25–v26 | threat-space solver (fours and open threes, 8 moves deep) and a guard against handing one over | kept: 421/432 on big boards |
| v27 | edge opening, bigger caches, more time for the guard | kept: 432/432 on big boards, 333/600 on likely boards |
| v28–v30 | opening-trap table for the edge opening; centre vs edge decided by testing | edge kept: 108 vs 86/144 |
| v31 | the guard never falls back to a move it has shown to lose | kept |
| v32 | the whole engine embedded in `student_agent` (the platform may run only the function) | kept |
| v33 | more proven-losing openings for O on 5×5/4 | kept |
| v34–v35 | big boards: the guard runs first and gets priority over the deep search | kept |
| v36 | threat solver and guard also on 6×6–8×8 (fixed an 8×8 loss to the gomoku-style agent) | kept |
| v36 variants | candidate moves two cells away, quiet-move guard, different evaluation weights | rejected |
| v37 | v36 with less time reserved for re-checks on 6×6–8×8 | kept |
| v37b/d | beam search and deeper threat solver on big boards | rejected: fewer points or more losses |
| v38–v39 | no required imports at all (built-in replacements, work-counting clock) | kept |
| v40 | lines of 17 or more in a row crashed the engine (counter overflow); fixed | **submitted** |

## Files

| File | What it is |
|---|---|
| `tic_tac_toe.py` | The submission (generated, do not edit) |
| `agent.py` | The agent's source code |
| `build_submission.py` | Builds `tic_tac_toe.py` from the starter file and `agent.py`, checks the starter's code is untouched, test-plays the result |
| `tic_tac_toe_original.py` | The teacher's (updated) starter file, untouched |
| `play.py` | Play against the agent in the terminal |
| `tests/test_engine.py` | Correctness tests |
| `ref_engine.py` | A simple independent solver, used by the tests to cross-check the agent |
| `zoo.py` | Test opponents |
| `harness.py` | Runs matches between agents in parallel and logs every game |
| `summarize.py`, `show.py` | Result tables and replays of logged games |
| `near_miss.py` | Audit: did the agent ever move into a forced loss? |
| `opening_traps.py`, `audit_openings.py` | Offline opening analysis (5×5 with 4 in a row) |
| `tactics.py` | Tactical test positions taken from logged games |
| `timing_check.py` | Time per move and memory of the built file |
| `versions/` | Milestone versions of the agent (see the table above) |
| `runs/` | Tactical test positions used by `tactics.py` |
| `tomas_agent.py` | A teammate's agent (added after the submission, for comparison) |
| `assignment.pdf` | The assignment |
