# Training without supervision

All commands run from the Chess folder:

```
cd ~/Documents/Docs/Uni/5thSem/AI/AIProject/Chess
```

## Start

```
.venv/bin/python lab/train.py
```

It builds a fresh agent, trains it from zero weights by playing against itself and prints a line
every 10 minutes. It keeps the Mac awake by itself; keep it plugged in with the lid open (closing
the lid still puts it to sleep, which only pauses the training).

Choose the opponents with `--vs`:

| option | games |
|---|---|
| `--vs self` (default, best so far) | all against itself |
| `--vs stockfish` | half against Stockfish (weakest setting, Elo 1320), half against itself |
| `--vs pool` | half against the agents in `agents/`, half against itself |
| `--vs mix` | a quarter Stockfish, a quarter the pool, half itself |

On the night of 27-28 November the Stockfish mix trained a clearly weaker agent than self-play
(about 200 Elo weaker after 70 minutes, and it fell into more traps), so self-play is the default.

`--stockfish-elo 1500` makes Stockfish stronger (1320 is its minimum). `--hours 8` stops by
itself after 8 hours; without it, it runs until you stop it. Two runs can go at the same time in
two terminals (each uses one core).

## Stop

Press **Ctrl+C** once in its terminal and wait for the `Trained agent: ...` line (a second or two).
It saves what it learned before exiting; pressing Ctrl+C again while it saves does nothing. From
another terminal, `kill <pid>` does the same (the pid is in `ps aux | grep lab/train.py`). The
weights are also saved every 10 minutes, so even closing the terminal or a crash loses at most 10
minutes.

## Resume

```
.venv/bin/python lab/train.py --resume lab/runs/<folder>
```

It goes on with a stopped run in the same folder, with the same settings (any option given again
replaces the old one). The game count, the time, the learning curve and the averaged weights all
continue, and the file still shows the all-zero start, so the teacher sees one run from game 0.
The file as it was before resuming is kept as `ChessRL_before_resume_<games>.py`. To move the
laptop there is no need to stop at all: closing the lid only pauses the run.

## Results

Each run gets a folder `lab/runs/<date>_<opponents>/` with:

- `ChessRL.py`: the trained agent, a complete submission file;
- `train.log`: the 10-minute lines (games, score against random and material players);
- `progress.json`: the learning curve and the results against each opponent.

Useful afterwards:

```
.venv/bin/python lab/compare.py                                  # newest 4 runs against each other
.venv/bin/python play.py lab/runs/<folder>/ChessRL.py            # play it yourself
.venv/bin/python play.py lab/runs/<folder>/ChessRL.py --black    # ... with the black pieces
.venv/bin/python lab/runs/<folder>/ChessRL.py check              # the teacher's check
```
