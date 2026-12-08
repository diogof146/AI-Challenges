"""Week 11 Ai CUP

Run from any folder:

    python ChessRL.py train                 # self-play training (default 20 minutes)
    python ChessRL.py train --minutes 5
    python ChessRL.py check                 # self-check before submitting
    python ChessRL.py benchmark --depth 2   # your weights vs random / material agents

Requires Python 3.10+, python-chess and numpy (pip install chess numpy).
Edit only the STUDENT SECTION.
"""
from __future__ import annotations

import argparse
import math
import random
import time
from datetime import datetime

import chess
import numpy as np

# ----------------------------------------------------------------------
# Tournament constants - same rules as the tournament, do not change!!!!!
# ----------------------------------------------------------------------
MAX_PLIES = 80            # a game is stopped after 80 plies (half-moves)
ADJUDICATION_MARGIN = 3   # at the cap, >= 3 material points ahead wins, otherwise draw
TOURNAMENT_DEPTH = 2      # the tournament search looks 2 plies ahead
PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
# PIECE_VALUES is used ONLY for adjudication and the material baseline agent.

# ======================================================================
# STUDENT SECTION - change only the code between these two banners
# (the GENERATED WEIGHTS block below is written by save_weights())
# ======================================================================


# --- Example features (ready to use; Each one returns (White's value) - (Black's value), like the starter features.

CENTRE = (chess.D4, chess.E4, chess.D5, chess.E5) #change this for funny games :)


def bishop_pair(board: chess.Board) -> float:
    """+1 if only White has two or more bishops, -1 if only Black does, else 0."""
    return float((len(board.pieces(chess.BISHOP, chess.WHITE)) >= 2)
                 - (len(board.pieces(chess.BISHOP, chess.BLACK)) >= 2))


def centre_control(board: chess.Board) -> float:
    """Attacks on the four centre squares (d4, e4, d5, e5), divided by 4."""
    white = sum(len(board.attackers(chess.WHITE, sq)) for sq in CENTRE)
    black = sum(len(board.attackers(chess.BLACK, sq)) for sq in CENTRE)
    return (white - black) / 4.0


def _shield(board: chess.Board, color: chess.Color) -> int:
    """Own pawns on the (up to) three squares just in front of the king."""
    king = board.king(color)
    if king is None:
        return 0
    rank = chess.square_rank(king) + (1 if color == chess.WHITE else -1)
    if not 0 <= rank <= 7:
        return 0
    file = chess.square_file(king)
    return sum(1 for f in (file - 1, file, file + 1)
               if 0 <= f <= 7 and board.piece_at(chess.square(f, rank)) == chess.Piece(chess.PAWN, color))


def king_shield(board: chess.Board) -> float:
    """Pawns protecting each king (0 to 3 each)."""
    return float(_shield(board, chess.WHITE) - _shield(board, chess.BLACK))


def _passed(board: chess.Board, color: chess.Color) -> int:
    """Pawns with no enemy pawn ahead of them on the same or an adjacent file."""
    enemy = board.pieces(chess.PAWN, not color)
    count = 0
    for sq in board.pieces(chess.PAWN, color):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        blocked = any(abs(chess.square_file(e) - f) <= 1
                      and (chess.square_rank(e) > r if color == chess.WHITE else chess.square_rank(e) < r)
                      for e in enemy)
        count += not blocked
    return count


def passed_pawns(board: chess.Board) -> float:
    """Passed pawns (a passed pawn can often become a queen)."""
    return float(_passed(board, chess.WHITE) - _passed(board, chess.BLACK))


def extract_features(board: chess.Board) -> list[float]:
    """Describe a position as a list of numbers, always from White's point of view.

    Each feature is (White's value) - (Black's value), so a positive number is
    good for White. The evaluation is V(s) = tanh(w . features(s)).

    You may add features (king safety, pawn structure, centre control,
    piece-square tables, ...). Rules:
      - it is called thousands of times per move in the tournament: keep it FAST for your own sake!
      - it must not modify the board permanently (push/pop or turn-flips must be undone);
      - it must return a list with the SAME length on every call, all finite numbers.
    If you change the number of features, WEIGHTS must be retrained.
    """
    # Starter: 5 material count differences + mobility (legal moves difference / 10)
    feats = [
        len(board.pieces(p, chess.WHITE)) - len(board.pieces(p, chess.BLACK))
        for p in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    ]
    turn = board.turn
    mover = board.pseudo_legal_moves.count()
    board.turn = not turn
    other = board.pseudo_legal_moves.count()
    board.turn = turn  # restore!
    white_minus_black = (mover - other) if turn == chess.WHITE else (other - mover)
    feats.append(white_minus_black / 10.0)

    # --- Examples: uncomment to use (then retrain: WEIGHTS gets longer!!!!) ---------
    # More features give the agent more to see, but also more weights to learn
    feats.append(bishop_pair(board))
    feats.append(centre_control(board))
    feats.append(king_shield(board))
    feats.append(passed_pawns(board))
    return feats


def train(minutes: float = 20, alpha: float = 0.01, lam: float = 0.7,
          epsilon: float = 0.2, seed: int = 0) -> list[float]:
    """Self-play TD(lambda) training. Learns WEIGHTS and saves them into this file.

    Idea (compare with TP_12, tabular Q-learning):
        Q-learning:  Q[s][a] += alpha * (reward + gamma * max Q[s'] - Q[s][a])
        TD(lambda):  w       += alpha * (V(s') - V(s)) * e
    Here gamma = 1, V(s) = tanh(w . phi(s)) instead of a table, and the
    "reward + gamma*max Q[s']" target becomes V(s') (or the game result z at the
    end of the game). Because V is a function of w, we cannot update one table
    cell: we move all weights along the eligibility trace e, which remembers the
    gradient dV/dw of the recent positions (decayed by lambda each move).

    Both sides are played by the same weights (self-play); epsilon makes some
    moves random so the games are diverse.
    You may change anything here: schedule, opponents (e.g. play vs a random
    agent for a while), alpha decay, features, ...
    """
    rng = random.Random(seed)
    env = ChessEnv()
    n_features = len(extract_features(chess.Board()))
    w = np.zeros(n_features)            # training MUST start from all-zero weights
    initial_weights = w.tolist()        # recorded in TRAINING_INFO (the teacher inspects it)
    t0 = time.time()
    next_bench = 120.0  # seconds between benchmarks
    games = 0
    b0 = benchmark(w.tolist(), games=20, depth=1, seed=0)   # the curve starts at games = 0
    curve: list[tuple[int, float, float]] = [(0, b0["vs_random"], b0["vs_material"])]

    print(f"Training for {minutes} min: alpha={alpha} lam={lam} epsilon={epsilon} seed={seed}")
    while time.time() - t0 < minutes * 60:
        board, _ = env.reset()
        phi = np.array(extract_features(board), dtype=float)
        v = math.tanh(float(w @ phi))
        e = np.zeros(n_features)
        while True:
            move = choose_move(board, w, epsilon, rng, depth=1)
            board, z, terminated, truncated, _ = env.step(move)
            e = lam * e + (1.0 - v * v) * phi  # trace: decayed sum of dV/dw = (1-v^2)*phi

            if terminated or truncated:
                # The game is over: the "next value" is the true result z
                # (+1 White wins, -1 Black wins, 0 draw; adjudicated at the ply cap).
                w += alpha * (z - v) * e
                break

            phi = np.array(extract_features(board), dtype=float)
            v_next = math.tanh(float(w @ phi))
            w += alpha * (v_next - v) * e
            v = v_next
        games += 1

        if time.time() - t0 >= next_bench:
            b = benchmark(w.tolist(), games=20, depth=1, seed=games)
            curve.append((games, b["vs_random"], b["vs_material"]))
            print(f"  t={(time.time() - t0) / 60:5.1f} min  games={games:5d}  "
                  f"vs_random={b['vs_random']:.0f}%  vs_material={b['vs_material']:.0f}%")
            next_bench += 120.0

    elapsed = (time.time() - t0) / 60
    final = benchmark(w.tolist(), games=40, depth=1, seed=12345)
    print(f"Done: {games} games in {elapsed:.1f} min. weights = {np.round(w, 3).tolist()}")
    print(f"Final benchmark (depth 1): vs_random={final['vs_random']:.0f}%  "
          f"vs_material={final['vs_material']:.0f}%")
    if not np.any(w):
        print("WARNING: the weights did not change (all zero). "
              "Did you solve the two TODO weight updates in train()?")
    info = {
        "games": games,
        "minutes": round(elapsed, 2),
        "date": datetime.now().isoformat(timespec="seconds"),
        "initial_weights": initial_weights,
        "hyperparameters": {"alpha": alpha, "lam": lam, "epsilon": epsilon, "seed": seed},
        "curve": curve,
        "final": final,
    }
    save_weights(w.tolist(), info)
    print("Weights saved into", __file__)
    return w.tolist()


# ======================================================================
# SUPPLIED HELPERS - do not change (the tournament uses its own identical copy)
# ======================================================================


def _material(board: chess.Board) -> int:
    """White-minus-Black material with the standard piece values."""
    return sum(
        v * (len(board.pieces(p, chess.WHITE)) - len(board.pieces(p, chess.BLACK)))
        for p, v in PIECE_VALUES.items()
    )


def _natural_result(board: chess.Board) -> float | None:
    """Result (White's view) if the game really ended on the board, else None."""
    if board.is_checkmate():
        return -1.0 if board.turn == chess.WHITE else 1.0
    if (board.is_stalemate() or board.is_insufficient_material()
            or board.is_fifty_moves() or board.is_repetition(3)):
        return 0.0
    return None


def game_result(board: chess.Board, plies: int) -> float | None:
    """Tournament scoring from White's point of view, or None if the game goes on.

    Checkmate = +1 / -1. Stalemate, insufficient material, fifty-move rule and
    threefold repetition = 0. When `plies >= MAX_PLIES` the game is adjudicated
    by standard material: ADJUDICATION_MARGIN or more points ahead wins, else draw.
    """
    z = _natural_result(board)
    if z is not None:
        return z
    if plies >= MAX_PLIES:
        m = _material(board)
        if abs(m) < ADJUDICATION_MARGIN:
            return 0.0
        return 1.0 if m > 0 else -1.0
    return None


class ChessEnv:
    """Gymnasium-style chess environment (no gymnasium dependency).

    reset(seed=None) -> (board, info)
    step(move) -> (board, reward, terminated, truncated, info)
    The reward is 0 until the game ends, then game_result (White's view).
    terminated = real game end; truncated = ply cap reached (reward = adjudication).
    """

    def __init__(self) -> None:
        self.board = chess.Board()
        self.plies = 0

    def reset(self, seed: int | None = None):
        self.board = chess.Board()
        self.plies = 0
        return self.board, {"plies": 0}

    def step(self, move: chess.Move):
        self.board.push(move)
        self.plies += 1
        z = game_result(self.board, self.plies)
        terminated = _natural_result(self.board) is not None
        truncated = (not terminated) and z is not None
        reward = 0.0 if z is None else z
        return self.board, reward, terminated, truncated, {"plies": self.plies}


def value(board: chess.Board, weights) -> float:
    """V(s) = tanh(w . features(s)) for White; +1 / -1 if the side to move is mated."""
    if board.is_checkmate():
        return -1.0 if board.turn == chess.WHITE else 1.0
    return math.tanh(float(np.dot(weights, extract_features(board))))


def _search(board: chess.Board, evaluate, depth: int, rng: random.Random, plies: int | None):
    """Negamax alpha-beta over `evaluate(board)` (White's view in [-1, 1])."""
    if plies is None:
        plies = len(board.move_stack)

    def negamax(depth, alpha, beta, color, ply):
        z = game_result(board, ply)
        if z is not None:
            return color * z * 1000.0  # mate / adjudicated win = +-1000, draw = 0
        if depth == 0:
            return color * evaluate(board)
        best = -1e9
        for m in sorted(board.legal_moves, key=lambda m: not board.is_capture(m)):  # captures first
            board.push(m)
            v = -negamax(depth - 1, -beta, -alpha, -color, ply + 1)
            board.pop()
            if v > best:
                best = v
            if v > alpha:
                alpha = v
            if alpha >= beta:
                break
        return best

    color = 1 if board.turn == chess.WHITE else -1
    best_moves, best_v = [], -1e9
    for m in list(board.legal_moves):
        board.push(m)
        v = -negamax(depth - 1, -1e9, 1e9, -color, plies + 1)
        board.pop()
        if v > best_v + 1e-9:
            best_moves, best_v = [m], v
        elif abs(v - best_v) <= 1e-9:
            best_moves.append(m)
    return rng.choice(best_moves)


def search_move(board: chess.Board, weights, depth: int, rng: random.Random,
                plies: int | None = None) -> chess.Move:
    """The tournament search: negamax alpha-beta of the given depth over value().

    Captures are searched first; mate scores are +-1000; terminal detection uses
    game_result with the current ply count (default: len(board.move_stack)), so
    adjudication at MAX_PLIES is consistent. Ties are broken randomly with `rng`.
    """
    return _search(board, lambda b: value(b, weights), depth, rng, plies)


def choose_move(board: chess.Board, weights, epsilon: float, rng: random.Random,
                depth: int = 1) -> chess.Move:
    """Epsilon-greedy move for training: random with probability epsilon, else search."""
    if epsilon and rng.random() < epsilon:
        return rng.choice(list(board.legal_moves))
    return search_move(board, weights, depth, rng)


def material_eval(board: chess.Board) -> float:
    """Baseline evaluation in [-1, 1]: tanh(0.3 * material), independent of extract_features."""
    return math.tanh(0.3 * _material(board))


def material_agent(board: chess.Board, rng: random.Random, depth: int = 1) -> chess.Move:
    """Baseline opponent: the same search with the plain material evaluation."""
    return _search(board, material_eval, depth, rng, None)


def random_agent(board: chess.Board, rng: random.Random, depth: int = 1) -> chess.Move:
    return rng.choice(list(board.legal_moves))


def play_game(white, black, rng: random.Random, depth: int = 1) -> float:
    """Play one game; white/black are agents `agent(board, rng, depth) -> move`.

    Returns the tournament result from White's point of view (+1, 0, -1).
    """
    env = ChessEnv()
    board, _ = env.reset()
    while True:
        agent = white if board.turn == chess.WHITE else black
        board, z, terminated, truncated, _ = env.step(agent(board, rng, depth))
        if terminated or truncated:
            return z


def _weights_agent(weights):
    return lambda board, rng, depth: search_move(board, weights, depth, rng)


def benchmark(weights, games: int = 40, depth: int = 1, seed: int = 0) -> dict:
    """Score % of `weights` against random and material agents, both colours.

    score = (wins + draws / 2) / games * 100. `games` is per opponent.
    """
    rng = random.Random(seed)
    me = _weights_agent(weights)
    out = {}
    for name, opp in (("vs_random", random_agent), ("vs_material", material_agent)):
        pts = 0.0
        for g in range(games):
            if g % 2 == 0:
                z = play_game(me, opp, rng, depth)       # I am White
            else:
                z = -play_game(opp, me, rng, depth)      # I am Black
            pts += (z + 1) / 2
        out[name] = round(100.0 * pts / games, 1)
    return out


#Here lies the black magic. Do not touch, next-level code 😎
def save_weights(weights, info: dict) -> None:
    import pprint

    bad = [i for i, x in enumerate(weights) if not math.isfinite(float(x))]
    if bad:
        raise ValueError(
            f"save_weights: refusing to save non-finite weights (NaN/inf at index {bad[:5]}). "
            "Training diverged: lower alpha or rescale the features. The file was NOT modified.")
    with open(__file__, "rb") as fh:
        text = fh.read().decode("utf-8")
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.split(nl)
    start = next(i for i, l in enumerate(lines) if l.startswith(GEN_START))
    end = next(i for i, l in enumerate(lines) if l.startswith(GEN_END))
    block = ["WEIGHTS = [" + ", ".join(repr(float(x)) for x in weights) + "]",
             "TRAINING_INFO = " + pprint.pformat(info, width=100, sort_dicts=False)]
    new = lines[:start + 1] + nl.join(block).split(nl) + lines[end:]
    with open(__file__, "wb") as fh:
        fh.write(nl.join(new).encode("utf-8"))


GEN_START = "# >>> GENERATED WEIGHTS"
GEN_END = "# <<< GENERATED WEIGHTS"

# Forbidden in your file (the tournament checks the very same list; see README_ALUNOS.md).
FORBIDDEN_ROOTS = {"subprocess", "socket", "multiprocessing", "ctypes", "requests", "urllib", "http",
                   "ftplib", "smtplib", "telnetlib", "pty", "stockfish", "importlib", "asyncio.subprocess",
                   "gc", "builtins", "inspect"}
FORBIDDEN_PREFIXES = ("chess.engine", "chess.syzygy", "chess.polyglot")
FORBIDDEN_OS = {"system", "popen", "fork", "forkpty", "kill", "startfile", "execv", "execve", "execl",
                "execlp", "execvp", "spawnl", "spawnv", "spawnlp", "spawnvp", "posix_spawn"}
FORBIDDEN_SYS = {"modules", "_getframe", "settrace", "setprofile"}   # sys.<name>
FORBIDDEN_NAMES = {"__import__", "__builtins__"}


def _forbidden_uses(tree) -> list[str]:
    """Forbidden imports / calls found in a parsed file (an ast tree), sorted."""
    import ast

    bad = set()
    aliases = {}                       # "import sys as s" -> s means sys
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]

    def check_name(name):
        if name and (any(name == r or name.startswith(r + ".") for r in FORBIDDEN_ROOTS)
                     or name.startswith(FORBIDDEN_PREFIXES)):
            bad.add(name)

    def os_bad(name):
        return name in FORBIDDEN_OS or name.startswith(("exec", "spawn"))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                check_name(a.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            check_name(mod)
            for a in node.names:
                check_name(f"{mod}.{a.name}" if mod else a.name)
                if mod == "os" and os_bad(a.name):
                    bad.add(f"os.{a.name}")
                if mod == "sys" and a.name in FORBIDDEN_SYS:
                    bad.add(f"sys.{a.name}")
                if mod == "chess" and a.name == "engine":
                    bad.add("chess.engine")
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            owner = aliases.get(node.value.id, node.value.id)
            if owner == "os" and os_bad(node.attr):
                bad.add(f"os.{node.attr}")
            if owner == "sys" and node.attr in FORBIDDEN_SYS:
                bad.add(f"sys.{node.attr}")
            if owner == "chess" and node.attr == "engine":
                bad.add("chess.engine")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            bad.add(node.id)
    return sorted(bad)


def self_check() -> bool:
    """Pre-submission checks. Prints a PASS/FAIL report and returns True if all pass."""
    import ast

    ok = True

    def report(name, passed, detail=""):
        nonlocal ok
        ok = ok and passed
        print(f"[{'PASS' if passed else 'FAIL'}] {name} {detail}".rstrip())

    n = len(extract_features(chess.Board()))
    report("WEIGHTS length matches features", len(WEIGHTS) == n,
           f"(weights={len(WEIGHTS)}, features={n})")
    rng = random.Random(1)
    good, positions = True, []
    for _ in range(50):
        b = chess.Board()
        for _ in range(rng.randint(0, 60)):
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
        before = b.fen()
        f = extract_features(b)
        if (len(f) != n or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in f)
                or b.fen() != before):
            good = False
        if not b.is_game_over() and len(b.move_stack) >= 10:
            positions.append(b)
    report("features finite, same length, board untouched (50 positions)", good)
    if not np.any(WEIGHTS):
        print("[WARN] WEIGHTS are all zero: run `python ChessRL.py train` first")

    sample = positions[:5]
    if sample:
        # The tournament limit is on the CPU time spent in extract_features per move
        # (2.0 s, or 8 s wall): measure exactly that over a depth-2 search.
        def feature_cpu(b):
            spent = 0.0

            def timed_value(bd):
                nonlocal spent
                if bd.is_checkmate():
                    return -1.0 if bd.turn == chess.WHITE else 1.0
                t0 = time.process_time()
                f = extract_features(bd)
                spent += time.process_time() - t0
                return math.tanh(float(np.dot(WEIGHTS, f)))

            _search(b.copy(), timed_value, TOURNAMENT_DEPTH, random.Random(2), None)
            return spent

        costs = [feature_cpu(b) for b in sample]
        avg, worst = sum(costs) / len(costs), max(costs)
        report("feature CPU per depth-2 move < 1.0 s (tournament limit 2.0 s)", worst < 1.0,
               f"(avg {avg:.3f} s, worst {worst:.3f} s)")
        if worst > 0.5:
            print("[WARN] above 0.5 s per move: simplify extract_features; more than 2.0 s CPU "
                  "(or 8 s wall) in one move loses the game")

    if np.any(WEIGHTS):
        # Training must start from all-zero weights; TRAINING_INFO is inspected by the teacher.
        try:
            info = TRAINING_INFO
            init, curve = info.get("initial_weights"), info.get("curve")
            from_zero = (isinstance(init, list) and len(init) == len(WEIGHTS) and not any(init)
                         and bool(info.get("games")) and bool(curve) and curve[0][0] == 0)
        except Exception:
            from_zero = False
        report("TRAINING_INFO shows training from all-zero weights (initial_weights, curve from games 0)",
               from_zero, "" if from_zero else "(hand-set or warm-started weights are disqualified)")

    with open(__file__, encoding="utf-8") as fh:
        bad = _forbidden_uses(ast.parse(fh.read()))
    report("no forbidden imports", not bad, f"({sorted(set(bad))})" if bad else "")
    print("OVERALL:", "PASS" if ok else "FAIL")
    return ok


# ======================================================================
# GENERATED WEIGHTS - written by save_weights(); the tournament imports
# only extract_features and WEIGHTS from this file.
# ======================================================================
# >>> GENERATED WEIGHTS — written by save_weights(), do not edit by hand
WEIGHTS = [-0.032890544860325166, 0.15519081796605005, 0.17854305906732354, 0.3906227731573998, 0.43240393649080305, 0.03331394024188564, -0.052462235237681294, -0.00974204055193416, -0.007095979008043659, -0.04072831344648699]
TRAINING_INFO = {'games': 101871,
 'minutes': 120.04,
 'date': '2026-11-28T01:02:25',
 'initial_weights': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
 'hyperparameters': {'alpha': 0.01, 'lam': 0.7, 'epsilon': 0.2, 'seed': 0},
 'curve': [(0, 75.0, 0.0),
           (1764, 100.0, 32.5),
           (3307, 90.0, 42.5),
           (4771, 100.0, 40.0),
           (6117, 90.0, 20.0),
           (7433, 92.5, 55.0),
           (8776, 100.0, 30.0),
           (10125, 100.0, 57.5),
           (11050, 100.0, 20.0),
           (12558, 95.0, 75.0),
           (14365, 100.0, 47.5),
           (16175, 100.0, 65.0),
           (17835, 100.0, 17.5),
           (19582, 100.0, 30.0),
           (21372, 100.0, 62.5),
           (23234, 97.5, 25.0),
           (24936, 97.5, 47.5),
           (26540, 100.0, 12.5),
           (28176, 100.0, 77.5),
           (29862, 100.0, 42.5),
           (31457, 92.5, 55.0),
           (33003, 100.0, 32.5),
           (34652, 95.0, 15.0),
           (36285, 100.0, 30.0),
           (37870, 97.5, 25.0),
           (39440, 100.0, 22.5),
           (40915, 95.0, 62.5),
           (42414, 100.0, 15.0),
           (44034, 95.0, 52.5),
           (45698, 97.5, 35.0),
           (47405, 100.0, 10.0),
           (49203, 100.0, 22.5),
           (51026, 100.0, 32.5),
           (52803, 97.5, 35.0),
           (54585, 100.0, 25.0),
           (56434, 100.0, 27.5),
           (58213, 97.5, 17.5),
           (59988, 100.0, 17.5),
           (61815, 100.0, 35.0),
           (63615, 97.5, 42.5),
           (65413, 100.0, 35.0),
           (67190, 100.0, 17.5),
           (68996, 95.0, 10.0),
           (70826, 80.0, 67.5),
           (72619, 95.0, 72.5),
           (74464, 97.5, 67.5),
           (76251, 95.0, 60.0),
           (78099, 90.0, 52.5),
           (79923, 100.0, 47.5),
           (81751, 100.0, 65.0),
           (83624, 100.0, 27.5),
           (85446, 100.0, 37.5),
           (87284, 87.5, 32.5),
           (89164, 92.5, 67.5),
           (91009, 100.0, 5.0),
           (92793, 95.0, 52.5),
           (94600, 100.0, 60.0),
           (96460, 92.5, 50.0),
           (98260, 87.5, 32.5),
           (100046, 100.0, 52.5),
           (101871, 100.0, 17.5)],
 'final': {'vs_random': 98.8, 'vs_material': 16.2}}
# <<< GENERATED WEIGHTS


def main() -> None:
    ap = argparse.ArgumentParser(description="PL11 ChessRL")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--minutes", type=float, default=20)
    sub.add_parser("check")
    p = sub.add_parser("benchmark")
    p.add_argument("--depth", type=int, default=TOURNAMENT_DEPTH)
    args = ap.parse_args()
    if args.cmd == "train":
        train(minutes=args.minutes)
    elif args.cmd == "check":
        raise SystemExit(0 if self_check() else 1)
    else:
        t0 = time.time()
        res = benchmark(WEIGHTS, games=10, depth=args.depth, seed=1)
        dt = time.time() - t0
        print(f"depth {args.depth}: {res}  ({dt / 20:.1f} s per game, 20 games)")


if __name__ == "__main__":
    main()
