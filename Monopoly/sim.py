"""Small two-player Monopoly simulator (standard US board, no trading, no auctions).

Does the first roll decide the game, and do decisions matter?
Run: python3 sim.py [GAMES] [STRATEGIES] [OUT]   (defaults: 20000, all of them, results.json)
"""
import random
import sys
from multiprocessing import Pool

# (price, rents for 0..5 houses, house cost, group) ; groups: 0-7 colours, 'rr', 'ut'
P = {
    1: (60, (2, 10, 30, 90, 160, 250), 50, 0), 3: (60, (4, 20, 60, 180, 320, 450), 50, 0),
    6: (100, (6, 30, 90, 270, 400, 550), 50, 1), 8: (100, (6, 30, 90, 270, 400, 550), 50, 1),
    9: (120, (8, 40, 100, 300, 450, 600), 50, 1),
    11: (140, (10, 50, 150, 450, 625, 750), 100, 2), 13: (140, (10, 50, 150, 450, 625, 750), 100, 2),
    14: (160, (12, 60, 180, 500, 700, 900), 100, 2),
    16: (180, (14, 70, 200, 550, 750, 950), 100, 3), 18: (180, (14, 70, 200, 550, 750, 950), 100, 3),
    19: (200, (16, 80, 220, 600, 800, 1000), 100, 3),
    21: (220, (18, 90, 250, 700, 875, 1050), 150, 4), 23: (220, (18, 90, 250, 700, 875, 1050), 150, 4),
    24: (240, (20, 100, 300, 750, 925, 1100), 150, 4),
    26: (260, (22, 110, 330, 800, 975, 1150), 150, 5), 27: (260, (22, 110, 330, 800, 975, 1150), 150, 5),
    29: (280, (24, 120, 360, 850, 1025, 1200), 150, 5),
    31: (300, (26, 130, 390, 900, 1100, 1275), 200, 6), 32: (300, (26, 130, 390, 900, 1100, 1275), 200, 6),
    34: (320, (28, 150, 450, 1000, 1200, 1400), 200, 6),
    37: (350, (35, 175, 500, 1100, 1300, 1500), 200, 7), 39: (400, (50, 200, 600, 1400, 1700, 2000), 200, 7),
    5: (200, None, 0, 'rr'), 15: (200, None, 0, 'rr'), 25: (200, None, 0, 'rr'), 35: (200, None, 0, 'rr'),
    12: (150, None, 0, 'ut'), 28: (150, None, 0, 'ut'),
}
GROUPS = {}
for sq, (_, _, _, g) in P.items():
    GROUPS.setdefault(g, []).append(sq)
CHANCE, CHEST = (7, 22, 36), (2, 17, 33)
NAMES = {0: "brown", 1: "light blue", 2: "pink", 3: "orange", 4: "red", 5: "yellow", 6: "green", 7: "dark blue"}


class Strategy:
    """buy: which property groups to buy (None = all); reserve: cash kept back when buying/building;
    build: whether to build houses on complete colour groups."""
    def __init__(self, name, buy=None, reserve=0, build=True, never_buy=False, max_houses=5,
                 smart_jail=False, mortgage_to_build=False):
        self.name, self.buy, self.reserve, self.build, self.never_buy = name, buy, reserve, build, never_buy
        self.max_houses, self.smart_jail, self.mortgage_to_build = max_houses, smart_jail, mortgage_to_build

    def wants(self, sq, cash):
        if self.never_buy:
            return False
        price, _, _, g = P[sq]
        if self.buy is not None and g not in self.buy:
            return False
        return cash - price >= self.reserve


class Game:
    def __init__(self, strategies, rng):
        self.rng, self.st = rng, strategies
        self.cash = [1500, 1500]
        self.pos = [0, 0]
        self.owner, self.houses, self.mort = {}, {sq: 0 for sq in P}, set()
        self.jail = [0, 0]  # turns spent in jail (0 = free)
        self.out = [False, False]
        self.chance = list(range(16)); self.chest = list(range(16))
        rng.shuffle(self.chance); rng.shuffle(self.chest)
        self.first_roll = None

    # ---------- money ----------
    def worth(self, p):
        w = self.cash[p]
        for sq, o in self.owner.items():
            if o == p:
                price, _, hc, _ = P[sq]
                w += (price // 2 if sq in self.mort else price) + self.houses[sq] * hc
        return w

    def pay(self, p, amount, to=None):
        self.cash[p] -= amount
        if to is not None:
            self.cash[to] += amount
        if self.cash[p] < 0:
            self.raise_cash(p)
        if self.cash[p] < 0:  # bankrupt
            if to is not None:
                self.cash[to] += self.cash[p]  # creditor only gets what was there
            self.out[p] = True

    def raise_cash(self, p):
        mine = sorted((sq for sq, o in self.owner.items() if o == p), key=lambda s: -P[s][0])
        while self.cash[p] < 0:  # sell houses evenly, most expensive first
            built = [s for s in mine if self.houses[s] > 0]
            if not built:
                break
            s = max(built, key=lambda s: (self.houses[s], P[s][2]))
            self.houses[s] -= 1
            self.cash[p] += P[s][2] // 2
        for s in mine:  # then mortgage
            if self.cash[p] >= 0:
                break
            if s not in self.mort and self.houses[s] == 0:
                self.mort.add(s)
                self.cash[p] += P[s][0] // 2

    # ---------- rent ----------
    def monopoly(self, p, g):
        return all(self.owner.get(s) == p for s in GROUPS[g])

    def rent(self, sq, dice):
        o = self.owner[sq]
        price, rents, _, g = P[sq]
        if g == 'rr':
            n = sum(1 for s in GROUPS['rr'] if self.owner.get(s) == o and s not in self.mort)
            return 25 * 2 ** (n - 1)
        if g == 'ut':
            n = sum(1 for s in GROUPS['ut'] if self.owner.get(s) == o and s not in self.mort)
            return dice * (10 if n == 2 else 4)
        h = self.houses[sq]
        if h:
            return rents[h]
        return rents[0] * (2 if self.monopoly(o, g) else 1)

    # ---------- turn ----------
    def roll(self):
        a, b = self.rng.randint(1, 6), self.rng.randint(1, 6)
        return a + b, a == b

    def go_to_jail(self, p):
        self.pos[p], self.jail[p] = 10, 1

    def move_to(self, p, sq, dice, collect=True, rent_mult=1):
        if collect and sq < self.pos[p]:
            self.cash[p] += 200
        self.pos[p] = sq
        self.land(p, dice, rent_mult)

    def land(self, p, dice, rent_mult=1):
        sq, other = self.pos[p], 1 - p
        if sq == 30:
            self.go_to_jail(p)
        elif sq == 4:
            self.pay(p, 200)
        elif sq == 38:
            self.pay(p, 100)
        elif sq in CHANCE:
            self.card_chance(p, dice)
        elif sq in CHEST:
            self.card_chest(p)
        elif sq in P:
            o = self.owner.get(sq)
            if o is None:
                if self.st[p].wants(sq, self.cash[p]):
                    self.cash[p] -= P[sq][0]
                    self.owner[sq] = p
            elif o == other and sq not in self.mort:
                r = self.rent(sq, dice)
                if rent_mult == 'ut10':
                    r = dice * 10
                else:
                    r *= rent_mult
                self.pay(p, r, other)

    def repairs(self, p, per_house, per_hotel):
        cost = sum((per_hotel if self.houses[s] == 5 else per_house * self.houses[s])
                   for s, o in self.owner.items() if o == p)
        self.pay(p, cost)

    def card_chance(self, p, dice):
        c = self.chance.pop(0); self.chance.append(c)
        here = self.pos[p]
        if c == 0: self.move_to(p, 0, dice)
        elif c == 1: self.move_to(p, 24, dice)
        elif c == 2: self.move_to(p, 11, dice)
        elif c == 3:
            u = 12 if here < 12 or here >= 28 else 28
            self.move_to(p, u, dice, rent_mult='ut10' if self.owner.get(u) == 1 - p else 1)
        elif c in (4, 5):
            r = next(s for s in (5, 15, 25, 35) if s > here) if here < 35 else 5
            self.move_to(p, r, dice, rent_mult=2)
        elif c == 6: self.cash[p] += 50
        elif c == 7: self.pos[p] = here - 3; self.land(p, dice)
        elif c == 8: self.go_to_jail(p)
        elif c == 9: self.repairs(p, 25, 100)
        elif c == 10: self.pay(p, 15)
        elif c == 11: self.move_to(p, 5, dice)
        elif c == 12: self.move_to(p, 39, dice)
        elif c == 13: self.pay(p, 50, 1 - p)
        elif c == 14: self.cash[p] += 150
        # 15: get out of jail free, ignored

    def card_chest(self, p):
        c = self.chest.pop(0); self.chest.append(c)
        gains = {1: 200, 3: 50, 6: 100, 7: 20, 9: 100, 12: 25, 14: 10, 15: 100}
        if c == 0: self.move_to(p, 0, 0)
        elif c == 2: self.pay(p, 50)
        elif c == 5: self.go_to_jail(p)
        elif c == 8: self.pay(1 - p, 10, p)
        elif c == 10: self.pay(p, 100)
        elif c == 11: self.pay(p, 50)
        elif c == 13: self.repairs(p, 40, 115)
        elif c in gains: self.cash[p] += gains[c]
        # 4: get out of jail free, ignored

    def build(self, p):
        s = self.st[p]
        if not s.build:
            return
        for g in range(8):
            if not self.monopoly(p, g) or any(q in self.mort for q in GROUPS[g]):
                continue
            while True:
                q = min(GROUPS[g], key=lambda q: self.houses[q])
                hc = P[q][2]
                if self.houses[q] >= s.max_houses:
                    break
                if self.cash[p] - hc < s.reserve and s.mortgage_to_build:
                    spare = [x for x, o in self.owner.items() if o == p and x not in self.mort
                             and self.houses[x] == 0 and not (P[x][3] in range(8) and self.monopoly(p, P[x][3]))]
                    if spare:
                        x = min(spare, key=lambda x: P[x][0])
                        self.mort.add(x)
                        self.cash[p] += P[x][0] // 2
                        continue
                if self.cash[p] - hc < s.reserve:
                    break
                self.houses[q] += 1
                self.cash[p] -= hc

    def unmortgage(self, p):
        if self.st[p].mortgage_to_build:
            return
        for q in sorted(self.mort):
            if self.owner.get(q) == p and self.cash[p] - P[q][0] * 0.55 >= self.st[p].reserve + 100:
                self.cash[p] -= int(P[q][0] * 0.55)
                self.mort.discard(q)

    def turn(self, p):
        self.unmortgage(p)
        self.build(p)
        doubles = 0
        while True:
            dice, dbl = self.roll()
            if self.first_roll is None:
                self.first_roll = dice
            if self.jail[p]:
                opp_built = any(self.houses[q] for q, o in self.owner.items() if o == 1 - p)
                if self.st[p].smart_jail and not dbl and not opp_built:
                    self.pay(p, 50)           # early game: pay at once and keep buying
                    if self.out[p]:
                        return
                    self.jail[p] = 0
                elif dbl or self.jail[p] >= 3:
                    if not dbl:
                        self.pay(p, 50)
                        if self.out[p]:
                            return
                    self.jail[p] = 0
                    dbl = False  # leaving jail ends the doubles chain
                else:
                    self.jail[p] += 1         # stay as long as the rules allow
                    return
            elif dbl:
                doubles += 1
                if doubles == 3:
                    self.go_to_jail(p)
                    return
            new = self.pos[p] + dice
            if new >= 40:
                self.cash[p] += 200
            self.pos[p] = new % 40
            self.land(p, dice)
            if self.out[p] or not dbl or self.jail[p]:
                return

    def play(self, max_rounds=1000):
        """Returns (winner or None for a draw, rounds, snapshot of net worth after 1, 10 and 25 rounds)."""
        snaps = {}
        for r in range(1, max_rounds + 1):
            for p in (0, 1):
                self.turn(p)
                if self.out[p]:
                    return 1 - p, r, snaps
            if r in (1, 10, 25):
                snaps[r] = (self.worth(0), self.worth(1))
        return None, max_rounds, snaps


def run(args):
    s0, s1, n, seed = args
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        g = Game((s0, s1), rng)
        w, r, snaps = g.play()
        out.append((w, r, g.first_roll, snaps))
    return out


STRATS = {
    "always buy, build": Strategy("always buy, build"),
    "never buy": Strategy("never buy", never_buy=True),
    "always buy, never build": Strategy("always buy, never build", build=False),
    "always buy, build, keep 300": Strategy("always buy, build, keep 300", reserve=300),
    "buy only orange/red/railroads": Strategy("buy only orange/red/railroads", buy={3, 4, 'rr'}),
    "buy only dark blue/green": Strategy("buy only dark blue/green", buy={6, 7}),
    "build up to 3 houses only": Strategy("build up to 3 houses only", max_houses=3),
    "skip the utilities": Strategy("skip the utilities", buy={0, 1, 2, 3, 4, 5, 6, 7, 'rr'}),
    "smart jail": Strategy("smart jail", smart_jail=True),
    "mortgage to build faster": Strategy("mortgage to build faster", mortgage_to_build=True),
    "mortgage to build + smart jail": Strategy("mortgage to build + smart jail", mortgage_to_build=True,
                                                smart_jail=True),
}


def match(a, b, games, seed, workers=8):
    chunks = [(STRATS[a], STRATS[b], games // workers, seed + i) for i in range(workers)]
    with Pool(workers) as pool:
        res = [x for part in pool.map(run, chunks) for x in part]
    return res


if __name__ == "__main__":
    import json
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    report = {}
    # 1. identical strategies: does moving first / the first roll decide?
    res = match("always buy, build", "always buy, build", games, 1)
    dec = [x for x in res if x[0] is not None]
    by_roll = {}
    for w, r, fr, snaps in dec:
        by_roll.setdefault(fr, []).append(w == 0)
    lead = {}
    for k in (1, 10, 25):
        ok = [((s[k][0] > s[k][1]) == (w == 0)) for w, r, fr, s in dec if k in s and s[k][0] != s[k][1]]
        lead[k] = round(sum(ok) / len(ok), 3) if ok else None
    report["same strategy"] = {
        "games": len(res), "draws": len(res) - len(dec),
        "first player wins": round(sum(w == 0 for w, *_ in dec) / len(dec), 3),
        "median rounds": sorted(r for _, r, _, _ in dec)[len(dec) // 2],
        "first player wins by first roll": {k: [round(sum(v) / len(v), 3), len(v)] for k, v in sorted(by_roll.items())},
        "leader in net worth wins, after round": lead,
    }
    # 2. decisions: each strategy against "always buy, build", half the games moving first
    base = "always buy, build"
    only = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] else None
    for name in STRATS:
        if only and name not in only:
            continue
        if name == base:
            continue
        a = match(name, base, games // 2, 100)
        b = match(base, name, games // 2, 200)
        wins = sum(w == 0 for w, *_ in a) + sum(w == 1 for w, *_ in b)
        draws = sum(w is None for w, *_ in a + b)
        tot = len(a) + len(b)
        report[f"{name} vs {base}"] = {"win": round(wins / tot, 3), "draw": round(draws / tot, 3),
                                       "loss": round((tot - wins - draws) / tot, 3),
                                       "win of decided": round(wins / max(1, tot - draws), 3)}
    print(json.dumps(report, indent=1))
    json.dump(report, open(sys.argv[3] if len(sys.argv) > 3 else "results.json", "w"), indent=1)
