"""Random instances in the official pair format (not part of the submission).

    python3 gen.py

Each job visits every machine once in a random order, durations uniform in [1, dmax]. Families
(cases/<family>/): gen_s 3-10 jobs x 3-10 machines with durations up to 30 like workshop6x6,
gen_m 10-15 x 8-12 up to 50, gen_l 15-20 x 10-15 up to 99 like the Taillard cases, gen_tall
20 x 3-5 and gen_wide 3-5 x 15. Fixed seeds, so the files are reproducible.
"""

import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
FAMILIES = {
    "gen_s": (30, (3, 10), (3, 10), 30),
    "gen_m": (30, (10, 15), (8, 12), 50),
    "gen_l": (30, (15, 20), (10, 15), 99),
    "gen_tall": (10, (20, 20), (3, 5), 99),
    "gen_wide": (10, (3, 5), (15, 15), 99),
}


def instance(rng, n, m, dmax):
    rows = []
    for _ in range(n):
        order = list(range(m))
        rng.shuffle(order)
        rows.append(" ".join("%d %d" % (mc, rng.randint(1, dmax)) for mc in order))
    return "%d %d\n" % (n, m) + "\n".join(rows) + "\n"


def main():
    for k, (family, (count, nr, mr, dmax)) in enumerate(sorted(FAMILIES.items())):
        rng = random.Random(1000 + k)
        d = os.path.join(HERE, "cases", family)
        os.makedirs(d, exist_ok=True)
        for i in range(count):
            n, m = rng.randint(*nr), rng.randint(*mr)
            with open(os.path.join(d, "%s_%02d.txt" % (family, i)), "w") as f:
                f.write(instance(rng, n, m, dmax))
        print(family, count)


if __name__ == "__main__":
    main()
