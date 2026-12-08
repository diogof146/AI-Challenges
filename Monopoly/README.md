# Is Monopoly a game?

Not one of the weekly challenges. During the chess challenge the teacher said Monopoly isn't a real
game, because the dice decide it from the first roll, and offered an extra point to anyone who could
show otherwise. `sim.py` is a small simulator I wrote to check it, and the results are in the
appendix of the report.

## What it simulates

Two players on the standard US board: buying, rent (double on a complete colour set, railroads and
utilities by how many you own), houses and hotels built evenly, mortgages, jail, Chance and Community
Chest cards (without Get Out of Jail Free), and bankruptcy. There is no trading and no auctions, so a
property nobody buys just stays with the bank. A game that is still going after 1,000 rounds counts as a draw.

A strategy decides what to buy, how much cash to keep back, whether and how far to build, what to
do in jail and whether to mortgage spare properties to pay for houses. The ones tested are in
`STRATS` at the bottom of `sim.py`.

## Running it

```bash
python3 sim.py                                  # 20,000 games per test, every strategy
python3 sim.py 100000                           # what the report used
python3 sim.py 20000 "smart jail" out.json      # only one strategy, results to out.json
```

It needs only the standard library and uses 8 processes. First it plays "always buy, build"
against itself to see whether moving first or the first roll decides the game, then every other
strategy against "always buy, build", each side moving first in half of the games.

## Results

`results.json`, 100,000 games per test:

- Same strategy on both sides: the first player wins 51.7% of the finished games. By first roll it
  goes from 42% (a 4, Income Tax) to 57% (a 5, a railroad). The player ahead in net worth after the
  first round wins 57%, and 13% of the games are still going after 1,000 rounds.
- Against "always buy, build":

| Strategy | Wins | Losses | Draws |
|---|---|---|---|
| Never buy | 0% | 100% | 0% |
| Always buy, never build | 7% | 56% | 37% |
| Buy only orange, red and railroads | 31% | 69% | 0% |
| Buy only green and dark blue | 35% | 65% | 0% |
| Build up to 3 houses only | 40% | 45% | 15% |
| Always buy, build, keep 300 | 42% | 45% | 13% |
| Skip the utilities | 43% | 44% | 13% |
| Smart jail | 45% | 42% | 13% |
| Mortgage to build faster | 49% | 35% | 16% |
| Mortgage to build + smart jail | 50% | 33% | 17% |

"Smart jail" pays out early in the game and stays in as long as it can once the opponent has
houses. With mortgaging spare properties to build sooner, it wins 60% of the finished games. So the
teacher is half right: buying everything is hard to beat, but it isn't the best you can do, and the
first roll doesn't decide much.
