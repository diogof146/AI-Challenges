# AI Challenges

https://github.com/user-attachments/assets/54b5afff-8fdf-4105-930f-7531744cfd24

The weekly challenges of the Artificial Intelligence module, from September to December 2026, in my third year at Universidade Portucalense. Each week we got a problem and a starter file with a part left for us to write, and every group's agent was ranked in class: in a tournament for the games, on test cases nobody had seen for the rest. Every challenge had a time limit, so a lot of the work went into making Python fast.

Each folder is one challenge, with its own README: how to run it, how it works, how I tested it, and a table of what I tried, including what didn't work.

## The challenges

- [Travelling Salesman](TSP/): the first challenge. Farthest insertion, then 3-Opt with double-bridge kicks to escape local minima. We tied for first place, but my 3-Opt went over the 8-second limit on the bigger maps. The version I wrote afterwards uses 2-Opt and Or-opt instead, finds the same or shorter tours, and does 75 cities in 0.21 s instead of 37.6 s.
- [Tic Tac Toe](TicTacToe/): tic-tac-toe on any board size and line length, built on alpha-beta search, with a threat search for big boards and losing openings found offline. Thinking longer made it win less (a long search proves that most moves draw, and it stops putting pressure on the opponent), so a 2-second search picks the move and the other 6 seconds only check it.
- [Maze Runner](MazeRunner/): minimum-cost paths in weighted grids. Every correct agent finds equally good paths, so speed decides the ranking. Mine picks one of three searches for each map and is about 40 times faster than a textbook Dijkstra: under 0.1 ms for a 50×50 map, and always optimal.
- [University Timetabling](UniversityCSP/): a room and a start time for every course, with the fewest days and gaps for teachers and students. Branch and bound plus large neighbourhood search; it finds the optimal timetable (checked against OR-Tools) on all 3,253 test instances.
- [Job Shop](JobShop/): orders the operations on every machine so that all the jobs finish as early as possible, in 2 seconds. It's a tabu search, and on the 15×15 Taillard benchmarks it ends 0.83% above the optimum on average.
- [House Investor](HouseInvestor/): predicts house values and how sure it is of each one, then buys the listings with the best expected profit. It made a 12.55% mean return over 200 simulated tournaments, against −0.37% for the starter. Knowing the true values would give 18.8%.
- [Customer Segments](CustomerSegments/): finds how many groups of customers there are in a table without labels, and who belongs to each. A mixture model fitted with EM, with a mean ARI of 0.945 on 400 simulated tables, where the best possible is 0.949.
- [Chess](ChessRL/): a chess evaluation whose weights are learned from zero by self-play. In the class tournament it played 96 games against the other groups: 95 wins, 1 draw and no losses. Against Stockfish it plays at about 2400 on Stockfish's own scale.

## Extra

[Monopoly](Monopoly/) wasn't one of the challenges. During the chess week the teacher said Monopoly isn't a real game, because the dice decide it, and offered an extra point to anyone who could show otherwise. My simulator played 100,000 games per strategy: buying everything is hard to beat, but it isn't the best you can do, and the first roll doesn't decide much.

## Running it

You need Python 3. Most agents only use the standard library; House Investor and Customer Segments need numpy, pandas and scikit-learn, Chess needs chess and numpy, and the TSP plots need matplotlib. Each folder's README has its own commands.

The two games can be played in the terminal:

```bash
git clone https://github.com/diogof146/AI-Challenges.git
cd AI-Challenges/TicTacToe
python3 play.py --size 7 --k 5    # 7×7, five in a row, you are X

cd ../ChessRL
pip install chess numpy
python3 play.py                   # you are White
```

## Author

[Diogo Ferreira](https://diogof146.com)
