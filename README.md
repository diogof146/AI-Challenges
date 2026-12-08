# AI Challenges
A series of weekly challenges developed as part of the Artificial Intelligence module. Each folder
is one challenge and has its own README with how to run it, how it works and how it was tested.

## Challenges
- [Travelling Salesman Problem](TSP/): local search (2-Opt, 3-Opt, Iterated Local Search) and a
  genetic algorithm for finding short tours
- [Tic Tac Toe](TicTacToe/) (PL5): a tournament agent for tic-tac-toe on any board size and line
  length, built on alpha-beta search
- [Maze Runner](MazeRunner/) (PL6): a tournament agent that finds minimum-cost paths in weighted
  grids, where speed decides the ranking
- [University Timetabling](UniversityCSP/) (PL7): a constraint solver that gives every course a room
  and a start time, and finds the timetable with the fewest teacher and student days and gaps
- [Job Shop](JobShop/) (PL8): a tabu search that orders the operations on each machine to finish all
  the jobs as early as possible, in 2 seconds
- [House Investor](HouseInvestor/) (PL9): a regression model that predicts house values and how
  sure it is of each one, and an investor that buys the listings with the best expected profit
- [Customer Segments](CustomerSegments/) (PL10): a mixture model that finds how many groups of customers
  there are in a table without labels, and who belongs to each one
- [Chess](ChessRL/) (PL11): a chess evaluation whose weights are learned from zero by self-play
  (reinforcement learning)

## Extra
- [Monopoly](Monopoly/): a small simulator to test whether Monopoly is decided by the dice, for an
  extra point offered in class

Only the Python standard library is needed to run the agents, except for House Investor and
Customer Segments (numpy, pandas and scikit-learn) and Chess (chess and numpy).
