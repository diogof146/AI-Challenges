import random

class Board(list):
    pass

class TicTacToe:
    def __init__(self, size=3, win_length=3):
        self.size = size
        self.win_length = win_length
        self.board = Board([[" " for _ in range(size)] for _ in range(size)])
        self.board.win_length = win_length

    def display(self):
        for row in self.board:
            print("|".join(row))
            print("-" * (2*self.size - 1))

    def get_valid_moves(self):
        moves = []
        for i in range(self.size):
            for j in range(self.size):
                if self.board[i][j] == " ":
                    moves.append((i, j))
        return moves

    def make_move(self, row, col, player):
        if self.board[row][col] == " ":
            self.board[row][col] = player
            return True
        return False

    def check_winner(self):
        directions = [(1, 0), (0, 1), (1, 1), (1, -1)]  # down, right, diag down-right, diag up-right

        for i in range(self.size):
            for j in range(self.size):
                if self.board[i][j] == " ":
                    continue
                player = self.board[i][j]

                for di, dj in directions:
                    count = 0
                    for k in range(self.win_length):
                        ni, nj = i + di * k, j + dj * k
                        if 0 <= ni < self.size and 0 <= nj < self.size and self.board[ni][nj] == player:
                            count += 1
                        else:
                            break
                    if count == self.win_length:
                        return player

        # Check draw
        if all(self.board[i][j] != " " for i in range(self.size) for j in range(self.size)):
            return "Draw"

        return None


# ==============================================================
# STUDENT AGENT (to be implemented)
# ==============================================================
def student_agent(board, player):
    """
    Receives: board (list of lists), player ('X' or 'O')
    Required symbols to win: board.win_length
    Must return: (row, col) of the chosen move
    Example: (0, 2)
    """
    win_length = board.win_length
    valid_moves = []
    for i in range(len(board)):
        for j in range(len(board)):
            if board[i][j] == " ":
                valid_moves.append((i, j))

    # TODO: Implement your strategy here (e.g., minimax)
    # Currently: random valid move
    return random.choice(valid_moves)


# ==============================================================
# Do not Touch (Tournament runner example)
# ==============================================================
def play_game(agent_x, agent_o, size=5, win_length=3, display=False):
    game = TicTacToe(size=size, win_length=win_length)
    current_player = "X"
    agents = {"X": agent_x, "O": agent_o}

    while True:
        move = agents[current_player](game.board, current_player)
        game.make_move(*move, current_player)
        if display:
            game.display()
            print()
        result = game.check_winner()
        if result:
            return result
        current_player = "O" if current_player == "X" else "X"


if __name__ == "__main__":
    # Student agent vs random agent
    def random_agent(board, player):
        moves = [(i, j) for i in range(len(board)) for j in range(len(board)) if board[i][j] == " "]
        return random.choice(moves)

    result = play_game(student_agent, random_agent, display=True)
    print("Result:", result)
