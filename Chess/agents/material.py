"""Plain material count (the teacher's material baseline as a submission)."""
import chess

VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def extract_features(board):
    return [float(sum(v * (len(board.pieces(p, chess.WHITE)) - len(board.pieces(p, chess.BLACK)))
                      for p, v in VALUES.items()))]


WEIGHTS = [0.3]
