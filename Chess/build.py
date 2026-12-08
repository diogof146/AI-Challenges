"""Build a complete ChessRL file from an approach.

An approach (approaches/<name>.py) holds only the code of the STUDENT SECTION.
The build puts it between the teacher's banners in ChessRL_original.py, so
every byte outside the student section stays the teacher's, and starts the
GENERATED WEIGHTS block with zero weights of the right length.

    python build.py approaches/q1.py lab/q1/ChessRL.py
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORIGINAL = os.path.join(HERE, "ChessRL_original.py")
BANNER = "# " + "=" * 70
STUDENT = "# STUDENT SECTION - change only the code between these two banners"
HELPERS = "# SUPPLIED HELPERS - do not change (the tournament uses its own identical copy)"
GEN_START = "# >>> GENERATED WEIGHTS"
GEN_END = "# <<< GENERATED WEIGHTS"


def splice(template: str, student_code: str) -> str:
    """Replace the code between the two banners with student_code."""
    i = template.index(STUDENT)
    i = template.index(BANNER, i) + len(BANNER) + 1        # end of the closing line of the first banner
    j = template.index(HELPERS)
    j = template.rindex(BANNER, 0, j)                      # opening line of the second banner
    return template[:i] + "\n\n" + student_code.strip("\n") + "\n\n\n" + template[j:]


def set_weights(text: str, weights: list[float], info: str = "{}") -> str:
    lines = text.split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith(GEN_START))
    end = next(i for i, l in enumerate(lines) if l.startswith(GEN_END))
    block = ["WEIGHTS = [" + ", ".join(repr(float(x)) for x in weights) + "]", "TRAINING_INFO = " + info]
    return "\n".join(lines[:start + 1] + block + lines[end:])


def feature_count(path: str) -> int:
    spec = importlib.util.spec_from_file_location("built_for_count", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import chess
    return len(mod.extract_features(chess.Board()))


def build(approach: str, out: str) -> int:
    with open(ORIGINAL, encoding="utf-8") as fh:
        template = fh.read()
    with open(approach, encoding="utf-8") as fh:
        code = fh.read()
    text = splice(template, code)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text)
    n = feature_count(out)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(set_weights(text, [0.0] * n,
                             "{'games': 0, 'minutes': 0, 'date': None, 'initial_weights': None, "
                             "'hyperparameters': {}, 'curve': [], 'final': None}"))
    return n


def outside_student_section(text: str) -> str:
    """Everything the teacher owns: before the student code, after it, minus the weights block."""
    i = text.index(STUDENT)
    i = text.index(BANNER, i) + len(BANNER) + 1
    j = text.rindex(BANNER, 0, text.index(HELPERS))
    rest = text[:i] + text[j:]
    lines = rest.split("\n")
    start = next(k for k, l in enumerate(lines) if l.startswith(GEN_START))
    end = next(k for k, l in enumerate(lines) if l.startswith(GEN_END))
    return "\n".join(lines[:start + 1] + lines[end:])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("approach")
    ap.add_argument("out")
    args = ap.parse_args()
    n = build(args.approach, args.out)
    with open(ORIGINAL, encoding="utf-8") as fh:
        a = outside_student_section(fh.read())
    with open(args.out, encoding="utf-8") as fh:
        b = outside_student_section(fh.read())
    if a != b:
        sys.exit("build changed code outside the student section")
    print(f"{args.out}: {n} features, teacher's code untouched")


if __name__ == "__main__":
    main()
