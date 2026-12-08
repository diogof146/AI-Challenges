"""Build an approach and give it the weights of an already trained file (same features).

    transplant.py APPROACH TRAINED OUT [WEIGHTS.json]

With WEIGHTS.json (e.g. a run's weights_avg.json) those weights are used instead, with the
trained file's TRAINING_INFO.
"""
import importlib.util
import json
import pprint
import sys

sys.path.insert(0, ".")
from build import build, set_weights  # noqa: E402

approach, trained, out = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("trained", trained)
src = importlib.util.module_from_spec(spec)
spec.loader.exec_module(src)
build(approach, out)
with open(out, encoding="utf-8") as fh:
    text = fh.read()
weights = src.WEIGHTS
if len(sys.argv) > 4:
    with open(sys.argv[4]) as fh:
        weights = json.load(fh)
    assert len(weights) == len(src.WEIGHTS)
text = set_weights(text, weights, pprint.pformat(src.TRAINING_INFO, width=100, sort_dicts=False))
with open(out, "w", encoding="utf-8") as fh:
    fh.write(text)
print(out, "built with the weights of", trained)
