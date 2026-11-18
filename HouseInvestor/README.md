# House Investor (PL9)

My agent for the PL9 challenge of the Artificial Intelligence course. The data is the California
housing census: 8 numbers per block (income, house age, rooms, bedrooms, population, occupancy,
latitude, longitude) and the median house value. There are three functions to write:
`train_model(X_train, y_train)` learns from the 13,753 public blocks, `predict_values(model, X)`
predicts the value of blocks it has never seen, and `choose_houses(predicted_values,
asking_prices, budget)` decides which listings of a market to buy. A market has 400 listings, each
with an asking price of `value × exp(N(0.03, 0.10))` rounded to 100 USD: on average 3% above the
value, sometimes well below it. You pay the asking price and gain the true value.

The ranking is: (1) number of valid runs out of 60 (20 markets × budgets of 1, 3 and 10 million),
(2) the mean ROI, `100 × profit / budget`, (3) the MAE of the predictions on the private blocks.
The limits are 120 s for training and 30 s each for all predictions and all choices, and only
numpy, pandas and scikit-learn regressors are allowed.

The submitted file is `AI_2026_G07_51084_51529_51258_W09.py`, a copy of `HouseAI.py`: the
teacher's starter with only the STUDENT SECTION filled in. It is generated from
`approaches/investor2.py` by `build_submission.py`, which checks that everything outside the
student section is unchanged and that each of the three functions also works when it is taken out
of the file on its own.

## Running it

```bash
python HouseAI.py --seed 7                                # the teacher's local evaluation
python build_submission.py                                # rebuild HouseAI.py and verify it
python build_submission.py --no-memory                    # the same agent without the memory
python tests/test_agent.py HouseAI.py                     # safety suite (~1 min)
python bench.py investor2 investor2+memory=0 ratio starter   # 200 tournaments each, paired
python bench.py HouseAI.py --official 5                   # the local evaluation for seeds 1..5
```

## How it works

The starter buys every listing whose prediction is above the asking price. That loses money even
with a good model, because of how those listings are selected: the ones that look like the best
bargains are mostly the ones where the model is too optimistic. So the agent needs two numbers for
every block, its value and how sure it is of that value, and then it weighs its own prediction
against the asking price, which is a second measurement of the same value.

**The features.** The 8 columns become 60 features. The ones that matter most are the values of
the nearest training blocks: houses cost about the same as the houses around them. Neighbours are
searched on the map, on the map plus income, and on the map plus income and age (means over 3 to
40 neighbours, spread, nearest one, distance-weighted mean, and the same after removing what
income explains). For a training row its own value is left out. Then two small regressions are
fitted around every block, on its 40 and on its 150 nearest training blocks, weighted by distance:
they say what the value should be here given how income, age, rooms and occupancy change the value
in this area. The rest are ratios (bedrooms per room, income per person), rotated coordinates and
the distance to the five big cities.

**The value.** Two models predict the logarithm of the value (errors and the markup are both
proportional): gradient boosting (`HistGradientBoostingRegressor`, 800 trees) and a support vector
machine (`SVR` with an RBF kernel, on the features mapped to a normal distribution). On these
features they are equally good and make partly different errors. Five copies of each are trained,
each without one fifth of the rows, and the rows a copy did not see show how wrong it is on new
blocks. The mix of the two is fitted on those rows (about half and half). The validation MAE goes
from 29,548 USD (gradient boosting on the raw columns) to 23,055 with the neighbour features and
one model, and to 22,436 with the local regressions and the mix.

**How sure it is.** A third model (gradient boosting with gamma loss, 400 trees of 12 leaves)
learns the size of the error on unseen rows from the same features, the prediction and the
distance between the two models: 4% for a block in the middle of similar ones, over 20% for
isolated or unusual blocks. Its estimate times 1.25 is the scale of the Student-t used below. For
that Student-t an average error times 1.33 would be the standard deviation, but the third model
learns from the errors of single copies, and the mix of all of them is a bit more accurate. This
matters more than the prediction itself: with the same predictions and one average confidence for
every block, the ROI drops from 10.2% to 6.6% (first version of the agent, without memory).

**From `predict_values` to `choose_houses`.** The evaluator only passes one number per listing
between the two functions, so the confidence travels inside the prediction, twice. The prediction
is rounded to 100 USD and its last two digits are a code for the confidence (49 steps, with the
parity of the hundreds as a mark that the number was written this way). No two blocks of a call
get the same whole number, so the number also identifies the block. The nine decimals repeat this
more finely: confidence (3 digits), a number made from the features of the block (5 digits) and a
check digit. `choose_houses` reads the decimals if they are there, the dollars if not, and uses an
average confidence for numbers that are not marked at all. The MAE changes by about one dollar.

**The expected value of a listing.** On a grid of 480 possible values: a Student-t (6 degrees of
freedom, heavier tails than a normal) around the prediction with the scale of that block, times a
normal with standard deviation 0.10 around `log(asking) - 0.03`. No block in the data is worth
500,000 USD or more, so the grid stops there. The census writes 500,001 for every block above that,
so if asking prices above 500,000 show up often (in more than 2% of the listings, against about one
in 120 here), the part above the grid counts as 500,001 instead. The mean of this distribution is
what the listing is expected to be worth. For a block the model knows well, the asking price
barely moves it. For a block it is unsure about, the asking price decides almost everything and
the listing is never a bargain.

**Memory.** The private set has 5,895 blocks and 20 markets take 8,000 listings from it, so about
44% of the listings are blocks that were already on sale in an earlier market, with a different
asking price. Every earlier price is one more measurement of the same value, and two prices are
already more precise than the model. The agent keeps the prices of every block it has seen (in the
module, between calls) and multiplies them into the distribution. A block that returns at a price
that cannot be the same block is dropped from the memory. This is a switch (`"memory"`), and
`build_submission.py --no-memory` builds the file without it.

**What to buy.** The profit expected from a listing is its expected value minus the asking price.
Prices are multiples of 100 USD, so the best set under the budget is an exact knapsack by dynamic
programming over the budget in units of 100 USD. With 10 million the 300 best listings by profit
per dollar are enough.

**Safety.** The number of valid runs comes first in the ranking. `train_model` first fits a plain
model on the raw columns, and that is the object it returns: everything else hangs on it as an
attribute, and if any step fails the plain model answers. `choose_houses` falls back to a simple
rule (clear bargains first) on any error, and before returning it removes positions that are
repeated, out of range or without a usable price, and drops listings until the cost fits the
budget. If the support vector machine fails, gradient boosting answers alone. All fits use one
thread: on data this small, more threads made them several times slower.

**Slow computers.** Training takes 27 s on my PC and the limit is 120 s on another one. The
boosting models grow 200 trees at a time and stop when the next round would pass 60 s. The support
vector machine then gets what is left up to 85 s: if that is not enough for all the rows it is
trained on a share of them (its time grows about as fast as the rows), and below 3,000 rows it is
skipped. Its predictions are computed with numpy instead of scikit-learn's `predict`: the RBF
kernel as a matrix product gives the same numbers 2 to 9 times faster (checked against `predict`
on a few rows every time). The 30 s limit is for all predictions together, so `predict_values`
adds up the time of its calls: if they pass 18 s it stops using the support vector machine, and
after 24 s it answers with the plain model. That only matters if the predictions come in many
calls on a slow computer.

## How I tested it

- **Benchmark** (`bench.py`): 5-fold over the public data through the real three functions, so
  every block has a prediction from a model that never saw it. Then 200 tournaments: 5,895 of
  those blocks are drawn as the private set and 20 markets × 3 budgets are played with the
  teacher's own `make_market`, `check_portfolio` and `portfolio_result`, in a fresh copy of the
  agent. Approaches are compared on the same tournaments (paired), which shows differences of
  0.02 points of ROI. One tournament alone varies by ±0.45.
- **Safety suite** (`tests/test_agent.py`): a fresh interpreter trains on the full data like the
  evaluator, then calls `choose_houses` with budgets of 0, negative, NaN and infinite, markets of
  0 to 5,895 listings, NaN, infinite, zero and negative values and prices, prices with cents,
  predictions without their decimals, lists, lengths that do not match, the same block twice in
  a market, blocks that come back at impossible prices and a market with blocks the census
  capped. Every answer goes through `check_portfolio` and the inputs must stay unchanged.
  `predict_values` gets missing, infinite and absurd features, one row, no rows and reordered
  columns, and is also called market by market (20 calls of 400 rows); `train_model` gets 30 rows.
  The knapsack is compared with all subsets on 400 small cases, the decimals with what was packed,
  the dollar code with its 49 steps, the expected value with an integration on a grid 400 times
  finer (with and without the cap at 500,001), and the support vector machine computed with numpy
  with scikit-learn's own `predict`.
- **Other versions**: the suite passes on Python 3.10, 3.11, 3.12, 3.13 and 3.14 with
  scikit-learn 1.0.2, 1.2.2, 1.6.1 and 1.9.1. Before 1.3 there is no gamma loss, and the error
  model is fitted on the logarithm of the error instead.
- **Slow computers**: training takes 27 s on my PC, predicting 5,895 blocks 1.7 s and the 60 calls
  to `choose_houses` under 1 s; predicting market by market (20 calls of 400 blocks) takes 4 s.
  With a clock that runs faster inside the agent, so that every guard sees a slower computer,
  training stays between 55 and 68 s up to 12 times slower, and predicting 5,895 blocks under 7 s:

  | Speed of the PC | mine | 3× slower | 4× | 5× | 6× | 8× | 12× |
  |---|---|---|---|---|---|---|---|
  | trees | 800 | 800 | 600 | 600 | 400 | 200 | 200 |
  | rows for the SVR | all | 75% | 54% | 33% | 37% | 32% | none |
  | mean ROI | 12.55% | 12.55% | 12.53% | 12.47% | 12.52% | 12.37% | 12.37% |

  (The ROI is from the benchmark with those settings forced. In its smaller training folds the
  shares at 5× and 8× are under 3,000 rows, so those columns were played without the SVR.)
- **Lost decimals**: if the predictions reach `choose_houses` rounded to cents or to whole dollars,
  in a process that never saw the model, the ROI is 12.54% against 12.55% (and 12.07% if the
  blocks are predicted in five separate calls, where whole numbers can repeat). Before the
  confidence was also written into the dollars it fell to 6.6%.

## Results

200 tournaments, 12,000 of 12,000 runs valid for every approach:

| Approach | 1M | 3M | 10M | Mean ROI |
|---|---|---|---|---|
| **This agent** | 16.28% | 12.92% | 8.45% | **12.55%** |
| This agent without memory | 13.64% | 10.86% | 6.99% | 10.49% |
| First version (one model, no local regressions) | 16.00% | 12.74% | 8.34% | 12.36% |
| HistGB, sorted by prediction − asking | 5.39% | 5.33% | 4.04% | 4.92% |
| HistGB, sorted by prediction / asking | 3.97% | 4.65% | 4.00% | 4.20% |
| Random forest, prediction / asking | 2.66% | 3.47% | 3.54% | 3.23% |
| Linear regression, prediction / asking | 3.23% | 2.81% | 1.64% | 2.56% |
| Decision tree, prediction / asking | 2.08% | 2.24% | 2.32% | 2.21% |
| Starter (linear regression, listing order) | −0.39% | −0.35% | −0.38% | −0.37% |

An agent that knew the true values would make 18.8%. With six other splits of the data into folds
the agent makes 12.56% to 12.65%. Over all seven splits the larger error model and the scale of
1.25 gain +0.012 to +0.060 (+0.042 on average) against the same agent with the old error model
(250 trees of 8 leaves, scale 1.35); this split is the one where it gains least. The teacher's
local evaluation gives 60/60 valid runs (its validation set is smaller, so blocks repeat more often
and the memory helps more) and 12.9% to 14.2% for seeds 1 to 5.

Validation MAE (5-fold, USD):

| Model | MAE |
|---|---|
| Linear regression | 46,894 |
| Decision tree (at least 15 blocks per leaf) | 38,540 |
| Random forest (200 trees) | 31,496 |
| HistGradientBoosting on the raw columns | 29,548 |
| First version of the agent (neighbour features, one model) | 23,055 |
| This agent | 22,436 |

## What I tried

Differences in mean ROI over 200 paired tournaments (standard error about 0.01 to 0.02). Refitting
the models on other folds moves a result by about 0.02 as well, so smaller gains were not taken.
The last rows are means over four splits into folds, each with 200 tournaments: a change was kept
if it gained at least 0.03 and was positive on at least three of the four.

| Idea | Result | Verdict |
|---|---|---|
| ranking by prediction / asking or prediction − asking | 4.2% / 4.9% with the same HistGB | ✗ |
| log target and neighbour-value features | MAE 29,548 → 23,055, ratio sort 5.8% | kept |
| expected value from prediction and asking price, one confidence per block | 5.8% → 10.2% | kept |
| memory of earlier asking prices of the same block | +2.16 | kept |
| exact knapsack instead of taking by profit per dollar | +0.03 | kept |
| Student-t with 6 degrees of freedom instead of 4 / a normal | +0.08 over 4 | 6 |
| error model: gamma loss on the absolute error, against squared error, log error, bigger trees | +0.07 for gamma | gamma |
| more or fewer trees, leaves, learning rate, regularisation, 3 or 10 folds, 2 seeds per fold | all within ±0.03 | ✗ |
| the shape of the errors measured from the data instead of a Student-t | +0.03 | ✗ |
| different scales for errors above and below the prediction | −0.05 | ✗ |
| values that are common in the data (137,500, 162,500, ...) get more weight | −0.01, although these blocks can be predicted | ✗ |
| errors of the neighbours as features (a first model, then its errors around each block) | 0.00 | ✗ |
| asking prices of nearby listings as extra measurements | errors of neighbouring unseen blocks correlate only 0.05 | ✗ |
| mix with ExtraTrees (weight fitted on unseen rows, 0.40) | MAE 23,132, −0.02 ± 0.01, training 14 s → 50 s | ✗ |
| half weight for the last grid point at 500,000 | 0.000 ± 0.001 | ✗ |
| confidence also in the last two dollar digits, unique whole numbers | same ROI; with the decimals lost 12.5% instead of 6.6% | kept |
| local regressions on the 40 and 150 nearest blocks as features | +0.10; a dozen variants (20 to 150 blocks, other predictors, weights, ridge) all between +0.03 and +0.11 | kept |
| mix with an SVR on the same features | +0.07, MAE 22,737 → 22,436; C from 0.25 to 1 the same | kept |
| distance between the two models as input of the error model | +0.01 | kept |
| SVR on fewer rows when the computer is slow | 79% of the rows −0.01, 39% −0.03, against −0.08 without it | kept |
| row order of the CSV (it is sorted by census tract) | the error of the model correlates 0.015 with the error one row away | ✗ |
| asking prices of nearby listings, measured again | errors of unseen blocks within 0.01° correlate 0.12 to 0.16, but even all of them known exactly would explain 2% of a block's error | ✗ |
| more inputs for the error model (prediction minus neighbours, a model without neighbours, quantile widths) | its correlation with the size of the error stays at 0.45 | ✗ |
| distance to the coast, 15 more towns | +0.02 / +0.03, inside the noise of refitting | ✗ |
| features of the neighbours, kernel means at fixed distances, more rotations, more ratios, coast-aligned neighbours | −0.03 to +0.03 | ✗ |
| recalibration in `choose_houses` (confidence scale and power, value shift, tails by confidence) | all within ±0.02 | ✗ |
| models trained on all rows added to the fold models | −0.01 | ✗ |
| gradient boosting with absolute-error loss, instead or as a third model | +0.01 | ✗ |
| neural network, kNN and kernel ridge on the features, a model stacked on the two predictions | MAE 27,179 / 24,727 / worse; stacking 22,603 against 22,295 for the plain mix | ✗ |
| support vector machine computed with numpy instead of scikit-learn's `predict` | same numbers; predicting 5,895 blocks 9.5 s → 1.7 s | kept |
| time of all `predict_values` calls added up (support vector machine stops after 18 s, plain model after 24 s) | same results; 20 calls of 400 blocks take 4 s, and 25 s with the clock 10 times faster | kept |
| SVR penalty 0.5 / 2, kernel width × 0.5, tube 0.03 | −0.009 / −0.009 / +0.009 / +0.003 | ✗ |
| boosting with 1,400 trees at rate 0.03, 15 leaves, 40 blocks per leaf, 8 folds | +0.004 / −0.006 / +0.002 / −0.003 | ✗ |
| Student-t with 5 or 8 degrees of freedom | −0.009 / −0.000 | 6 |
| error model with more trees: 400 / 600 / 1,000 / 1,500 instead of 250; 6 or 12 leaves | +0.012 / +0.024 / −0.002 / −0.053; 6 leaves −0.023, 400 trees of 12 leaves +0.034 | 400 × 12 |
| scale of the error model 1.15 / 1.20 / 1.25 / 1.30 / 1.40 instead of 1.35 | +0.009 / +0.013 / +0.018 / +0.012 / −0.023 | 1.25 |
| error model 400 × 12 and scale 1.25 together | +0.039 (four splits), +0.046 on three other splits | kept |
| support vector machine with the features weighted by their importance | 0.5% lower MAE in a quick test, about +0.01 | ✗ |
| values above 500,000 counted as 500,001 when such asking prices are common | no change here (no block in the public file reaches it) | kept |

## Files

| File | What it is |
|---|---|
| `HouseAI.py` | **The submission** (generated) |
| `AI_2026_G07_51084_51529_51258_W09.py` | The same file under the name it is submitted with |
| `HouseAI_original.py` | The teacher's starter, untouched |
| `PL_09.pdf` | The assignment |
| `approaches/` | `investor2.py` (the agent), `investor.py` (its first version), `inv2.py` to `inv13.py` (versions with options, for the experiments), `ratio.py` (ordinary models and ranking rules), `starter.py` |
| `build_submission.py` | Builds `HouseAI.py` from the starter and an approach, and verifies it |
| `bench.py` | Out-of-fold predictions and paired tournaments |
| `tests/test_agent.py` | Safety suite |
| `common.py` | Shared helpers |
| `data/houses_train.csv` | The public data |
| `results/final.json` | The numbers of the results table |
