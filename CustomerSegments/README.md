# Customer Segments (PL10)

My agent for the PL10 challenge of the Artificial Intelligence course. A retailer has a table of
customers (yearly spend, visits per month, average basket, days since the last visit, share of online
purchases, plus an id, the weekday of sign-up and an old segment code) and nobody knows which
customers belong together. There are two functions to write: `prepare_features(df)` turns the table
into a matrix, and `cluster_customers(X)` returns one label per customer. The number of segments is not
given and changes from table to table. The public table has 900 customers in 4 segments and comes with
the true segments, only for testing.

The ranking is the mean Adjusted Rand Index (ARI) over private tables, × 100 with two decimals. A table
counts 0 if the code fails or needs more than about 20 seconds.

The submitted file is `AI_2026_G07_51084_51529_51258_W10.py`, a copy of `Segments.py`: the teacher's
starter with only the STUDENT SECTION filled in. It is generated from `approaches/mixture.py` by
`build_submission.py`, which checks that everything else is unchanged and that each function also works
when it is taken out of the file on its own.

## Running it

```bash
python Segments.py                                  # the teacher's local check
python build_submission.py                          # rebuild Segments.py and verify it
python tests/test_agent.py Segments.py              # safety suite (~4 min)
python bench.py mixture gmm kmeans starter          # 200 simulated tables, paired
python bench.py mixture --codes all --n 100         # every behaviour of the legacy column
python compare.py                                   # preprocessing and number of segments, compared
```

## How it works

**What a segment looks like.** KMeans looks for round groups of similar size, and these are neither.
Inside one true segment of the public table the five behaviour columns are independent (the largest
correlation is 0.06) and each has its own shape: spend and basket are log-normal, visits are counts
with a bit more spread than a Poisson, days are 1 plus a gamma of shape 2 rounded down, online share
is a beta. The id and the sign-up weekday say nothing about the segment.

**Preprocessing.** Spend, basket and days go through a logarithm, visits through a square root and
online share through a logit. Then each column is divided by the usual spread *inside a segment*, not
by the spread of the whole column: a column that separates the segments well has a large total spread,
and `StandardScaler` shrinks exactly that one. With KMeans and 4 groups the public ARI is 0.258 with
standardised raw columns, 0.678 with logarithms and 0.853 with this scaling. The scaling is fixed, so
`cluster_customers` can go back to the original numbers.

**The mixture.** A table is a mixture of k segments, each with its own parameters for those
distributions, fitted by EM: guess the probability of every customer being in every segment, refit the
segments with those probabilities, repeat. All the distributions are exponential families, so one step
is two matrix products, and many starts run at the same time: k-means++ starts, every segment of the
solution for k − 1 cut in two, every pair of segments of the solution for k + 1 joined. Priors keep
small segments reasonable. The spread of each segment is pulled towards the usual spread of *this*
table, which is learned at the same time.

**How many segments.** The likelihood always grows with k. The evidence does not: it averages the
likelihood over all the parameters, so a segment that is not needed lowers it (Laplace approximation,
with the score vectors of the customers as information matrix). k grows until the evidence has been far
below its best twice in a row. On simulated tables the evidence turned out to be slightly too kind to
extra segments, so every segment costs 2 nats more (5 with the legacy codes).

**Other distributions.** The same is done with log-normal days and with a logit-normal or a normal
online share, and with full covariances if the columns turn out to be related inside the segments. The
evidence says how much each version counts.

**The legacy code.** In the public table `legacy_segment` is the true segment under another numbering
for 81% of the customers. In another table it could be noise, or come from a rule on the columns, and
then it pulls the segments towards the rule. So the segments are first found without it, and then two
questions are asked. Do the segments predict the codes of customers that were left out better than the
plain frequencies do? Once the segment is known, do the columns still help to guess the code (a
logistic regression that starts from what the segments say)? Yes and no means that the codes follow the
segments: they join the mixture as one more column, where each segment has one main code. If the
second answer is doubtful, the codes may move customers but not change the number of segments.
Otherwise they are ignored.

**The final grouping.** ARI counts pairs of customers. All the models together, weighted by their
probability, give the probability that two customers are in the same segment, and the answer is the
grouping with the highest expected ARI, found by moving one customer at a time. It is almost the most
likely segment of each customer, but a few that are between segments end up in a small group of their
own (4 of the 900 public customers, so the local check says 5 clusters although k = 4).

**Time.** A table of 900 takes 0.8 s on my PC. numpy is limited to one thread: the matrices are small,
and on a busy computer the default threads of OpenBLAS got in each other's way (14 to 34 s per table).
Every optional step starts only if there is time for it, and a search that is cut short is thrown away
instead of used, because it would say too few segments.

## How I tested it

- **Simulated tables** (`sim.py`): tables drawn the way the public one seems to be, with 2 to 8 new
  segments of unequal sizes, where the true segments and the best possible ARI are known. 24 variants
  change one assumption each (other distributions, uneven or larger spreads, outliers, related
  columns), and the legacy column has 25 behaviours. `bench.py` gives every approach the same tables.
  The numbers below come from seeds that were not used while developing.
- **Parts of the public table** (`bench.py --public`): random parts, whole segments left out, codes as
  given or shuffled.
- **Safety suite** (`tests/test_agent.py`): odd tables (missing, extra and reordered columns, text,
  missing, infinite and negative values, constant columns, 0 to 12,000 rows, odd legacy codes), odd
  matrices, 250 tables damaged at random, a saturated computer, no scikit-learn, and a clock that runs
  faster so that the agent sees a slower computer. It passes on Python 3.10, 3.11, 3.12, 3.13 and 3.14
  with scikit-learn 1.0.2, 1.2.2, 1.4.2, 1.6.1 and 1.9.1. With the clock:

  | Speed of the PC | mine | 2× slower | 4× | 8× | 15× | 30× | 60× |
  |---|---|---|---|---|---|---|---|
  | seconds per table | 0.8 | 1.6 | 3.1 | 6.3 | 7.3 | 13.2 | 15.4 |

## Results

Public table: ARI **0.912** (0.841 without the legacy code). A model that knows the true segments of
the public customers and fits the same distributions to them gets 0.914 and 0.836.

Mean ARI over 400 simulated tables:

| Approach | Codes as in the public table | Random codes | Right k |
|---|---|---|---|
| Best possible | 0.949 | 0.898 | |
| **This agent** | **0.945** | **0.892** | 100% / 99% |
| This agent, never using the codes | 0.892 | 0.892 | 99% |
| Gaussian mixture (log, diagonal, BIC) | 0.873 | 0.873 | 90% |
| KMeans (log, silhouette) | 0.619 | 0.619 | 28% |
| Starter (all columns, KMeans with 4) | 0.581 | 0.484 | 16% |

The legacy column, 100 tables each (0.882 without it, best possible 0.890):

| Codes | This agent | Always using them |
|---|---|---|
| follow the segments, 95% / 80% / 50% / 30% right | 0.978 / 0.941 / 0.899 / 0.884 | 0.978 / 0.941 / 0.899 / 0.885 |
| four codes for any number of segments | 0.931 | 0.931 |
| 30% missing | 0.923 | 0.923 |
| random | 0.882 | 0.880 |
| bands of spend, exact / 20% noise / 50% noise | 0.882 / 0.882 / 0.882 | 0.590 / 0.723 / 0.822 |
| bands of a score (spend, visits, days) | 0.882 | 0.765 |
| KMeans on the raw columns, 20% noise | 0.874 | 0.789 |
| nearest of four old centres, 20% noise | 0.873 | 0.834 |

Over the 24 variants of the generator (60 tables each) the agent is on average 0.007 below the best
possible. The worst are related columns (0.061 below) and an online share drawn from a clipped normal
(0.013). The Gaussian mixture is behind in all of them, even against the agent without codes.

Two preprocessing choices and two ways of choosing k, as the statement asks (`compare.py`, the full
tables are in `results/compare.json`). KMeans with the true k, ARI on the public table and on 150
simulated ones:

| Preprocessing | Public | Simulated |
|---|---|---|
| all 8 columns, standardised | 0.337 | 0.652 |
| 5 behaviour columns, standardised | 0.258 | 0.629 |
| logarithm of the skewed ones, standardised | 0.678 | 0.760 |
| Yeo-Johnson, standardised | 0.758 | 0.761 |
| logarithm, standardised, legacy code as 0/1 columns | 0.886 | 0.867 |
| units of the spread inside a segment | 0.853 | 0.866 |

| Choosing k | k, public | ARI, public | Right k, simulated | ARI, simulated |
|---|---|---|---|---|
| KMeans, elbow (log / spread) | 4 / 4 | 0.678 / 0.853 | 28% / 36% | 0.668 / 0.751 |
| KMeans, silhouette (log / spread) | 2 / 2 | 0.175 / 0.175 | 38% / 27% | 0.661 / 0.570 |
| KMeans, gap statistic (log / spread) | 5 / 4 | 0.508 / 0.853 | 49% / 75% | 0.716 / 0.825 |
| Gaussian mixture, BIC (log / spread) | 4 / 4 | 0.838 / 0.849 | 85% / 86% | 0.868 / 0.874 |
| Gaussian mixture, AIC (log / spread) | 8 / 5 | 0.447 / 0.841 | 10% / 26% | 0.669 / 0.725 |
| evidence of the mixture, without codes | 4 | 0.841 | 99% | 0.890 |
| evidence of the mixture | 4 | 0.912 | 100% | 0.944 |

## What I tried

| Idea | Result | Verdict |
|---|---|---|
| mixture with the exact shapes of the public table, fixed | 0.003 to 0.005 below the best possible, but up to 0.27 below it when a shape changes | ✗ |
| shapes learned for each table, with priors around the public ones | 0.002 to 0.008 below in 19 of the 24 variants | kept |
| several families, chosen by evidence (with the learned shapes) | rounded log-normal days: k right 64% → 100% | kept |
| one dispersion of the visits per segment instead of one per table | uneven spread: 0.039 → 0.015 below | kept |
| full covariances if the columns are related | related columns: 0.68 → 0.82 | kept |
| tighter priors | +0.0005, but −0.006 to −0.012 when the segments differ in shape | ✗ |
| codes with a free table per segment | too many segments in 7% of the tables | ✗ |
| one main code per segment and one share of right codes | k right 98% to 100% | kept |
| random forest instead of the logistic regression to detect rules | the two hardest rules cost 0.002 instead of 0.008, but 0.45 s instead of 0.02 s and an import that took over 10 s the first time | ✗ |
| k always from the behaviour columns, codes only to assign | −0.0006 to −0.0015 | only when in doubt |
| evidence without the extra cost per segment | parts of the public table (segments 0, 1, 3): k right 55% instead of 100% | ✗ |
| three times the starts, longer EM | +0.0001 | ✗ |
| EM started from the true segments (only possible in a test) | about 0.001 better than the agent | |
| averaging over the uncertainty of the parameters | −0.0007 ± 0.0006 without codes, +0.0002 with them | ✗ |
| highest expected ARI instead of the most likely segment | +0.0002 to +0.0005 | kept |
| forbidding small groups for customers between segments | −0.0002 to −0.0004 | ✗ |

## Files

| File | What it is |
|---|---|
| `Segments.py` | **The submission** (generated) |
| `AI_2026_G07_51084_51529_51258_W10.py` | The same file under the name it is submitted with |
| `Segments_original.py` | The teacher's starter, untouched |
| `PL_10.pdf` | The assignment |
| `approaches/` | `mixture.py` (the agent), `gmm.py`, `kmeans.py`, `starter.py` |
| `build_submission.py` | Builds `Segments.py` from the starter and an approach, and verifies it |
| `sim.py` | Simulated tables with known segments |
| `bench.py` | Compares approaches on the same tables |
| `compare.py` | Preprocessing choices and ways of choosing the number of segments |
| `tests/test_agent.py` | Safety suite |
| `common.py` | Shared helpers |
| `data/` | The public table and its segments |
| `results/` | The numbers of the tables above |
