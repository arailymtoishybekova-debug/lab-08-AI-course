# shoplearn: a Q-learning shop manager that remembers

Lab 08, Reinforcement Learning, Narxoz University.

The Lab 07 learner as a command-line program. It learns how many units a one-product shop
should order each morning (tabular Q-learning, γ = 0.95), **saves a checkpoint**, and
**continues in a later session exactly where it stopped**: training A days and then B more
gives the same Q table, bit for bit, as training A + B days at once, and the earlier days are
not replayed.

The shop and the comparison harness are in `lab08_core.py` (supplied, unchanged). My three
learner functions are in `shoplearn/learners.py`.

## Quick start (from a fresh clone)

You need **Python 3.12** and git. Choose one of the two install routes; both use the same
exact pinned versions.

**With uv** ([install uv](https://docs.astral.sh/uv/getting-started/installation/)):

```bash
git clone https://github.com/arailymtoishybekova-debug/lab-08-AI-course.git
cd lab-08-AI-course
uv sync                       # creates .venv with the versions in uv.lock
uv run pytest                 # run the tests (92 tests, about 10 s)
uv run python -m shoplearn train --fee 200 --days 3000 --seed 0 --out ckpt.json
uv run python -m shoplearn evaluate ckpt.json
```

**With pip:**

```bash
git clone https://github.com/arailymtoishybekova-debug/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest              # run the tests
python -m shoplearn train --fee 200 --days 3000 --seed 0 --out ckpt.json
python -m shoplearn evaluate ckpt.json
```

Run every command from the repository root. Below, `python` means `uv run python` if you
used uv.

## Train, stop, resume

```bash
# session 1: 1000 days
python -m shoplearn train --fee 200 --days 1000 --seed 0 --out ckpt.json
# session 2, later: 2000 more days, continuing from the file (--out may be the same file)
python -m shoplearn train --fee 200 --days 2000 --seed 0 --resume ckpt.json --out ckpt.json
python -m shoplearn evaluate ckpt.json
```

`evaluate` prints one JSON object. After the two sessions above it printed:

```json
{"days_trained": 3000, "fee": 200, "seed": 0, "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2,
 "score": 5432.083278649932, "optimum": 6065.478214693592, "regret": 633.39493604366,
 "policy": [5, 6, 0, 0, 3, 0, 0, 0, 0, 0, 0], "policy_description": "irregular",
 "q_sha256": "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180"}
```

which is identical, including `q_sha256`, to a single 3000-day run
(`train --fee 200 --days 3000 --seed 0`).

| key | meaning |
|---|---|
| `days_trained` | days over all sessions |
| `fee`, `seed`, `alpha`, `half_life`, `epsilon` | settings saved in the checkpoint |
| `score` | exact expected discounted return of the greedy policy of Q, from stock 5 |
| `optimum` | score of value iteration (with my `bellman_backup`) |
| `regret` | `optimum - score` |
| `policy` | order for stock 0 … 10 |
| `q_sha256` | SHA-256 of Q as little-endian float64, `-inf` on orders that do not fit |

### Options of `train`

| argument | meaning | allowed |
|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer ≥ 0, required |
| `--days` | days to train **in this run** | integer ≥ 1, required |
| `--seed` | seed of the run | integer ≥ 0, required |
| `--out` | checkpoint to write | required |
| `--resume` | checkpoint to continue from | optional |
| `--alpha` | first step size (default 0.5) | (0, 1] |
| `--half-life` | step-size half-life in visits (default 50) | > 0 or `inf` |
| `--epsilon` | exploration (default 0.2) | [0, 1] |

With `--resume`, `--fee` and `--seed` must match the file; `--alpha`, `--half-life` and
`--epsilon` may be left out (the saved values apply) and must match if given.

## Compare the three routes of Lab 07

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

prints one JSON object with one entry per route (all fields of `Comparison.rows()`). On my
machine the mean regrets were: order-up-to sweep 983.3, value iteration 0.0, Q-learning 566.2
tenge (optimum 6065.5).

## When something is wrong

A missing, empty, truncated, hand-edited or foreign checkpoint, an unknown format version, an
argument that is missing or out of range, or a resume with other settings: the program prints a
one-line message on standard error, exits with a non-zero code (2 for a bad command line, 1 for
a checkpoint or settings problem) and does not write `--out`. For example:

```
$ python -m shoplearn train --fee 100 --days 5 --seed 0 --resume ckpt.json --out new.json
python -m shoplearn train: error: resume settings do not match the checkpoint: --fee 100 (checkpoint has 200)
```

## Repository layout

```
lab08_core.py            the shop and the Lab 07 harness (supplied, unchanged)
shoplearn/
  __main__.py            python -m shoplearn
  cli.py                 argparse command line, error handling, exit codes
  learners.py            bellman_backup, epsilon_greedy, q_update
  training.py            Settings, TrainingState, the resumable Q-learning loop
  checkpoint.py          versioned JSON checkpoint: save (atomic) and load (validated)
  evaluation.py          evaluate and compare reports
tests/                   pytest: learners, training, checkpoint, command line
.github/workflows/       CI: tests on every push, with uv and with pip
pyproject.toml, uv.lock  project and exact pins (uv)
requirements.txt         the same pins for pip
DESIGN.md                design notes and AI-use declaration
```

## Tests

`uv run pytest` (or `python -m pytest`). The tests check that:

- the three learner functions pass `check_bellman_backup` and `check_q_learning`;
- one training run gives the same Q table as `run_q_learning`, bit for bit;
- A + B days (in memory, through a file, and through the command line in separate processes)
  equal A + B days at once, also across 100-day episode boundaries;
- resuming B days calls the shop's `step` exactly B times (no replay);
- every bad argument, resume mismatch and damaged checkpoint ends with a short message, a
  non-zero exit, no traceback, and no `--out` file.

CI runs them on every push (`.github/workflows/tests.yml`).
