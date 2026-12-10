# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q table (11 × 11) | Saved | It is what was learned; it cannot be rebuilt without replaying every day. Legal entries are written as JSON floats (shortest repr round-trips exactly), illegal ones as `null` and restored as `-inf`. |
| Visit count of each (stock, order) pair | Saved | The step size of the next update is `alpha / (1 + visits / half_life)`; without the counts the next update would use the wrong step and the table would drift from a one-go run. |
| Shop state: stock, day of the 100-day episode, demand generator state | Saved (`InventoryEnv.get_state()`) | The next day's demand and the next truncation depend on them. The agent's current state is the shop's stock, so it is not stored a second time. |
| Agent generator state (exploration) | Saved (`bit_generator.state`) | `epsilon_greedy` draws from it every day; re-seeding on resume would give different exploration than the one-go run. |
| Settings: fee, seed, alpha, half-life, epsilon | Saved | To check a resume against the command line, and because `evaluate` must report fee and seed. |
| Days trained so far | Saved | Reported by `evaluate`; also checked against the sum of the visit counts when loading. |
| Format name, version, SHA-256 of the payload | Saved | To refuse a foreign file, a newer format, or a file damaged after it parsed. |
| Shop parameters, legality mask, transition table P and R | Recomputed | They follow from the fee alone (`ShopParams(order_fixed_cost=fee)`). |
| Greedy policy, score, optimum, regret, `q_sha256` | Recomputed by `evaluate` | Cheap functions of Q and the fee; saving them would only let them disagree with Q. Value iteration takes a fraction of a second. |

**Why not save only fee, seed and days, and replay?** Replaying gives the same table, but its
cost grows with everything ever trained: here a 100 000-day run took 1.8 s, while resuming that
checkpoint for one more day took 0.18 s (including Python start-up), and the checkpoint stays
2 818 bytes however long the training. Replay also breaks silently if anything in the chain
changes between sessions: a numpy version whose generator or `searchsorted` behaves differently,
an edit to `lab08_core.py` or to my learner functions, or a fix to a bug. A checkpoint records
what was learned; a replay recomputes it with whatever code is installed today. And the
assignment requires that resuming does not replay; a test counts `InventoryEnv.step` calls to
prove it.

## 2. Tools and storage

- **Checkpoint format.** Chosen: one JSON object with a format name, a version number, a SHA-256
  of the canonical payload, and the payload. Alternative: `numpy.savez` (`.npz`). JSON is
  readable in any editor, needs no extra library, holds the generator states (nested dicts with
  128-bit integers) as they are, and round-trips float64 exactly through Python's repr. `.npz`
  would store arrays natively but the generator states would need pickling (`allow_pickle`,
  unsafe to load) or a second file. Saving writes a temporary file and renames it over the
  target, so `--out` can be the `--resume` file and a crash never leaves half a checkpoint.
- **Command line library.** Chosen: `argparse` (standard library). Alternative: `click` or
  `typer`. Three sub-commands with simple typed options do not need a dependency; argparse
  already prints a one-line error and exits with code 2, and its `type=` functions gave me the
  range checks (`(0, 1]`, `> 0 or inf`, `≥ 1`) in one place.
- **Test tool.** Chosen: `pytest` (8.4.2). Alternative: `unittest`. `pytest.mark.parametrize`
  lets one test cover many resume splits and many kinds of damaged file; `tmp_path` and
  `monkeypatch` give isolated files and the step counter. The command-line tests run
  `python -m shoplearn` in subprocesses, as a stranger would.
- **Dependency pinning.** Chosen: uv with a committed `uv.lock` (numpy 2.3.5, pytest 8.4.2),
  plus `requirements.txt` exported from the lock with exact `==` versions for pip users.
  Alternative: only a hand-written `requirements.txt`. The lock records the whole dependency
  tree with hashes and `requires-python = ">=3.12,<3.13"`; exporting from it keeps the two routes
  identical instead of maintaining two lists by hand.
- **CI.** Chosen: GitHub Actions on every push and pull request, two jobs on Python 3.12: one
  `uv sync --locked` + pytest + a command-line resume smoke test, one fresh venv + `pip install
  -r requirements.txt` + pytest. Alternative: one job with only one install route. Testing both
  routes is what a grader starting from a fresh clone will do; `--locked` fails if `uv.lock` is
  out of date with `pyproject.toml`.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint file does not exist | "checkpoint X does not exist", exit 1, `--out` not written | `test_cli.py::test_bad_checkpoint[missing]`, `test_checkpoint.py::test_missing_file` |
| Empty or truncated checkpoint | "is damaged (not valid JSON; truncated?)", exit 1 | `test_bad_checkpoint[empty]`, `[truncated]`, `test_truncated_file` |
| Checkpoint edited after saving | "is damaged (checksum mismatch)", exit 1 | `test_bad_checkpoint[flipped]`, `test_edited_value_fails_checksum` |
| Valid checksum but impossible content (wrong shape, value on an illegal order, negative visits, visits ≠ days, bad generator state, settings out of range) | "is damaged (…reason…)", exit 1 | `test_checkpoint.py::test_consistent_checksum_but_bad_content` (10 cases) |
| Format version this code does not read | "has format version 99; this program reads version 1", exit 1 | `test_bad_checkpoint[version]`, `test_unknown_version` |
| JSON that is not a shoplearn checkpoint | "is not a shoplearn checkpoint", exit 1 | `test_bad_checkpoint[foreign]`, `test_not_a_checkpoint` |
| Missing argument, non-integer, out of range, `nan`, unknown command | argparse usage + "argument --x: …", exit 2 | `test_cli.py::test_bad_arguments` (16 cases) |
| Resume with a different fee, seed, alpha, half-life or epsilon | "resume settings do not match the checkpoint: --fee 100 (checkpoint has 200)", exit 1; the checkpoint is unchanged even if `--out` is the same file | `test_cli.py::test_resume_mismatch` (5 cases) |
| `--out` in a folder that does not exist | "cannot write X: No such file or directory", exit 1 | `test_cli.py::test_unwritable_out` |
| Any unexpected exception (a bug) | "internal error: …", exit 3, no traceback unless `SHOPLEARN_DEBUG=1` | not tested (no known way to trigger it) |

**Not handled: two processes writing the same checkpoint at once.** Each save is atomic, so the
file is never half-written, but if two `train --resume c.json --out c.json` run concurrently both
start from the same state and the last rename wins: the other session's days are silently lost.
Handling it would take a lock file (e.g. `fcntl.flock` / `msvcrt.locking` on a `c.json.lock`
held from load to save) or an optimistic check: store a generation number, and before the rename
re-read the file and refuse to overwrite if its generation is no longer the one that was loaded.

## 4. AI-use declaration

I used **Claude (Anthropic, Opus model, through the claude.ai app with its coding tools)**.
I gave it the assignment (README, DESIGN template, `lab08_core.py`, `.gitignore`) and asked it to
do the whole lab. It produced **every file in this repository except the supplied
`lab08_core.py` and `.gitignore` base**: the three learner functions in `shoplearn/learners.py`,
the rest of the `shoplearn` package, all tests, the CI workflow, `pyproject.toml`, `uv.lock`,
`requirements.txt`, `README.md` and this `DESIGN.md`, and it made the commits. It ran the
program and the tests itself; every number in this file and in the README is one that the
program printed in that run. I have read the code and can explain each part: the training loop
in `training.py` mirrors `run_q_learning` line by line, and the checkpoint stores exactly the
state listed in section 1.
