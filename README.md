# shoplearn — a Q-learning shop manager that remembers

`shoplearn` learns an ordering policy for the one-product shop of Lecture 11.1 by tabular
Q-learning (Lab 07). Unlike the Lab 07 notebook it is a command-line program: it can stop,
save everything it has learned to a **checkpoint** file, and continue in a later session
exactly where it stopped. Training 1,000 days and then resuming for 2,000 more gives the same
table, bit for bit, as training 3,000 days in one go.

The discount factor is γ = 0.95 everywhere.

## Requirements

- Python **3.12**
- git

## Install (from a fresh clone)

macOS / Linux:

```bash
git clone https://github.com/yxngstxr/lab-08-AI-course-Zanggar.git
cd lab-08-AI-course-Zanggar
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
git clone https://github.com/yxngstxr/lab-08-AI-course-Zanggar.git
cd lab-08-AI-course-Zanggar
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

All commands below are run from the repository root with the virtual environment active.

## Train, resume, evaluate

```bash
# 1. train 1000 days with a delivery fee of 200 tenge, seed 0
python -m shoplearn train --fee 200 --days 1000 --seed 0 --out shop.ckpt

# 2. a later session: continue the same run for 2000 more days (3000 in total)
python -m shoplearn train --fee 200 --days 2000 --seed 0 --resume shop.ckpt --out shop.ckpt

# 3. score the greedy policy of the table
python -m shoplearn evaluate shop.ckpt
```

`evaluate` prints one JSON object: `days_trained`, `fee`, `seed`, the saved `alpha`,
`half_life`, `epsilon`, the `score` of the greedy policy, the `optimum` (value iteration),
`regret = optimum - score`, the `policy` (the order for stock 0 … 10) and `q_sha256`,
a fingerprint of the table.

To see that resuming changes nothing, train the same 3000 days in one go and compare:

```bash
python -m shoplearn train --fee 200 --days 3000 --seed 0 --out straight.ckpt
python -m shoplearn evaluate straight.ckpt     # same q_sha256 as shop.ckpt
```

### Options of `train`

| option | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer ≥ 0 | required |
| `--days` | days to train in this session | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--out` | checkpoint to write | path | required |
| `--resume` | checkpoint to continue from | path | — |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | step-size half-life in visits | > 0, `inf` allowed | 50 |
| `--epsilon` | exploration | [0, 1] | 0.2 |

With `--resume`, `--fee` and `--seed` are still required and must match the checkpoint;
`--alpha`, `--half-life` and `--epsilon` may be left out (the saved values apply) and, if
given, must match too.

## Compare the three routes of Lab 07

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

Runs the order-up-to sweep, value iteration and Q-learning (with `--days` days) over seeds
0 … K−1 and prints one JSON object with the optimum and, per route, `runs`, `score_mean`,
`score_sd`, `score_min`, `score_max`, `regret_mean`, `env_steps` and `backups`.

## When something is wrong

A missing, damaged, truncated or wrong-version checkpoint, an argument that is missing or out
of range, or a resume whose settings differ from the checkpoint ends the program with a short
message on standard error and a non-zero exit code (2 for bad arguments, 1 otherwise). No
traceback is shown and `--out` is not written. For example:

```text
$ python -m shoplearn train --fee 100 --days 10 --seed 0 --resume shop.ckpt --out x.ckpt
python -m shoplearn train: error: --fee 100 does not match the checkpoint, which was trained with 200
```

## Tests

```bash
python -m pytest
```

The tests check, among other things, that

- a fresh run gives exactly the table of `lab08_core.run_q_learning`;
- saving, loading and resuming at many split points (including the 100-day episode
  boundary) gives the same table, step-size counts and random-generator states as one long run;
- resuming does not replay old days;
- every kind of bad checkpoint and bad argument fails cleanly without writing `--out`.

GitHub Actions runs them on every push, on Ubuntu and Windows with Python 3.12
(`.github/workflows/tests.yml`).

## Layout

```text
lab08_core.py          the shop and the Lab 07 harness (supplied, unchanged)
shoplearn/
  __main__.py          python -m shoplearn
  cli.py               arguments, the three commands, error reporting
  learners.py          bellman_backup, epsilon_greedy, q_update (from Lab 07)
  training.py          the Q-learning loop, split into new_session + run_days
  checkpoint.py        versioned, checksummed, atomically written checkpoint files
  errors.py            the errors shown to the user
tests/                 pytest tests
DESIGN.md              design decisions
```