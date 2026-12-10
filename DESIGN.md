# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| `fee`, `seed` | Saved | They define the run; `--resume` must check them against the command line. |
| `alpha`, `half_life`, `epsilon` | Saved (as `float.hex` strings) | They apply when `--resume` omits them and must be compared exactly when it gives them; `float.hex` keeps every bit and writes `inf` as valid JSON. |
| Q-table `q` (11 × 11, `-inf` on orders that do not fit) | Saved (base64 of little-endian float64 bytes) | It is what was learned; it cannot be recomputed without replaying all days. Raw bytes keep every bit and the `-inf` entries. |
| `visits` (updates per state–action pair) | Saved (same encoding) | The step size of the next update is `alpha / (1 + visits / half_life)`; without the counts a resumed run would take larger steps than an uninterrupted one. |
| Shop state: stock, day within the 100-day episode, demand generator | Saved (`InventoryEnv.get_state()`) | The next day's demand and the moment of the next episode reset depend on it. |
| Agent's exploration generator | Saved (`bit_generator.state`) | `epsilon_greedy` draws from it; a re-seeded generator would explore differently and the tables would drift apart. |
| Current stock the agent sees | Saved, and checked against the shop's stock on load | It is the `state` of the next `epsilon_greedy` call. |
| `days_trained` (over all sessions) | Saved | `evaluate` reports it; nothing else counts the days. |
| Legal-order mask | Recomputed (`legal_mask`) | It follows from the shop's capacity; saving it would only add a way to disagree. |
| Shop parameters (`ShopParams`) | Recomputed from `fee` | All other parameters are fixed defaults. |
| Greedy policy, `score` | Recomputed by `evaluate` | They are functions of `q`; storing them could go stale. |
| `optimum` (value iteration) | Recomputed by `evaluate` | It depends only on the fee and takes a fraction of a second. |
| `q_sha256` | Recomputed by `evaluate` | A fingerprint of `q`, defined by the assignment. |
| Format name, version, SHA-256 of the payload | Saved | To refuse foreign files, unknown versions and damaged content with a clear message. |

**Why not save only fee, seed and days and replay?** The program is deterministic, so
replaying would reproduce the same table, but:

- **Cost grows with history.** Every resume would redo all earlier days, so a run trained in
  many sessions costs ever more per session; the work of the past would never be kept. The
  assignment also requires that resuming does not replay old days
  (`test_resume_does_not_replay_old_days` counts the shop's steps).
- **Replay is fragile.** It gives the same table only if the code, numpy's random streams and
  every floating-point operation are identical to the first run. A change to `learners.py`, a
  numpy upgrade that changes a generator, or a bug fix would silently turn the "memory" into
  a different table. A checkpoint stores the result itself, so it stays valid whatever the
  code that produced it.
- **It would not be a memory.** The point of the program is that what it learned survives the
  session; replaying is re-learning.

## 2. Tools and storage

- **Checkpoint format: JSON**, with arrays as base64 of float64 bytes, floats as `float.hex`,
  a `format`/`version` header and a SHA-256 of the payload; written atomically (temporary
  file in the same folder, `fsync`, `os.replace`).
  *Alternative:* `pickle`. *Why JSON:* loading a pickle can run arbitrary code, pickles are
  tied to class layout and hard to version, while JSON is readable, in the standard library,
  and `InventoryEnv.get_state()` was designed to round-trip through it. The checksum catches
  damage that still parses as JSON; the atomic write means `--out` is never half-written and
  `--resume X --out X` is safe.
- **Command line library: `argparse`.**
  *Alternative:* `click`. *Why:* standard library (no extra dependency), sub-commands, and
  type functions that check the ranges and turn bad values into a one-line message with exit
  code 2. Optional settings default to `None`, so a resume can tell "not given" from "given".
- **Test tool: `pytest`.**
  *Alternative:* `unittest`. *Why:* less boilerplate; `parametrize` runs one resume test at
  ten split points (including 99, 100 and 101 days, around the episode boundary), `tmp_path`
  isolates checkpoint files, `monkeypatch` simulates a failed write and counts shop steps.
  The CLI tests run `python -m shoplearn` in a new process, as the marker does.
- **Dependency pinning: `pip` with `requirements.txt`**, every package pinned with `==`,
  including pytest's own dependencies.
  *Alternative:* `uv` with `uv.lock`. *Why:* it needs nothing but Python 3.12; `python -m
  shoplearn` and `python -m pytest` work from the repository root without installing the
  package (`pytest.ini` sets `pythonpath = .`).
- **CI: GitHub Actions**, on every push and pull request, on Ubuntu and Windows with
  Python 3.12. It installs from `requirements.txt`, runs the tests, then runs the README's
  train / resume / evaluate commands and checks that a resumed run and a straight run print
  the same evaluation.
  *Alternative:* GitLab CI. *Why:* the repository is on GitHub, and Windows is included
  because I develop on Windows while the marker may use another system.

## 3. Failure behaviour

Every failure below prints one line on standard error, exits with a non-zero code
(2 for argument errors, 1 for the others), shows no traceback and does not write `--out`.

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint file missing | `error: checkpoint not found: <path>` | `test_missing_file`, `test_bad_checkpoint[missing]` |
| Checkpoint truncated or empty | `error: ... damaged or truncated (not valid JSON)` | `test_truncated_file` (5 lengths), `test_bad_checkpoint[truncated]`, `[empty]` |
| Checkpoint edited or corrupted but still valid JSON | Checksum mismatch → `error: ... damaged` | `test_edited_payload_fails_checksum`, `test_garbage_bytes` |
| Fields wrong even with a matching checksum | Each field is validated on load → `error: ... damaged: <reason>` | `test_bad_payload_with_matching_checksum_is_still_refused` |
| Unknown format version | `error: ... has format version 99; this program reads version 1` | `test_unknown_format_version`, `test_bad_checkpoint[version]` |
| A JSON file that is not a checkpoint | `error: ... is not a shoplearn checkpoint` | `test_other_json_file` |
| Required argument missing (`--fee`, `--days`, `--seed`, `--out`) | argparse message, exit 2 | `test_missing_argument` |
| Argument out of range or not a number (incl. `nan`, `-inf`) | argparse message naming the rule, exit 2 | `test_out_of_range_argument` (12 cases), `test_compare_needs_two_seeds` |
| `--resume` without `--fee` or `--seed` | argparse message, exit 2 | `test_resume_without_fee_or_seed_is_refused` |
| `--resume` with fee, seed, alpha, half-life or epsilon different from the file | `error: --fee 100 does not match the checkpoint, which was trained with 200` | `test_resume_with_mismatched_settings` (5 cases) |
| `--out` exists already and the command fails | Old file left untouched | `test_failed_resume_does_not_touch_an_existing_out` |
| `--out` cannot be written (folder missing) | `error: cannot write <path>: ...` | `test_unwritable_out` |
| Write fails midway (e.g. disk full) | Temporary file removed, old file intact | `test_failed_save_leaves_old_file_untouched` |

**A failure not handled: two sessions resuming the same checkpoint at the same time.**
Both read the same state, both train, and the one that finishes last silently overwrites the
other's work (the atomic write prevents a corrupt file, not a lost update). Handling it would
take a lock: create a lock file next to the checkpoint with exclusive creation
(`open(path + ".lock", "x")`) before reading, refuse with a clear error if it already
exists, and remove it after the rename; or store a session counter in the checkpoint and
refuse to replace a file whose counter changed since it was read.

## 4. AI-use declaration

Tool: Claude (Anthropic), used as a chat assistant.

- **Explanation and planning:** it explained the assignment and gave a step-by-step plan.
- **Code it produced:** `shoplearn/__init__.py`, `errors.py`, `training.py`,
  `checkpoint.py`, `cli.py`, `__main__.py`; all tests in `tests/`; `pytest.ini`;
  `.github/workflows/tests.yml`; the text of `README.md` and of this file.
- **My own:** `shoplearn/learners.py` (my Lab 07 functions), the repository set-up,
  `requirements.txt` and `.gitignore`.
- **What I did with it:** I pasted every file, ran the tests locally and on GitHub Actions,
  ran the commands of the README, and checked that I can explain every line. Every number
  in this repository is one my own program printed.