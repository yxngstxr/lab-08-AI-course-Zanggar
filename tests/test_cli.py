"""The program as the marker runs it: a new process per command, from the repository root."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVALUATE_KEYS = {"days_trained", "fee", "seed", "score", "optimum", "regret", "policy",
                 "q_sha256"}


def run(*args, check=False):
    result = subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=ROOT,
                            capture_output=True, text=True)
    if check and result.returncode != 0:
        raise AssertionError(result.stderr)
    return result


def evaluate(path):
    result = run("evaluate", path, check=True)
    return json.loads(result.stdout)


def assert_clean_failure(result):
    assert result.returncode != 0
    assert result.stderr.strip(), "a message on standard error is required"
    assert "Traceback" not in result.stderr
    assert result.stdout == ""


# --------------------------------------------------------------------------------- happy path

def test_train_resume_evaluate(tmp_path):
    a, ab, whole = tmp_path / "a.ckpt", tmp_path / "ab.ckpt", tmp_path / "whole.ckpt"
    run("train", "--fee", 200, "--days", 130, "--seed", 1, "--out", a, check=True)
    run("train", "--fee", 200, "--days", 170, "--seed", 1, "--out", ab, "--resume", a,
        check=True)
    run("train", "--fee", 200, "--days", 300, "--seed", 1, "--out", whole, check=True)

    resumed, straight = evaluate(ab), evaluate(whole)
    assert EVALUATE_KEYS <= resumed.keys()
    assert resumed == straight
    assert resumed["days_trained"] == 300
    assert (resumed["fee"], resumed["seed"]) == (200, 1)
    assert len(resumed["policy"]) == 11
    assert all(0 <= order <= 10 - stock for stock, order in enumerate(resumed["policy"]))
    assert resumed["regret"] == pytest.approx(resumed["optimum"] - resumed["score"])
    assert resumed["regret"] >= -1e-6


def test_resume_may_overwrite_its_own_file(tmp_path):
    path, whole = tmp_path / "run.ckpt", tmp_path / "whole.ckpt"
    run("train", "--fee", 0, "--days", 50, "--seed", 0, "--out", path, check=True)
    run("train", "--fee", 0, "--days", 50, "--seed", 0, "--out", path, "--resume", path,
        check=True)
    run("train", "--fee", 0, "--days", 100, "--seed", 0, "--out", whole, check=True)
    assert evaluate(path)["q_sha256"] == evaluate(whole)["q_sha256"]


def test_resume_takes_saved_settings_and_accepts_matching_ones(tmp_path):
    a, b, c = (tmp_path / n for n in ("a.ckpt", "b.ckpt", "c.ckpt"))
    common = ("--alpha", 0.4, "--half-life", "inf", "--epsilon", 0.1)
    run("train", "--fee", 50, "--days", 60, "--seed", 2, "--out", a, *common, check=True)
    run("train", "--fee", 50, "--days", 40, "--seed", 2, "--out", b, "--resume", a, check=True)
    run("train", "--fee", 50, "--days", 40, "--seed", 2, "--out", c, "--resume", a, *common,
        check=True)
    assert evaluate(b) == evaluate(c)


def test_same_command_same_table(tmp_path):
    a, b = tmp_path / "a.ckpt", tmp_path / "b.ckpt"
    for out in (a, b):
        run("train", "--fee", 100, "--days", 250, "--seed", 3, "--out", out, check=True)
    assert evaluate(a)["q_sha256"] == evaluate(b)["q_sha256"]


def test_evaluate_prints_exactly_one_json_object(tmp_path):
    path = tmp_path / "run.ckpt"
    run("train", "--fee", 0, "--days", 10, "--seed", 0, "--out", path, check=True)
    out = run("evaluate", path, check=True).stdout
    assert len(out.strip().splitlines()) == 1
    assert isinstance(json.loads(out), dict)


def test_compare(tmp_path):
    out = json.loads(run("compare", "--fee", 200, "--days", 300, "--n-seeds", 2,
                         check=True).stdout)
    assert (out["fee"], out["days"], out["n_seeds"]) == (200, 300, 2)
    assert [r["route"] for r in out["routes"]] == ["order-up-to sweep", "value iteration",
                                                    "Q-learning"]
    for route in out["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= route.keys()


# ----------------------------------------------------------------------------- failure cases

@pytest.mark.parametrize("bad", [
    ["--fee", "-1"], ["--fee", "1.5"], ["--days", "0"], ["--seed", "-3"],
    ["--alpha", "0"], ["--alpha", "1.01"], ["--half-life", "0"], ["--half-life", "-inf"],
    ["--half-life", "nan"], ["--epsilon", "-0.1"], ["--epsilon", "2"], ["--alpha", "abc"],
])
def test_out_of_range_argument(tmp_path, bad):
    args = {"--fee": "0", "--days": "10", "--seed": "0"}
    args.update(dict(zip(bad[::2], bad[1::2])))
    out = tmp_path / "out.ckpt"
    result = run("train", *[x for kv in args.items() for x in kv], "--out", out)
    assert_clean_failure(result)
    assert not out.exists()


@pytest.mark.parametrize("missing", ["--fee", "--days", "--seed", "--out"])
def test_missing_argument(tmp_path, missing):
    args = {"--fee": "0", "--days": "10", "--seed": "0", "--out": str(tmp_path / "o.ckpt")}
    del args[missing]
    result = run("train", *[x for kv in args.items() for x in kv])
    assert_clean_failure(result)
    assert not (tmp_path / "o.ckpt").exists()


def test_compare_needs_two_seeds():
    assert_clean_failure(run("compare", "--fee", 0, "--days", 10, "--n-seeds", 1))


def test_half_life_inf_is_allowed(tmp_path):
    out = tmp_path / "o.ckpt"
    run("train", "--fee", 0, "--days", 10, "--seed", 0, "--half-life", "inf", "--out", out,
        check=True)
    assert out.exists()


@pytest.fixture
def base(tmp_path):
    path = tmp_path / "base.ckpt"
    run("train", "--fee", 200, "--days", 120, "--seed", 4, "--alpha", 0.5, "--out", path,
        check=True)
    return path


@pytest.mark.parametrize("change", [
    ["--fee", "100", "--seed", "4"], ["--fee", "200", "--seed", "5"],
    ["--fee", "200", "--seed", "4", "--alpha", "0.6"],
    ["--fee", "200", "--seed", "4", "--half-life", "inf"],
    ["--fee", "200", "--seed", "4", "--epsilon", "0.3"],
])
def test_resume_with_mismatched_settings(tmp_path, base, change):
    out = tmp_path / "out.ckpt"
    result = run("train", *change, "--days", 10, "--out", out, "--resume", base)
    assert_clean_failure(result)
    assert "match" in result.stderr
    assert not out.exists()


def test_resume_without_fee_or_seed_is_refused(tmp_path, base):
    out = tmp_path / "out.ckpt"
    assert_clean_failure(run("train", "--seed", 4, "--days", 10, "--out", out, "--resume", base))
    assert_clean_failure(run("train", "--fee", 200, "--days", 10, "--out", out, "--resume", base))
    assert not out.exists()


def test_failed_resume_does_not_touch_an_existing_out(tmp_path, base):
    out = tmp_path / "out.ckpt"
    out.write_text("precious", encoding="utf-8")
    result = run("train", "--fee", 999, "--seed", 4, "--days", 10, "--out", out, "--resume", base)
    assert_clean_failure(result)
    assert out.read_text(encoding="utf-8") == "precious"


@pytest.mark.parametrize("damage", ["missing", "truncated", "empty", "version"])
def test_bad_checkpoint(tmp_path, base, damage):
    if damage == "missing":
        base.unlink()
    elif damage == "truncated":
        base.write_bytes(base.read_bytes()[:500])
    elif damage == "empty":
        base.write_bytes(b"")
    else:
        doc = json.loads(base.read_text(encoding="utf-8"))
        doc["version"] = 99
        base.write_text(json.dumps(doc), encoding="utf-8")
    out = tmp_path / "out.ckpt"
    assert_clean_failure(run("evaluate", base))
    assert_clean_failure(run("train", "--fee", 200, "--seed", 4, "--days", 10, "--out", out,
                             "--resume", base))
    assert not out.exists()


def test_unwritable_out(tmp_path):
    out = tmp_path / "no_such_folder" / "o.ckpt"
    assert_clean_failure(run("train", "--fee", 0, "--days", 10, "--seed", 0, "--out", out))