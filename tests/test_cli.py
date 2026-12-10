"""The program as a stranger runs it: ``python -m shoplearn ...`` in a subprocess."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lab08_core import ShopParams, greedy_policy, legal_mask, score_policy
from shoplearn import GAMMA
from shoplearn.checkpoint import load

ROOT = Path(__file__).resolve().parents[1]


def run(*args, check=False):
    proc = subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, timeout=300)
    if check:
        assert proc.returncode == 0, proc.stderr
    return proc


def evaluate(path):
    proc = run("evaluate", path, check=True)
    return json.loads(proc.stdout)  # fails unless stdout is exactly one JSON value


def assert_clean_failure(proc, *words):
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr
    assert proc.stderr.strip(), "a failure must say what is wrong"
    assert len(proc.stderr.strip().splitlines()) <= 5, "the message should be short"
    for word in words:
        assert word in proc.stderr
    assert proc.stdout == ""


# --- happy path -------------------------------------------------------------------------------

def test_train_then_evaluate_reports_everything(tmp_path):
    out = tmp_path / "c.json"
    run("train", "--fee", 200, "--days", 500, "--seed", 3, "--out", out, check=True)
    report = evaluate(out)
    for key in ("days_trained", "fee", "seed", "score", "optimum", "regret", "policy",
                "q_sha256"):
        assert key in report
    assert (report["days_trained"], report["fee"], report["seed"]) == (500, 200, 3)
    assert len(report["policy"]) == 11 and all(isinstance(a, int) for a in report["policy"])
    assert report["regret"] == pytest.approx(report["optimum"] - report["score"])

    q = load(out).q
    assert q.shape == (11, 11) and np.isneginf(q[~legal_mask(ShopParams())]).all()
    expected = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    assert report["q_sha256"] == expected
    params = ShopParams(order_fixed_cost=200)
    assert report["score"] == score_policy(params, greedy_policy(q, legal_mask(params)), GAMMA)


@pytest.mark.parametrize("first, second", [(1, 299), (100, 100), (137, 63)])
def test_resume_across_sessions_is_bit_exact(tmp_path, first, second):
    whole, part = tmp_path / "whole.json", tmp_path / "part.json"
    run("train", "--fee", 150, "--days", first + second, "--seed", 8, "--epsilon", 0.3,
        "--out", whole, check=True)
    run("train", "--fee", 150, "--days", first, "--seed", 8, "--epsilon", 0.3,
        "--out", part, check=True)
    # second session: optional settings omitted, so the saved ones apply; --out == --resume
    run("train", "--fee", 150, "--days", second, "--seed", 8, "--resume", part,
        "--out", part, check=True)
    a, b = evaluate(whole), evaluate(part)
    assert a["q_sha256"] == b["q_sha256"]
    assert b["days_trained"] == first + second


def test_three_sessions_with_matching_optional_args(tmp_path):
    ck = tmp_path / "c.json"
    common = ("--fee", 0, "--seed", 2, "--alpha", 0.4, "--half-life", "inf")
    run("train", *common, "--days", 70, "--out", ck, check=True)
    run("train", *common, "--days", 70, "--resume", ck, "--out", ck, check=True)
    run("train", "--fee", 0, "--seed", 2, "--days", 60, "--resume", ck, "--out", ck,
        check=True)
    one = tmp_path / "one.json"
    run("train", *common, "--days", 200, "--out", one, check=True)
    assert evaluate(ck)["q_sha256"] == evaluate(one)["q_sha256"]


def test_same_command_same_table(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for path in (a, b):
        run("train", "--fee", 200, "--days", 400, "--seed", 1, "--out", path, check=True)
    assert evaluate(a)["q_sha256"] == evaluate(b)["q_sha256"]
    assert a.read_bytes() == b.read_bytes()


def test_compare_prints_one_json_object():
    proc = run("compare", "--fee", 200, "--days", 300, "--n-seeds", 2, check=True)
    report = json.loads(proc.stdout)
    assert (report["fee"], report["days"], report["n_seeds"]) == (200, 300, 2)
    assert isinstance(report["optimum"], float)
    routes = {r["route"]: r for r in report["routes"]}
    assert set(routes) == {"order-up-to sweep", "value iteration", "Q-learning"}
    assert routes["Q-learning"]["runs"] == 2 and routes["value iteration"]["runs"] == 1
    for r in routes.values():
        assert "regret_mean" in r and "score_sd" in r
    assert abs(routes["value iteration"]["regret_mean"]) < 1e-6


# --- failures: non-zero exit, short message, no traceback, --out untouched --------------------

@pytest.mark.parametrize("args, word", [
    (["train", "--days", 10, "--seed", 0], "--fee"),                  # missing --fee
    (["train", "--fee", 0, "--seed", 0], "--days"),
    (["train", "--fee", 0, "--days", 10], "--seed"),
    (["train", "--fee", -1, "--days", 10, "--seed", 0], "--fee"),
    (["train", "--fee", "1.5", "--days", 10, "--seed", 0], "--fee"),
    (["train", "--fee", 0, "--days", 0, "--seed", 0], "--days"),
    (["train", "--fee", 0, "--days", 10, "--seed", -2], "--seed"),
    (["train", "--fee", 0, "--days", 10, "--seed", 0, "--alpha", 0], "--alpha"),
    (["train", "--fee", 0, "--days", 10, "--seed", 0, "--alpha", 1.01], "--alpha"),
    (["train", "--fee", 0, "--days", 10, "--seed", 0, "--half-life", 0], "--half-life"),
    (["train", "--fee", 0, "--days", 10, "--seed", 0, "--half-life", "nan"], "--half-life"),
    (["train", "--fee", 0, "--days", 10, "--seed", 0, "--epsilon", -0.1], "--epsilon"),
    (["train", "--fee", 0, "--days", 10, "--seed", 0, "--epsilon", "x"], "--epsilon"),
    (["compare", "--fee", 0, "--days", 10, "--n-seeds", 1], "--n-seeds"),
    (["evaluate"], "FILE"),
    (["fly"], "fly"),
])
def test_bad_arguments(tmp_path, args, word):
    out = tmp_path / "out.json"
    proc = run(*args, *(["--out", out] if args[0] == "train" else []))
    assert_clean_failure(proc, word)
    assert not out.exists()


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "base.json"
    run("train", "--fee", 200, "--days", 150, "--seed", 4, "--out", path, check=True)
    return path


@pytest.mark.parametrize("extra, word", [
    (["--fee", 100, "--seed", 4], "--fee"),
    (["--fee", 200, "--seed", 5], "--seed"),
    (["--fee", 200, "--seed", 4, "--alpha", 0.6], "--alpha"),
    (["--fee", 200, "--seed", 4, "--half-life", "inf"], "--half-life"),
    (["--fee", 200, "--seed", 4, "--epsilon", 0.1], "--epsilon"),
])
def test_resume_mismatch(tmp_path, checkpoint, extra, word):
    out = tmp_path / "new.json"
    before = checkpoint.read_bytes()
    proc = run("train", "--days", 10, *extra, "--resume", checkpoint, "--out", out)
    assert_clean_failure(proc, word, "match")
    assert not out.exists()
    # and with --out equal to --resume, the checkpoint is left as it was
    proc = run("train", "--days", 10, *extra, "--resume", checkpoint, "--out", checkpoint)
    assert proc.returncode != 0
    assert checkpoint.read_bytes() == before


def damage(path, how):
    data = path.read_bytes()
    if how == "missing":
        path.unlink()
    elif how == "empty":
        path.write_bytes(b"")
    elif how == "truncated":
        path.write_bytes(data[: len(data) // 2])
    elif how == "flipped":
        doc = json.loads(data)
        doc["payload"]["days_trained"] += 1
        path.write_text(json.dumps(doc))
    elif how == "version":
        doc = json.loads(data)
        doc["version"] = 99
        path.write_text(json.dumps(doc))
    elif how == "foreign":
        path.write_text("[1, 2, 3]")


@pytest.mark.parametrize("how, word", [
    ("missing", "does not exist"), ("empty", "damaged"), ("truncated", "damaged"),
    ("flipped", "damaged"), ("version", "version"), ("foreign", "not a shoplearn"),
])
def test_bad_checkpoint(tmp_path, checkpoint, how, word):
    damage(checkpoint, how)
    assert_clean_failure(run("evaluate", checkpoint), word)
    out = tmp_path / "out.json"
    proc = run("train", "--fee", 200, "--days", 5, "--seed", 4, "--resume", checkpoint,
               "--out", out)
    assert_clean_failure(proc, word)
    assert not out.exists()


def test_unwritable_out(tmp_path):
    proc = run("train", "--fee", 0, "--days", 5, "--seed", 0,
               "--out", tmp_path / "no" / "such" / "dir.json")
    assert_clean_failure(proc, "cannot write")
