"""The part that remembers: save/load round trips, and every kind of bad file is refused."""

import json

import numpy as np
import pytest

from shoplearn.checkpoint import FORMAT_VERSION, CheckpointError, load, save
from shoplearn.training import Settings, new_training, train


def same_bits(a, b):
    return np.ascontiguousarray(a, "<f8").tobytes() == np.ascontiguousarray(b, "<f8").tobytes()


@pytest.fixture
def saved(tmp_path):
    state = train(new_training(Settings(fee=200, seed=4, half_life=float("inf"))), 321)
    path = tmp_path / "ckpt.json"
    save(state, path)
    return state, path


def rewrite(path, edit):
    """Edit the JSON document and write it back without fixing the checksum."""
    doc = json.loads(path.read_text())
    edit(doc)
    path.write_text(json.dumps(doc))


def test_round_trip_is_exact(saved):
    state, path = saved
    back = load(path)
    assert back.settings == state.settings
    assert back.days_trained == 321
    assert same_bits(back.q, state.q)
    assert np.array_equal(back.visits, state.visits)
    assert back.env_state == state.env_state
    assert back.agent_rng_state == state.agent_rng_state


@pytest.mark.parametrize("first, second", [(1, 1), (100, 50), (73, 427), (200, 200)])
def test_resume_through_file_equals_one_run(tmp_path, first, second):
    settings = Settings(fee=100, seed=9)
    path = tmp_path / "c.json"
    save(train(new_training(settings), first), path)
    resumed = train(load(path), second)
    whole = train(new_training(settings), first + second)
    assert same_bits(resumed.q, whole.q)


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="does not exist"):
        load(tmp_path / "nope.json")


@pytest.mark.parametrize("keep", [0, 1, 10, 0.5, 0.99])
def test_truncated_file(saved, keep):
    _, path = saved
    data = path.read_bytes()
    cut = keep if isinstance(keep, int) else int(len(data) * keep)
    path.write_bytes(data[:cut])
    with pytest.raises(CheckpointError):
        load(path)


def test_binary_garbage(tmp_path):
    path = tmp_path / "g.json"
    path.write_bytes(b"\xff\xfe\x00garbage")
    with pytest.raises(CheckpointError):
        load(path)


def test_not_a_checkpoint(tmp_path):
    path = tmp_path / "other.json"
    path.write_text('{"hello": 1}')
    with pytest.raises(CheckpointError, match="not a shoplearn checkpoint"):
        load(path)


def test_unknown_version(saved):
    _, path = saved
    rewrite(path, lambda d: d.update(version=FORMAT_VERSION + 1))
    with pytest.raises(CheckpointError, match="format version"):
        load(path)


def test_edited_value_fails_checksum(saved):
    _, path = saved
    rewrite(path, lambda d: d["payload"]["q"][0].__setitem__(0, 12345.0))
    with pytest.raises(CheckpointError, match="checksum"):
        load(path)


def test_directory_instead_of_file(tmp_path):
    with pytest.raises(CheckpointError):
        load(tmp_path)


def test_save_overwrites_in_place(saved):
    state, path = saved
    later = train(state, 10)
    save(later, path)
    assert load(path).days_trained == 331
    assert [p.name for p in path.parent.iterdir()] == ["ckpt.json"]  # no temp file left


def rewrite_signed(path, edit):
    """Edit the payload and fix the checksum, as a buggy writer could: the content checks
    must still catch it."""
    import hashlib

    doc = json.loads(path.read_text())
    edit(doc["payload"])
    body = json.dumps(doc["payload"], sort_keys=True, separators=(",", ":")).encode()
    doc["sha256"] = hashlib.sha256(body).hexdigest()
    path.write_text(json.dumps(doc))


@pytest.mark.parametrize("edit", [
    lambda p: p.pop("q"),
    lambda p: p["q"].pop(),
    lambda p: p["q"][10].__setitem__(5, 1.0),          # value on an order that does not fit
    lambda p: p["q"][0].__setitem__(0, None),          # hole on a legal order
    lambda p: p["visits"][0].__setitem__(0, -1),
    lambda p: p.update(days_trained=p["days_trained"] + 1),
    lambda p: p["settings"].update(alpha=2.0),
    lambda p: p["settings"].update(fee="200"),
    lambda p: p["env_state"].update(stock=99),
    lambda p: p["agent_rng_state"].update(bit_generator="NoSuchGenerator"),
])
def test_consistent_checksum_but_bad_content(saved, edit):
    _, path = saved
    rewrite_signed(path, edit)
    with pytest.raises(CheckpointError, match="damaged"):
        load(path)
