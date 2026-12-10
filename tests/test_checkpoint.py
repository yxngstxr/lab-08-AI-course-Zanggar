"""The checkpoint file: exact round trip, and every kind of bad file is refused."""

import json

import numpy as np
import pytest

from shoplearn import checkpoint
from shoplearn.errors import CheckpointError
from shoplearn.training import Settings, new_session, run_days


@pytest.fixture
def saved(tmp_path):
    ts = new_session(Settings(fee=250, seed=4, alpha=0.7, half_life=float("inf"), epsilon=0.3))
    run_days(ts, 345)
    path = tmp_path / "run.ckpt"
    checkpoint.save(ts, str(path))
    return ts, path


def test_round_trip_keeps_every_bit(saved):
    ts, path = saved
    back = checkpoint.load(str(path))
    assert back.settings == ts.settings
    assert back.days_trained == 345
    assert back.q.tobytes() == ts.q.tobytes()  # includes the -inf entries
    assert back.visits.tobytes() == ts.visits.tobytes()
    assert back.env.get_state() == ts.env.get_state()
    assert back.agent_rng.bit_generator.state == ts.agent_rng.bit_generator.state


def test_saving_leaves_no_temporary_files(saved):
    _, path = saved
    assert [p.name for p in path.parent.iterdir()] == ["run.ckpt"]


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        checkpoint.load(str(tmp_path / "nope.ckpt"))


@pytest.mark.parametrize("fraction", [0.0, 0.1, 0.5, 0.9, 0.999])
def test_truncated_file(saved, fraction):
    _, path = saved
    data = path.read_bytes()
    path.write_bytes(data[: int(len(data) * fraction)])
    with pytest.raises(CheckpointError):
        checkpoint.load(str(path))


def test_garbage_bytes(saved):
    _, path = saved
    path.write_bytes(b"\x00\xff\xfe not a checkpoint")
    with pytest.raises(CheckpointError):
        checkpoint.load(str(path))


def _edit(path, change):
    doc = json.loads(path.read_text(encoding="utf-8"))
    change(doc)
    path.write_text(json.dumps(doc), encoding="utf-8")


def test_unknown_format_version(saved):
    _, path = saved
    _edit(path, lambda d: d.update(version=2))
    with pytest.raises(CheckpointError, match="version"):
        checkpoint.load(str(path))


def test_other_json_file(saved):
    _, path = saved
    path.write_text('{"hello": "world"}', encoding="utf-8")
    with pytest.raises(CheckpointError, match="not a shoplearn checkpoint"):
        checkpoint.load(str(path))


def test_edited_payload_fails_checksum(saved):
    _, path = saved
    _edit(path, lambda d: d["payload"].update(days_trained=1))
    with pytest.raises(CheckpointError, match="checksum"):
        checkpoint.load(str(path))


def test_bad_payload_with_matching_checksum_is_still_refused(saved):
    """Even a self-consistent file is checked field by field."""
    _, path = saved

    def break_q(d):
        d["payload"]["q"]["shape"] = [3, 3]
        d["sha256"] = checkpoint._payload_hash(d["payload"])

    _edit(path, break_q)
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(str(path))


def test_failed_save_leaves_old_file_untouched(saved, monkeypatch):
    ts, path = saved
    before = path.read_bytes()

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(checkpoint.os, "replace", boom)
    run_days(ts, 10)
    with pytest.raises(OSError):
        checkpoint.save(ts, str(path))
    assert path.read_bytes() == before
    assert [p.name for p in path.parent.iterdir()] == ["run.ckpt"]


def test_q_holds_minus_inf_on_orders_that_do_not_fit(saved):
    ts, _ = saved
    assert np.isneginf(ts.q[~ts.mask]).all()
    assert np.isfinite(ts.q[ts.mask]).all()