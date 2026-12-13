"""Unit tests for EMBC Phase 3 (Step 1) velocity and attention-horizon ablation."""

from __future__ import annotations

import hashlib
import io
import json
import math
import urllib.error
from types import SimpleNamespace

import numpy as np
import torch

from benchmarks.pareto_mc.context_c4 import ContextLikelihood
from benchmarks.pareto_mc.embc_velocity import (
    ARM_SPECS,
    BATCH,
    DT_BATCH,
    VelocityContextHead,
    VelocityContextLikelihood,
    _download_zenodo_file,
    _fdsi_member_relpath,
    _predict_ref_p2,
    _should_extract_fdsi_member,
    compute_kinematics,
    predict_velocity,
)


def _synthetic_events(n_units: int = 3, n_batches: int = 12, seed: int = 0):
    rng = np.random.default_rng(seed)
    feats, times, units, prims = [], [], [], []
    for b in range(n_batches):
        for u in range(n_units):
            k = int(rng.integers(1, 6))
            ts = np.sort(rng.choice(np.arange(BATCH), size=k, replace=False)) + b * BATCH
            feats.append(rng.normal(0.0, 0.5, size=(k, 22)).astype(np.float32))
            times.append(ts.astype(np.int32))
            units.append(np.full(k, u, dtype=np.int16))
            prims.append(rng.random(k) > 0.8)
    events = dict(
        features=np.concatenate(feats),
        time=np.concatenate(times),
        unit=np.concatenate(units),
        primary=np.concatenate(prims),
        record=dict(
            calibration=SimpleNamespace(spikes=np.empty((0, n_units))),
            config=SimpleNamespace(batch_size=BATCH, ext_fact=0),
        ),
    )
    t_grid = np.arange(n_batches, dtype=np.float64) * DT_BATCH
    q = (0.5 * (1.0 - np.cos(2.0 * math.pi * 0.2 * t_grid))).astype(np.float32)
    return events, q


def test_causal_kinematics_no_future_leakage_and_exact_slope():
    # Constant velocity ramp: q(t) = 0.25 * t
    t_arr = np.arange(30, dtype=np.float64) * DT_BATCH
    q_ramp = 0.25 * t_arr
    kin = compute_kinematics(q_ramp, "multiscale5")
    assert kin.shape == (30, 5)
    expected_v = np.arcsinh(0.25 / 0.20)
    assert np.allclose(kin[6:, 1], expected_v, atol=1e-5)
    assert np.allclose(kin[21:, 2], expected_v, atol=1e-5)
    assert np.allclose(kin[6:, 3], abs(expected_v), atol=1e-5)
    assert np.allclose(kin[10:, 4], 0.0, atol=1e-5)

    # Perturbing future q[15:] must not affect kin[:15]
    q_mod = q_ramp.copy()
    q_mod[15:] += 10.0
    kin_mod = compute_kinematics(q_mod, "multiscale5")
    assert np.array_equal(kin[:15], kin_mod[:15])


def test_untrained_reproduces_pareto_prior_exactly():
    events, q = _synthetic_events()
    expected = np.where(events["primary"], math.log(9.0), -math.log(9.0)).astype(np.float32)
    for arm, spec in ARM_SPECS.items():
        model = VelocityContextLikelihood(**spec)
        logits = predict_velocity(model, events, q, device="cpu")
        assert np.allclose(logits, expected, atol=1e-5), f"Init mismatch in {arm}"


def test_strict_causality_and_unit_independence():
    events, q = _synthetic_events(n_units=3, n_batches=10, seed=7)
    for arm, spec in ARM_SPECS.items():
        torch.manual_seed(11)
        model = VelocityContextLikelihood(**spec)
        # Randomize output & FiLM weights so model is non-trivial
        for p in model.parameters():
            nn_val = torch.randn_like(p) * 0.15
            p.data.copy_(nn_val)

        base = predict_velocity(model, events, q, device="cpu")

        # 1. Perturb future batches >= 6 (both features and posture q)
        ev_fut = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in events.items()}
        mask_fut = ev_fut["time"] >= 6 * BATCH
        ev_fut["features"][mask_fut] += 2.5
        q_fut = q.copy()
        q_fut[6:] = 1.0 - q_fut[6:]
        out_fut = predict_velocity(model, ev_fut, q_fut, device="cpu")
        assert np.allclose(base[~mask_fut], out_fut[~mask_fut], atol=1e-5), f"Future leak in {arm}"

        # 2. Perturb unit 1 only; units 0 and 2 must remain identical
        ev_u = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in events.items()}
        u1 = ev_u["unit"] == 1
        ev_u["features"][u1] += 3.0
        out_u = predict_velocity(model, ev_u, q, device="cpu")
        assert np.allclose(base[~u1], out_u[~u1], atol=1e-5), f"Cross-unit leak in {arm}"


def test_batched_open_loop_equals_online_streaming_head():
    events, q = _synthetic_events(n_units=3, n_batches=32, seed=42)
    for arm, spec in ARM_SPECS.items():
        torch.manual_seed(3)
        model = VelocityContextLikelihood(**spec)
        for p in model.parameters():
            p.data.copy_(torch.randn_like(p) * 0.12)

        batched = predict_velocity(model, events, q, device="cpu")

        # Stream batch by batch through VelocityContextHead
        owner = SimpleNamespace(
            config=SimpleNamespace(batch_size=BATCH, ext_fact=0),
            state_trace=[],
            current_index=-1,
            last_event=None,
        )
        head = VelocityContextHead(model, owner, units=3, device="cpu")
        streamed = np.zeros_like(batched)
        for b in range(len(q)):
            sel = (events["time"] >= b * BATCH) & (events["time"] < (b + 1) * BATCH)
            owner.current_index = b
            owner.state_trace.append([float(q[b]), -4.0, 0.0])
            owner.last_event = dict(
                features=events["features"][sel],
                time=(events["time"][sel] - b * BATCH).astype(np.int32),
                unit=events["unit"][sel],
                primary=events["primary"][sel],
            )
            out_b = head(
                torch.from_numpy(owner.last_event["features"]),
                torch.from_numpy(owner.last_event["primary"]),
            ).numpy()
            streamed[sel] = out_b

        max_diff = float(np.max(np.abs(batched - streamed)))
        assert max_diff < 1e-4, f"Streaming mismatch in {arm}: max_diff={max_diff}"


def test_selective_zenodo_extractor_forbids_sub05_and_bulk_outputs():
    # Allowed sub-01..03 training data & configs
    assert _should_extract_fdsi_member(
        "fdsi-data", "fdsi_benchmark/data/sub-01/noisy/sub-01_FDSI_ramp5s_snr20dB_emg.npz"
    )
    assert _should_extract_fdsi_member(
        "fdsi-data", "fdsi_benchmark/data/sub-03/clean/sub-03_FDSI_ramp5s_spikes.npz"
    )
    assert _should_extract_fdsi_member(
        "fdsi-data", "fdsi_benchmark/data/sub-02/clean/sub-02_FDSI_ramp5s_angle.npz"
    )
    assert _should_extract_fdsi_member(
        "fdsi-outputs",
        "fdsi_benchmark/outputs/calibration/sub-02/sub-02_FDSI_ramp5s_snr20dB_cbss.pkl",
    )
    assert _should_extract_fdsi_member(
        "fdsi-outputs",
        "fdsi_benchmark/outputs/adaptation/sub-01/lr_fixed/tpe_pareto/"
        "sub-01_FDSI_ramp5s_snr20dB_adapt_lr_fixed_tpe_pareto_config.yaml",
    )
    # Forbidden: sub-05, sub-04, clean EMG, and multi-GB adaptation .pkl outputs
    assert not _should_extract_fdsi_member(
        "fdsi-data", "fdsi_benchmark/data/sub-05/noisy/sub-05_FDSI_ramp5s_snr20dB_emg.npz"
    )
    assert not _should_extract_fdsi_member(
        "fdsi-outputs",
        "fdsi_benchmark/outputs/calibration/sub-05/sub-05_FDSI_ramp5s_snr20dB_cbss.pkl",
    )
    assert not _should_extract_fdsi_member(
        "fdsi-data", "fdsi_benchmark/data/sub-01/clean/sub-01_FDSI_ramp5s_emg.npz"
    )
    assert not _should_extract_fdsi_member(
        "fdsi-outputs",
        "fdsi_benchmark/outputs/adaptation/sub-01/lr_fixed/tpe_pareto/"
        "sub-01_FDSI_ramp5s_snr20dB_adapt_lr_fixed_tpe_pareto.pkl",
    )
    assert (
        _fdsi_member_relpath("fdsi_benchmark/data/sub-01/noisy/x_emg.npz")
        == "data/sub-01/noisy/x_emg.npz"
    )
    assert _fdsi_member_relpath("data/sub-01/noisy/x_emg.npz") == "data/sub-01/noisy/x_emg.npz"


def test_zenodo_single_stream_resume_and_429_retry(tmp_path, monkeypatch):
    payload = b"0123456789abcdef" * 1024
    digest = hashlib.md5(payload).hexdigest()
    meta = json.dumps(
        {
            "files": [
                {
                    "key": "dummy.zip",
                    "size": len(payload),
                    "checksum": f"md5:{digest}",
                    "links": {"self": "https://zenodo.org/files/dummy.zip"},
                }
            ]
        }
    ).encode()
    calls = {"stream": 0}

    class _Resp(io.BytesIO):
        def __init__(self, data: bytes, status: int = 200):
            super().__init__(data)
            self.status = status

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=60):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "/api/records/" in url:
            return _Resp(meta, 200)
        calls["stream"] += 1
        if calls["stream"] == 1:
            # Deliver first half then drop stream
            return _Resp(payload[: len(payload) // 2], 200)
        if calls["stream"] == 2:
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)
        rng = req.get_header("Range")
        assert rng == f"bytes={len(payload) // 2}-{len(payload) - 1}"
        return _Resp(payload[len(payload) // 2 :], 206)

    monkeypatch.setattr("benchmarks.pareto_mc.embc_velocity.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("benchmarks.pareto_mc.embc_velocity.time.sleep", lambda _s: None)
    out = _download_zenodo_file("999", tmp_path)
    assert out.read_bytes() == payload
    assert calls["stream"] == 3


def test_predict_ref_p2_runs_under_no_grad():
    events, q = _synthetic_events(n_units=2, n_batches=6, seed=1)
    model = ContextLikelihood("setrec", features=24)
    assert any(p.requires_grad for p in model.parameters())
    logits = _predict_ref_p2(model, events, q, device="cpu")
    assert logits.shape == (len(events["time"]),)
    assert logits.dtype == np.float32
