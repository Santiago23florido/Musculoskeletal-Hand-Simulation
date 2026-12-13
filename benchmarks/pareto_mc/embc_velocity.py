"""EMBC 2027 Phase 3 (Step 1): Velocity representation vs self-attention horizon ablation.

Isolates why frozen ``setrec24`` tied L2 on fast out-of-distribution ``triangular-ramp3s``
(13.3 deg/s, half-period 3 s) despite beating L2 by +4.02 pp on ``sinusoid-0.1Hz``
(12.6 deg/s, half-period 5 s). Diagnostics showed:
  1. Legacy 1-step unsigned speed ``|q_t - q_{t-1}|/0.1s`` is noise-dominated and ignored
     by P3 (input weight norm 0.396, rank 24/25) and absent from the GRU summary.
  2. Legacy 2-s displacement ``dq_2s = q_t - q_{t-20}`` is the #1 largest input weight in
     P3's GRU (norm 5.316), but aliases across 3-s ramp corners (wrong sign 30.8% of the
     time, magnitude 1.65x outside training).

This module implements a self-contained 2x2 factorial screening pipeline designed for HPC
execution (Mesogip ENSTA-l40s) without modifying any frozen module or sealed output:

  - ``setrec24_ctrl``    : exact setrec24 architecture (1 prev batch, legacy [q, dq_2s],
                           FiLM(h_{t-1})) trained on the exact same neutral trajectories.
  - ``setrec_vel``       : 1 prev batch + causal multi-scale OLS kinematics (0.5 s & 2.0 s
                           slopes, smooth speed, 0.3 s acceleration, asinh-compressed) fed
                           to candidates, GRU, and zero-lag velocity FiLM([h_{t-1}, kin_t]).
  - ``setrec_attn3``     : 2 prev batches (t-2, t-1, t = 300 ms) + legacy [q, dq_2s].
  - ``setrec_vel_attn3`` : both wider attention (300 ms) and multi-scale velocity GRU/FiLM.
  - ``setrec24_ref``     : frozen P2 setrec24 reference (trained on all 420 P2 trajectories).

Subcommands:
  - ``fetch-fdsi-train``      : downloads FDSI Zenodo archives to node-local /tmp, verifies
                                checksums, and extracts ONLY sub-01..03 training data and
                                calibrations (never sub-05), cleaning /tmp immediately.
  - ``build-cluster-dataset`` : generates 180 neutral training trajectories on sub-01..03
                                (Pareto open + L2 seed0 + L2 seed2 no-mem) and 20+20 sub-04
                                validation trajectories with exact calibration-lag labels.
  - ``train`` / ``select`` / ``eval-sub04`` / ``eval-ood-diag`` / ``profile-latency``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import closed_context as cc
from . import embc_neuromotion as nm
from .backbone import replay
from .common import (
    DATA,
    OUTPUT,
    TRAIN,
    VALIDATION,
    guard,
    now,
    records,
    reference,
    sha256,
    stub,
    write_new,
)
from .context_c4 import BATCH, BUDGET, CHUNK, Layout, load_context
from .data import load_record
from .embc_cluster import attach_component_timers, make_nomem_settings
from .events import label_events
from .memory_experiment import SEEDS, objective_value, read
from .memory_loop import MemoryConfig, make_memory_adapter
from .observer import load_observer
from .posture_c4 import LAG_BATCHES, hold_calibration, l2_paths
from .posture_c4 import key as posture_key
from .train_likelihood import decode_record, labelled, quick_scores

FOLDER = OUTPUT / "EMBC_step1_velocity"
CLUSTER_BUNDLE = Path(os.environ.get("EMBC_STEP1_BUNDLE_DIR", FOLDER / "cluster_bundle")).resolve()
MANIFEST_PATH = CLUSTER_BUNDLE / "manifest.json"
FDSI_TRAIN_DATA = Path(os.environ.get("EMBC_STEP1_FDSI_DIR", DATA)).resolve()
P2_FOLDER = OUTPUT / "P2_context_c4"

FS = 2048
DT_BATCH = BATCH / FS  # ~0.099609375 s
VEL_SCALE = 0.20  # 8 deg/s (fastest training ramp5s) in normalized [0, 1] units/s
CLUSTER_EPOCHS = 5  # 180 trajectories x 5 epochs = 900 traj-epochs (~4 min/seed on L40S)
BOOTSTRAP = 2000

EDGES_1 = (1, 2, 3, 4, 6, 9, 13, 19, 28, 41, 61, 91, 136, 204, 300)
EDGES_2 = (1, 2, 3, 4, 6, 9, 13, 19, 28, 41, 61, 91, 136, 204, 300, 410, 520)

ARM_SPECS: dict[str, dict] = {
    "setrec24_ctrl": dict(
        prev_batches=1,
        kinematics="legacy2",
        film_current_kin=False,
    ),
    "setrec_vel": dict(
        prev_batches=1,
        kinematics="multiscale5",
        film_current_kin=True,
    ),
    "setrec_attn3": dict(
        prev_batches=2,
        kinematics="legacy2",
        film_current_kin=False,
    ),
    "setrec_vel_attn3": dict(
        prev_batches=2,
        kinematics="multiscale5",
        film_current_kin=True,
    ),
}
TRAINABLE_ARMS = tuple(ARM_SPECS.keys())
ALL_ARMS = ("setrec24_ref",) + TRAINABLE_ARMS


# --------------------------------------------------------------------------------------
# 1. Strictly causal multi-scale kinematics from C1 blind posture q[0..t]
# --------------------------------------------------------------------------------------


def _causal_ols_slope(q: np.ndarray, window: int, dt: float = DT_BATCH) -> np.ndarray:
    """Strictly causal linear-regression slope over the last <= window batches.

    At index t, uses ONLY q[max(0, t - window + 1) : t + 1]. For window=6 (0.5 s),
    OLS slope has 2.8x lower noise variance than the 2-point difference (q[t]-q[t-5])/0.5.
    """
    q = np.asarray(q, dtype=np.float64)
    n = len(q)
    out = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return out
    x_full = np.arange(window, dtype=np.float64) - 0.5 * (window - 1)
    w_full = x_full / (float(np.dot(x_full, x_full)) * dt)
    prefix_end = min(window - 1, n)
    for t in range(1, prefix_end):
        seg = q[: t + 1]
        x = np.arange(t + 1, dtype=np.float64) - 0.5 * t
        out[t] = float(np.dot(x, seg) / (float(np.dot(x, x)) * dt))
    if n >= window:
        windows = np.lib.stride_tricks.sliding_window_view(q, window)
        out[window - 1 :] = windows @ w_full
    return out


def compute_kinematics(q: np.ndarray, mode: str) -> np.ndarray:
    """Compute strictly causal per-batch kinematic features from blind posture q[0..T-1].

    Modes:
      - ``legacy2``     : [q_t, q_t - q_{max(t-20, 0)}] (exact P2/P3 features).
      - ``multiscale5`` : [q_t, asinh(v_0.5s/s0), asinh(v_2.0s/s0),
                           asinh(|v_0.5s|/s0), asinh(accel_0.3s/s0)] where v_0.5s and
                           v_2.0s are causal OLS slopes (6 and 21 batches), accel_0.3s is
                           v_0.5s[t] - v_0.5s[max(t-3, 0)], and s0 = 0.20 /s (8 deg/s).
    """
    q = np.asarray(q, dtype=np.float64)
    idx = np.arange(len(q))
    if mode == "legacy2":
        disp = q - q[np.maximum(idx - LAG_BATCHES, 0)]
        return np.column_stack([q, disp]).astype(np.float32)
    if mode == "multiscale5":
        v_fast = _causal_ols_slope(q, window=6, dt=DT_BATCH)
        v_slow = _causal_ols_slope(q, window=21, dt=DT_BATCH)
        speed = np.abs(v_fast)
        accel = v_fast - v_fast[np.maximum(idx - 3, 0)]
        cols = [
            q,
            np.arcsinh(v_fast / VEL_SCALE),
            np.arcsinh(v_slow / VEL_SCALE),
            np.arcsinh(speed / VEL_SCALE),
            np.arcsinh(accel / VEL_SCALE),
        ]
        return np.column_stack(cols).astype(np.float32)
    raise ValueError(f"Unknown kinematics mode: {mode!r}")


def kinematics_dim(mode: str) -> int:
    return 2 if mode == "legacy2" else 5 if mode == "multiscale5" else -1


# --------------------------------------------------------------------------------------
# 2. Generalized Attention + Velocity-Aware GRU/FiLM Context Head
# --------------------------------------------------------------------------------------


class MultiBatchBiasedAttention(nn.Module):
    """Pre-norm multi-head attention: queries are batch t; keys/values are [t-P..t-1, t]."""

    def __init__(self, width: int, heads: int, num_buckets: int):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.output = nn.Linear(width, width)
        self.bias = nn.Embedding(num_buckets, heads)
        nn.init.zeros_(self.bias.weight)
        self.feed = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )

    def forward(
        self,
        x: torch.Tensor,
        previous: torch.Tensor,
        bucket: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        s, k, w = x.shape
        h, d = self.heads, w // self.heads
        normed = self.norm(x)
        q = self.query(normed).view(s, k, h, d).transpose(1, 2)
        both = torch.cat([previous, normed], dim=1)
        tot_k = both.shape[1]
        key_, value = self.key_value(both).view(s, tot_k, 2, h, d).permute(2, 0, 3, 1, 4)
        scores = q @ key_.transpose(-1, -2) / math.sqrt(d) + self.bias(bucket).permute(0, 3, 1, 2)
        scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
        weights = torch.nan_to_num(scores.softmax(-1))
        mixed = weights @ value
        x = x + self.output(mixed.transpose(1, 2).reshape(s, k, w))
        return x + self.feed(x)


class VelocityContextLikelihood(nn.Module):
    """Residual log-odds head over Pareto prior with configurable attention horizon & kinematics.

    Zero-initialized at both FiLM and output linear layers so the untrained network
    reproduces the Pareto prior exactly.
    """

    def __init__(
        self,
        *,
        prev_batches: int = 1,
        kinematics: str = "multiscale5",
        film_current_kin: bool = True,
        base_features: int = 22,
        width: int = 32,
        heads: int = 4,
        layers: int = 2,
        bound: float = 4.0,
    ):
        super().__init__()
        if prev_batches not in (1, 2):
            raise ValueError(f"prev_batches must be 1 or 2, got {prev_batches}")
        kin_dim = kinematics_dim(kinematics)
        if kin_dim <= 0:
            raise ValueError(f"Unsupported kinematics mode: {kinematics!r}")
        edges = EDGES_1 if prev_batches == 1 else EDGES_2
        features = base_features + kin_dim
        self.spec = dict(
            prev_batches=prev_batches,
            kinematics=kinematics,
            film_current_kin=bool(film_current_kin),
            base_features=base_features,
            width=width,
            heads=heads,
            layers=layers,
            bound=bound,
        )
        self.register_buffer("edges", torch.tensor(edges, dtype=torch.int32), persistent=False)
        self.embed = nn.Sequential(
            nn.Linear(features + 1, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.blocks = nn.ModuleList(
            MultiBatchBiasedAttention(width, heads, len(edges) + 1) for _ in range(layers)
        )
        self.gru = nn.GRU(2 * width + 1 + kin_dim, width, batch_first=True)
        film_in = width + kin_dim if film_current_kin else width
        self.film = nn.Linear(film_in, 2 * width)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @property
    def prev_batches(self) -> int:
        return int(self.spec["prev_batches"])

    @property
    def kinematics_mode(self) -> str:
        return str(self.spec["kinematics"])

    def forward(
        self,
        chunk: dict[str, torch.Tensor],
        hidden: torch.Tensor | None = None,
        history: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, valid = chunk["x"], chunk["valid"]
        m, c, k, _ = x.shape
        p = self.prev_batches
        w = self.spec["width"]
        e = self.embed(torch.cat([x.clamp(-6, 6), chunk["offset"][..., None]], dim=-1))
        pe = self.embed(torch.cat([chunk["px"].clamp(-6, 6), chunk["poffset"][..., None]], dim=-1))

        if hidden is None:
            hidden = torch.zeros(1, m, w, device=x.device, dtype=e.dtype)
        mask = valid[..., None].float()
        count = mask.sum(dim=2)
        mean = (e * mask).sum(dim=2) / count.clamp_min(1.0)
        peak = e.masked_fill(~valid[..., None], -1e4).amax(dim=2) * (count > 0)
        kin = chunk["kin"]
        summary = torch.cat([mean, peak, torch.log1p(count) / 4.0, kin], dim=-1)
        states, _ = self.gru(summary, hidden)
        context = torch.cat([hidden.transpose(0, 1), states[:, :-1]], dim=1)
        if not history:
            context = torch.zeros_like(context)
        film_in = torch.cat([context, kin], dim=-1) if self.spec["film_current_kin"] else context
        gamma, beta = self.film(film_in).chunk(2, dim=-1)
        e = e * (1.0 + gamma[:, :, None]) + beta[:, :, None]
        next_hidden = states[:, -1:].transpose(0, 1).contiguous()

        dt = (chunk["time"][..., :, None] - chunk["keys_time"][..., None, :]).abs()
        bucket = torch.bucketize(dt, self.edges, right=True).view(m * c, k, (p + 1) * k)
        keys_valid = chunk["keys_valid"].view(m * c, (p + 1) * k)
        prior = ((chunk["primary"].float() * 2.0 - 1.0) * math.log(9.0)).view(m * c, k)

        y = e.reshape(m * c, k, w)
        prev_flat = pe.reshape(m * c, p * k, w)
        for block in self.blocks:
            y = block(y, prev_flat, bucket, keys_valid)
        logits = prior + self.spec["bound"] * self.head(y).squeeze(-1).tanh()
        return logits.view(m, c, k), next_hidden


def load_velocity_model(path: Path) -> VelocityContextLikelihood:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = VelocityContextLikelihood(**saved["spec"])
    model.load_state_dict(saved["model"])
    return model.eval()


# --------------------------------------------------------------------------------------
# 3. Chunking, Open-Loop Prediction, and Exact Online Streaming Head
# --------------------------------------------------------------------------------------


def chunks_for(layout: Layout, prev_batches: int, heads: int = 4) -> list[tuple[int, int]]:
    width = (layout.index >= 0).sum(2).max(0)
    a, ranges = 0, []
    mult = prev_batches + 1
    while a < layout.batches:
        b = a + 1
        while b < min(a + CHUNK, layout.batches):
            k = int(width[max(a - prev_batches, 0) : b + 1].max())
            if layout.units * (b + 1 - a) * k * mult * k * heads > BUDGET:
                break
            b += 1
        ranges.append((a, b))
        a = b
    return ranges


def build_values(events: dict, q: np.ndarray, kinematics_mode: str) -> tuple:
    kin = compute_kinematics(q, kinematics_mode)
    batch_idx = np.asarray(events["time"], dtype=np.int64) // BATCH
    x_full = np.ascontiguousarray(
        np.concatenate([np.asarray(events["features"], dtype=np.float32), kin[batch_idx]], axis=1),
        dtype=np.float32,
    )
    offset = ((np.asarray(events["time"], dtype=np.int64) % BATCH) / BATCH).astype(np.float32)
    primary = np.asarray(events["primary"], dtype=bool)
    return x_full, offset, primary, kin


def build_chunk_tensors(
    layout: Layout,
    values: tuple,
    a: int,
    b: int,
    prev_batches: int,
    device: str | torch.device,
) -> dict:
    x_full, offset, primary, kin = values
    c_len = b - a
    width = max(int((layout.index[:, max(a - prev_batches, 0) : b] >= 0).sum(2).max(initial=0)), 1)
    index = layout.index[:, a:b, :width]
    valid = index >= 0
    safe = index.clip(0)
    m = index.shape[0]
    time_cur = np.rint(offset[safe] * BATCH).astype(np.int32)

    px_list, poff_list, pt_list, pvalid_list = [], [], [], []
    for lag in range(prev_batches, 0, -1):
        prev_idx = np.full_like(index, -1)
        for col in range(c_len):
            src_batch = a + col - lag
            if src_batch >= 0:
                prev_idx[:, col] = layout.index[:, src_batch, :width]
        pv = prev_idx >= 0
        ps = prev_idx.clip(0)
        px_list.append(x_full[ps] * pv[..., None])
        poff_list.append(offset[ps] * pv)
        pt_list.append(np.rint(offset[ps] * BATCH).astype(np.int32) - lag * BATCH)
        pvalid_list.append(pv)

    arrays = dict(
        x=x_full[safe] * valid[..., None],
        offset=offset[safe] * valid,
        primary=primary[safe] & valid,
        valid=valid,
        px=np.concatenate(px_list, axis=2),
        poffset=np.concatenate(poff_list, axis=2),
        time=time_cur,
        keys_time=np.concatenate(pt_list + [time_cur], axis=2),
        keys_valid=np.concatenate(pvalid_list + [valid], axis=2),
        kin=np.broadcast_to(kin[a:b], (m, c_len, kin.shape[1])),
    )
    chunk = {n: torch.from_numpy(np.ascontiguousarray(v)).to(device) for n, v in arrays.items()}
    chunk["index"], chunk["valid_np"] = index, valid
    return chunk


@torch.no_grad()
def predict_velocity(
    model: VelocityContextLikelihood,
    events: dict,
    q: np.ndarray,
    device: str | torch.device = "cpu",
    *,
    history: bool = True,
) -> np.ndarray:
    model = model.to(device).eval()
    values = build_values(events, q, model.kinematics_mode)
    layout = Layout(events, len(values[3]))
    logits = np.zeros(len(values[0]), dtype=np.float32)
    hidden = None
    p = model.prev_batches
    for a, b in chunks_for(layout, p, heads=model.spec["heads"]):
        chunk = build_chunk_tensors(layout, values, a, b, p, device)
        out, hidden = model(chunk, hidden, history=history)
        valid = chunk["valid_np"]
        logits[chunk["index"][valid]] = out.cpu().numpy()[valid]
    return logits


class VelocityContextHead:
    """Streaming online head for VelocityContextLikelihood inside ClosedLoop/MemoryLoop."""

    def __init__(self, model: VelocityContextLikelihood, owner, units: int, *, device="cpu"):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.owner = owner
        self.units = int(units)
        self.prev_batches = model.prev_batches
        self.kinematics_mode = model.kinematics_mode
        self.kin_dim = kinematics_dim(self.kinematics_mode)
        self.hidden: torch.Tensor | None = None
        self.history: list[dict] = []
        self.q_history: list[float] = []

    def is_identity(self) -> bool:
        return False

    def _cells(self, unit: np.ndarray, n: int) -> tuple[np.ndarray, int]:
        counts = np.bincount(unit, minlength=self.units) if n else np.zeros(self.units, int)
        width = int(counts.max(initial=0))
        index = np.full((self.units, max(width, 1)), -1)
        for j in range(self.units):
            idx = np.flatnonzero(unit == j)
            index[j, : len(idx)] = idx
        return index, width

    @staticmethod
    def _pad(array: np.ndarray, width: int, fill=0) -> np.ndarray:
        extra = width - array.shape[1]
        if extra <= 0:
            return array[:, :width]
        shape = (array.shape[0], extra) + array.shape[2:]
        return np.concatenate([array, np.full(shape, fill, dtype=array.dtype)], axis=1)

    @torch.no_grad()
    def __call__(self, features: torch.Tensor, primary: torch.Tensor) -> torch.Tensor:
        owner = self.owner
        event, index, trace = owner.last_event, owner.current_index, owner.state_trace
        if len(trace) != index + 1 or owner.config.batch_size != BATCH:
            raise AssertionError("Head called out of step with the loop")
        x22 = np.asarray(event["features"], dtype=np.float32)
        if x22.shape != tuple(features.shape):
            raise AssertionError("Head features differ from the recorded event")

        self.q_history.append(float(trace[-1][0]))
        q_win = np.asarray(self.q_history[-25:], dtype=np.float64)
        kin_t = compute_kinematics(q_win, self.kinematics_mode)[-1]
        f_dim = 22 + self.kin_dim

        n = len(x22)
        pad = owner.config.ext_fact if index == 0 else 0
        time_arr = np.asarray(event["time"], dtype=np.int64) + index * BATCH + pad
        if n and (time_arr.min() < index * BATCH or time_arr.max() >= (index + 1) * BATCH):
            raise AssertionError("Candidate outside its batch")
        if n:
            x_full = np.concatenate([x22, np.broadcast_to(kin_t, (n, self.kin_dim))], 1).astype(
                np.float32
            )
            offset = ((time_arr % BATCH) / BATCH).astype(np.float32)
            prim = np.asarray(event["primary"], dtype=bool)
        else:
            x_full = np.zeros((1, f_dim), np.float32)
            offset = np.zeros(1, np.float32)
            prim = np.asarray([False])

        cells, width = self._cells(np.asarray(event["unit"]), n)
        k = max([width, 1] + [h["width"] for h in self.history])
        cells = self._pad(cells, k, -1)
        valid, safe = cells >= 0, cells.clip(0)
        x = x_full[safe] * valid[..., None]
        off = offset[safe]
        t_cur = np.rint(off * BATCH).astype(np.int32)

        px_list, poff_list, pt_list, pvalid_list = [], [], [], []
        missing = self.prev_batches - len(self.history)
        slots = [None] * missing + list(self.history)
        for slot_i, slot in enumerate(slots):
            lag = self.prev_batches - slot_i
            if slot is None:
                px_list.append(np.zeros((self.units, k, f_dim), np.float32))
                poff_list.append(np.zeros((self.units, k), np.float32))
                pt_list.append(np.full((self.units, k), -lag * BATCH, np.int32))
                pvalid_list.append(np.zeros((self.units, k), bool))
            else:
                pv = self._pad(slot["valid"], k, False)
                po = self._pad(slot["offset"], k)
                px_list.append(self._pad(slot["x"], k) * pv[..., None])
                poff_list.append(po * pv)
                pt_list.append(np.rint(po * BATCH).astype(np.int32) - lag * BATCH)
                pvalid_list.append(pv)

        arrays = dict(
            x=x,
            offset=off * valid,
            primary=prim[safe] & valid,
            valid=valid,
            px=np.concatenate(px_list, axis=1),
            poffset=np.concatenate(poff_list, axis=1),
            time=t_cur,
            keys_time=np.concatenate(pt_list + [t_cur], axis=1),
            keys_valid=np.concatenate(pvalid_list + [valid], axis=1),
            kin=np.broadcast_to(kin_t, (self.units, self.kin_dim)),
        )
        chunk = {
            name: torch.from_numpy(np.ascontiguousarray(value[:, None])).to(self.device)
            for name, value in arrays.items()
        }
        out, self.hidden = self.model(chunk, self.hidden)
        out_np = out[:, 0].cpu().numpy()
        logits = np.zeros(n, dtype=np.float32)
        if n:
            logits[cells[valid]] = out_np[valid]

        self.history.append(
            dict(
                x=x[:, : max(width, 1)],
                offset=off[:, : max(width, 1)],
                valid=valid[:, : max(width, 1)],
                width=width,
            )
        )
        if len(self.history) > self.prev_batches:
            self.history.pop(0)
        return torch.from_numpy(logits)


def make_velocity_adapter(
    record: dict,
    model: VelocityContextLikelihood,
    *,
    settings: dict,
    threshold: float,
    strength: float,
    device: str = "cpu",
):
    adapter = make_memory_adapter(
        record,
        None,
        load_observer(),
        memory_config=MemoryConfig(**settings),
        threshold=threshold,
        strength=strength,
    )
    adapter.builder = cc.EventRecorder(adapter.builder, adapter)
    adapter.head = VelocityContextHead(
        model, adapter, record["calibration"].spikes.shape[1], device=device
    )
    return adapter


# --------------------------------------------------------------------------------------
# 4. Cluster-Side FDSI Selective Zenodo Fetch (sub-01..03 ONLY, never sub-05)
# --------------------------------------------------------------------------------------


def _should_extract_fdsi_member(archive_key: str, member_name: str) -> bool:
    """Allow-list for selective extraction: strictly sub-01..03 (never sub-05)."""
    norm = member_name.replace("\\", "/")
    if norm.endswith("/") or "sub-05" in norm or "sub-04" in norm:
        return False
    allowed_subj = any(f"/{s}/" in f"/{norm}" for s in TRAIN)
    if not allowed_subj:
        return False
    if archive_key == "fdsi-data":
        # Keep noisy EMG + clean ground-truth spikes & angle; skip clean EMG
        return (
            norm.endswith("_emg.npz")
            and "/noisy/" in norm
            or (norm.endswith("_spikes.npz") and "/clean/" in norm)
            or (norm.endswith("_angle.npz") and "/clean/" in norm)
        )
    if archive_key == "fdsi-outputs":
        # Keep CBSS calibrations + Pareto config YAMLs only (skip 10 GB of .pkl outputs)
        return ("/calibration/" in norm and norm.endswith("_cbss.pkl")) or (
            "/lr_fixed/tpe_pareto/" in norm and norm.endswith("_config.yaml")
        )
    return False


def _download_zenodo_file(record_id: str, tmp_dir: Path, workers: int = 1) -> Path:
    """Download and MD5-verify a Zenodo archive via a single resumable HTTP stream.

    Using a single streaming request avoids Zenodo's per-IP request-rate limit (HTTP 429)
    while saturating cluster bandwidth (~100+ MB/s) and keeping peak /tmp usage minimal.
    """
    import hashlib
    import http.client

    _ = workers  # Retained for CLI compatibility; single stream avoids Zenodo HTTP 429.
    req_meta = urllib.request.Request(
        f"https://zenodo.org/api/records/{record_id}",
        headers={"User-Agent": "Musculoskeletal-Hand-Simulation/1.0"},
    )
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req_meta, timeout=60) as resp:
                record = json.load(resp)
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 5:
                raise
            wait_s = int(exc.headers.get("Retry-After", 0)) if exc.headers else 0
            time.sleep(max(wait_s, 5 * (attempt + 1)))

    entry = record["files"][0]
    filename = Path(entry["key"]).name
    total_bytes = int(entry["size"])
    archive = tmp_dir / filename
    algorithm, expected = entry["checksum"].split(":", 1)

    def _digest(path: Path) -> str:
        h = hashlib.new(algorithm)
        with path.open("rb") as fh:
            for blk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
                h.update(blk)
        return h.hexdigest()

    if archive.exists() and archive.stat().st_size == total_bytes and _digest(archive) == expected:
        print(f"[fetch] {filename} already verified in {tmp_dir}", flush=True)
        return archive

    part = tmp_dir / f"{filename}.part"
    if part.exists() and part.stat().st_size > total_bytes:
        part.unlink()

    t0 = time.perf_counter()
    report_step = 512 * 1024 * 1024
    next_report = report_step
    for attempt in range(8):
        offset = part.stat().st_size if part.exists() else 0
        if offset == total_bytes:
            break
        headers = {"User-Agent": "Musculoskeletal-Hand-Simulation/1.0"}
        if offset > 0:
            headers["Range"] = f"bytes={offset}-{total_bytes - 1}"
        req = urllib.request.Request(entry["links"]["self"], headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                if offset > 0 and r.status == 200:
                    offset = 0
                    mode = "wb"
                elif offset > 0 and r.status != 206:
                    raise ValueError(f"Expected HTTP 206 on resume, got {r.status}")
                else:
                    mode = "ab" if offset > 0 else "wb"
                with part.open(mode) as fh:
                    while True:
                        blk = r.read(4 * 1024 * 1024)
                        if not blk:
                            break
                        fh.write(blk)
                        offset += len(blk)
                        if offset >= next_report or offset == total_bytes:
                            dt_s = max(time.perf_counter() - t0, 1e-6)
                            mb_s = (offset / (1024 * 1024)) / dt_s
                            print(
                                f"[fetch] {filename}: {offset / 1e9:.2f}/{total_bytes / 1e9:.2f} GB"
                                f" ({dt_s:.0f}s, {mb_s:.1f} MB/s)",
                                flush=True,
                            )
                            while next_report <= offset:
                                next_report += report_step
            if part.exists() and part.stat().st_size == total_bytes:
                break
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 7:
                raise
            wait_s = int(exc.headers.get("Retry-After", 0)) if exc.headers else 0
            delay = max(wait_s, min(90, 10 * (attempt + 1)))
            print(
                f"[fetch] {filename} HTTP {exc.code}; retrying in {delay}s "
                f"(attempt {attempt + 1}/8)",
                flush=True,
            )
            time.sleep(delay)
        except (OSError, ValueError, http.client.HTTPException) as exc:
            if attempt == 7:
                raise
            delay = min(60, 4 * (attempt + 1))
            print(
                f"[fetch] {filename} stream interrupted ({exc}); resuming in {delay}s",
                flush=True,
            )
            time.sleep(delay)

    if not part.exists() or part.stat().st_size != total_bytes:
        raise ValueError(
            f"Incomplete download for {filename}: "
            f"{part.stat().st_size if part.exists() else 0}/{total_bytes}"
        )
    part.replace(archive)
    if _digest(archive) != expected:
        archive.unlink(missing_ok=True)
        raise ValueError(f"Checksum mismatch for {filename}")
    print(f"[fetch] {filename} verified ({total_bytes / 1e9:.2f} GB)", flush=True)
    return archive


def _load_step1_record(subject: str, condition: str, snr: int, *, phase: str) -> dict:
    """Load an FDSI record, routing sub-01..03 to FDSI_TRAIN_DATA when overridden to /tmp."""
    guard(subject, phase)
    if subject not in TRAIN or FDSI_TRAIN_DATA == DATA:
        return load_record(subject, condition, snr, phase=phase)
    reference()
    from adapt_decomp import CBSSResult
    from adapt_decomp.adaptation import AdaptConfig

    name = stub(subject, condition, snr)
    cal_path = FDSI_TRAIN_DATA / "outputs/calibration" / subject / f"{name}_cbss.pkl"
    cfg_path = (
        FDSI_TRAIN_DATA
        / "outputs/adaptation"
        / subject
        / "lr_fixed/tpe_pareto"
        / f"{name}_adapt_lr_fixed_tpe_pareto_config.yaml"
    )
    emg_path = FDSI_TRAIN_DATA / "data" / subject / "noisy" / f"{name}_emg.npz"
    calibration = CBSSResult.load(cal_path)
    config = AdaptConfig.from_yaml(cfg_path)
    config.device, config.compute_loss, config.debug = "cpu", False, False
    with np.load(emg_path, allow_pickle=False) as archive:
        raw = torch.from_numpy(np.asarray(archive["emg"], dtype=np.float32))
    return dict(
        raw=raw,
        calibration=calibration,
        config=config,
        subject=subject,
        condition=condition,
        snr_db=snr,
        raw_sha256=sha256(emg_path),
        calibration_sha256=sha256(cal_path),
    )


def _label_step1_events(events: dict, record: dict, *, phase: str):
    """Label candidate events using FDSI_TRAIN_DATA for sub-01..03 when overridden to /tmp."""
    subject = record["subject"]
    guard(subject, phase)
    if subject not in TRAIN or FDSI_TRAIN_DATA == DATA:
        return label_events(events, record, phase=phase)
    reference()
    from adapt_decomp.spikes import rate_of_agreement_paired
    from adapt_decomp.utils import load_gt

    condition = record["condition"]
    gt_path = (
        FDSI_TRAIN_DATA / "data" / subject / "clean" / f"{subject}_FDSI_{condition}_spikes.npz"
    )
    truth = load_gt(gt_path, n_samples=len(record["raw"]))[
        :, record["calibration"].gt_matched_indices
    ]
    n_cal = 5 * record["config"].fs
    _, _, lags = rate_of_agreement_paired(
        truth[:n_cal], events["initial"], fs=record["config"].fs, tol_spike_ms=2
    )
    labels = np.zeros(len(events["time"]), dtype=np.float32)
    refs = []
    for j in range(truth.shape[1]):
        ref = np.flatnonzero(truth[:, j]) - int(lags[j])
        ref = ref[(ref >= n_cal) & (ref < len(truth))]
        refs.append(ref)
        select = events["unit"] == j
        positions = events["time"][select]
        if len(ref):
            idx = np.searchsorted(ref, positions)
            left = ref[(idx - 1).clip(0, len(ref) - 1)]
            right = ref[idx.clip(0, len(ref) - 1)]
            labels[select] = np.minimum(np.abs(positions - left), np.abs(positions - right)) <= 4
    return labels, refs, lags


def _fdsi_member_relpath(member_name: str) -> str:
    """Strip any leading fdsi_benchmark/ prefix so targets map cleanly under FDSI_TRAIN_DATA."""
    norm = member_name.replace("\\", "/").lstrip("/")
    if norm.startswith("fdsi_benchmark/"):
        return norm[len("fdsi_benchmark/") :]
    return norm


def fetch_fdsi_train(*, tmp_dir: Path, workers: int = 16) -> dict:
    """Ensure sub-01..03 FDSI raw EMG, GT, calibrations, and Pareto YAMLs exist on disk."""
    dest_root = FDSI_TRAIN_DATA
    expected_emg = len(records(TRAIN))
    present_emg = sum(
        (dest_root / "data" / s / "noisy" / f"{stub(s, c, n)}_emg.npz").exists()
        for s, c, n in records(TRAIN)
    )
    present_cal = sum(
        (dest_root / "outputs/calibration" / s / f"{stub(s, c, n)}_cbss.pkl").exists()
        for s, c, n in records(TRAIN)
    )
    present_cfg = sum(
        (
            dest_root
            / "outputs/adaptation"
            / s
            / "lr_fixed/tpe_pareto"
            / f"{stub(s, c, n)}_adapt_lr_fixed_tpe_pareto_config.yaml"
        ).exists()
        for s, c, n in records(TRAIN)
    )
    if present_emg == expected_emg and present_cal == expected_emg and present_cfg == expected_emg:
        print(
            f"[fetch] All {expected_emg} sub-01..03 records already present in {dest_root}.",
            flush=True,
        )
        return dict(extracted=0, present=expected_emg)

    tmp_dir.mkdir(parents=True, exist_ok=True)
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted = 0
    try:
        for key_name, rec_id in (("fdsi-data", "22882346"), ("fdsi-outputs", "22882323")):
            if key_name == "fdsi-data" and present_emg == expected_emg:
                continue
            if (
                key_name == "fdsi-outputs"
                and present_cal == expected_emg
                and present_cfg == expected_emg
            ):
                continue
            archive = _download_zenodo_file(rec_id, tmp_dir, workers=workers)
            with zipfile.ZipFile(archive) as zf:
                members = [
                    m for m in zf.infolist() if _should_extract_fdsi_member(key_name, m.filename)
                ]
                print(
                    f"[fetch] Extracting {len(members)} sub-01..03 files from {archive.name} "
                    f"into {dest_root}...",
                    flush=True,
                )
                for m in members:
                    rel = _fdsi_member_relpath(m.filename)
                    target = (dest_root / rel).resolve()
                    if not target.is_relative_to(dest_root.resolve()):
                        raise ValueError(f"Unsafe zip path: {m.filename}")
                    if target.exists():
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(m) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                    extracted += 1
            archive.unlink(missing_ok=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print(
        f"[fetch] Selective extraction complete ({extracted} new files -> {dest_root}); "
        f"cleaned {tmp_dir}",
        flush=True,
    )
    return dict(extracted=extracted)


# --------------------------------------------------------------------------------------
# 5. Cluster-Native Neutral Dataset Builder (180 train + 20 val + 20 final_val)
# --------------------------------------------------------------------------------------


def _rollout_bundle_task(arguments) -> dict:
    split, tag, case, policy_kind, seed_idx, disable_memory, threads = arguments
    role = "training" if split == "training" else "validation"
    guard(case[0], role)
    torch.set_num_threads(threads)

    k = f"{split}__{tag}__{stub(*case)}"
    ev_path = CLUSTER_BUNDLE / "events" / f"{k}.npz"
    sc_path = CLUSTER_BUNDLE / "labels" / f"{k}.npz"
    meta_path = CLUSTER_BUNDLE / "meta" / f"{k}.json"
    if meta_path.exists():
        return read(meta_path)

    record = _load_step1_record(*case, phase=role)
    cfg = record["config"]
    settings = cc.l2_settings()
    if disable_memory:
        settings = make_nomem_settings(settings)

    if policy_kind == "pareto_open":
        adapter = make_memory_adapter(
            record,
            None,
            load_observer(),
            memory_config=MemoryConfig(**make_nomem_settings(settings)),
            threshold=0.5,
            strength=0.0,
        )
    elif policy_kind == "l2":
        head_spec = cc.l2_heads()[seed_idx]
        adapter = cc.make_l2_adapter(
            record, OUTPUT / head_spec["checkpoint"], settings=settings, **head_spec["parameters"]
        )
    else:
        raise ValueError(f"Unsupported rollout policy: {policy_kind!r}")

    pred = replay(record["raw"], adapter, collect_sources=False)
    initial = pred["spikes"][: 5 * cfg.fs].astype(np.uint8)
    events = adapter.collected(initial)
    q = np.asarray([row[0] for row in adapter.state_trace], dtype=np.float32)

    ev_path.parent.mkdir(parents=True, exist_ok=True)
    sc_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        ev_path,
        features=events["features"],
        time=events["time"],
        unit=events["unit"],
        primary=events["primary"],
        initial=events["initial"],
    )

    if split in ("training", "validation"):
        target, truth_list, _ = _label_step1_events(events, record, phase=role)
        keep = events["time"] >= 5 * cfg.fs
        counts = np.array([len(ref) for ref in truth_list], dtype=np.int64)
        truth_times = np.concatenate(truth_list) if len(truth_list) else np.empty(0, dtype=np.int64)
        truth_edges = np.r_[0, np.cumsum(counts)]
        np.savez_compressed(
            sc_path,
            target=np.asarray(target, dtype=np.uint8),
            keep=np.asarray(keep, dtype=bool),
            truth_times=truth_times.astype(np.int64),
            truth_edges=truth_edges.astype(np.int64),
            q=q,
        )
    else:
        np.savez_compressed(sc_path, q=q)

    meta = dict(
        key=k,
        split=split,
        policy=tag,
        case=list(case),
        events_rel=ev_path.relative_to(CLUSTER_BUNDLE).as_posix(),
        events_sha256=sha256(ev_path),
        sidecar_rel=sc_path.relative_to(CLUSTER_BUNDLE).as_posix(),
        sidecar_sha256=sha256(sc_path),
        samples=int(len(record["raw"])),
        units=int(record["calibration"].spikes.shape[1]),
        fs=int(cfg.fs),
        batch_size=int(cfg.batch_size),
        distance=int(cfg.spike_min_dist),
        gt_indices=np.asarray(record["calibration"].gt_matched_indices).tolist(),
    )
    write_new(meta_path, meta)
    return meta


def build_cluster_dataset(
    *,
    workers: int = 4,
    threads: int = 2,
    splits: tuple[str, ...] = ("training", "validation", "final_validation"),
) -> dict:
    """Generate requested trajectory splits directly on cluster (default: 180+20+20)."""
    if MANIFEST_PATH.exists():
        manifest = read(MANIFEST_PATH)
        if all(manifest.get("splits", {}).get(s) for s in splits):
            return manifest

    tasks = []
    # Neutral training pool on sub-01..03 (60 x 3 = 180 trajectories)
    if "training" in splits:
        for case in records(TRAIN):
            tasks.append(("training", "pareto_open", case, "pareto_open", 0, True, threads))
            tasks.append(("training", "l2_seed0_mem", case, "l2", 0, False, threads))
            tasks.append(("training", "l2_seed2_nomem", case, "l2", 2, True, threads))
    # Validation pool on sub-04 for epoch selection & TPE (20 trajectories)
    if "validation" in splits:
        for case in records(VALIDATION):
            tasks.append(("validation", "l2_seed0_mem", case, "l2", 0, False, threads))
    # Sealed open-loop test candidates on sub-04 (20 trajectories, L2 seed2 standard)
    if "final_validation" in splits:
        for case in records(VALIDATION):
            tasks.append(("final_validation", "l2_seed2_mem", case, "l2", 2, False, threads))

    entries: dict[str, dict] = {}
    t0 = time.perf_counter()
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_rollout_bundle_task, t) for t in tasks]
        for fut in as_completed(futs):
            meta = fut.result()
            entries[meta["key"]] = meta
            done += 1
            if done % 20 == 0 or done == len(tasks):
                dt_s = time.perf_counter() - t0
                print(f"[build-dataset] {done}/{len(tasks)} ({dt_s:.0f}s)", flush=True)

    manifest = dict(
        built_at_utc=now(),
        scope=(
            "Cluster-native neutral trajectory bundle (180 sub-01..03 train: Pareto + "
            "L2-seed0 + L2-seed2-nomem; 20 sub-04 val; 20 sub-04 final_val)"
        ),
        splits={
            s: sorted(k for k, v in entries.items() if v["split"] == s)
            for s in ("training", "validation", "final_validation")
        },
        entries=entries,
    )
    if MANIFEST_PATH.exists():
        MANIFEST_PATH.unlink()
    write_new(MANIFEST_PATH, manifest)
    return manifest


def load_bundle_trajectory(entry: dict, *, verify: bool = False) -> tuple[dict, np.ndarray]:
    ev_path = CLUSTER_BUNDLE / entry["events_rel"]
    sc_path = CLUSTER_BUNDLE / entry["sidecar_rel"]
    if verify:
        if sha256(ev_path) != entry["events_sha256"]:
            raise ValueError(f"Event archive checksum mismatch: {ev_path}")
        if sha256(sc_path) != entry["sidecar_sha256"]:
            raise ValueError(f"Sidecar checksum mismatch: {sc_path}")
    with np.load(ev_path) as arc:
        events = {name: arc[name] for name in arc.files}
    with np.load(sc_path) as sc:
        q = sc["q"].astype(np.float32)
        if "target" in sc.files:
            events["target"] = sc["target"].astype(np.float32)
            events["keep"] = sc["keep"].astype(bool)
            edges, times = sc["truth_edges"], sc["truth_times"]
            events["truth"] = [times[a:b] for a, b in zip(edges[:-1], edges[1:], strict=True)]
    case = tuple(entry["case"])
    events["record"] = dict(
        subject=case[0],
        condition=case[1],
        snr_db=case[2],
        raw=np.empty((entry["samples"], 0)),
        config=SimpleNamespace(
            fs=entry["fs"],
            batch_size=entry["batch_size"],
            spike_min_dist=entry["distance"],
        ),
        calibration=SimpleNamespace(
            spikes=np.empty((0, entry["units"])),
            gt_matched_indices=np.asarray(entry["gt_indices"]),
        ),
    )
    return events, q


def _preload_split(
    manifest: dict, split: str, *, verify: bool = True
) -> list[tuple[dict, np.ndarray]]:
    t0 = time.perf_counter()
    keys = manifest["splits"][split]
    data = [load_bundle_trajectory(manifest["entries"][k], verify=verify) for k in keys]
    print(
        f"[preload] {split}: {len(data)} trajectories loaded in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return data


# --------------------------------------------------------------------------------------
# 6. Step 1 Training & Sub-04 TPE Selection
# --------------------------------------------------------------------------------------


def _unit_weights(events: dict) -> np.ndarray:
    keep = np.asarray(events["keep"], dtype=bool)
    unit = np.asarray(events["unit"])
    n_units = events["record"]["calibration"].spikes.shape[1]
    counts = np.bincount(unit[keep], minlength=n_units)
    weights = np.zeros(len(unit), dtype=np.float32)
    weights[keep] = len(unit[keep]) / (len(counts) * counts[unit[keep]].clip(1))
    return weights


def _validation_bce(model: VelocityContextLikelihood, val_data: list, device: str) -> float:
    values = []
    for events, q in val_data:
        logits = predict_velocity(model, events, q, device)
        keep = events["keep"]
        loss = np.logaddexp(0, logits[keep]) - logits[keep] * events["target"][keep]
        m = events["record"]["calibration"].spikes.shape[1]
        values.extend(float(loss[events["unit"][keep] == j].mean()) for j in range(m))
    return float(np.mean(values))


def _train_chunk_epoch(
    model: VelocityContextLikelihood,
    optimizer: torch.optim.Optimizer,
    events: dict,
    q: np.ndarray,
) -> list[float]:
    values = build_values(events, q, model.kinematics_mode)
    layout = Layout(events, len(values[3]))
    keep = np.asarray(events["keep"], dtype=bool)
    weights = _unit_weights(events)
    target = np.asarray(events["target"], dtype=np.float32)
    p = model.prev_batches
    losses, hidden = [], None
    for a, b in chunks_for(layout, p, heads=model.spec["heads"]):
        chunk = build_chunk_tensors(layout, values, a, b, p, "cuda")
        chunk["x"] = chunk["x"] + torch.randn_like(chunk["x"]) * 0.02 * chunk["valid"][..., None]
        chunk["px"] = chunk["px"] + torch.randn_like(chunk["px"]) * 0.02
        safe, valid = chunk["index"].clip(0), chunk["valid_np"]
        kept = torch.from_numpy(keep[safe] & valid).cuda()
        if not bool(kept.any()):
            with torch.no_grad():
                _, hidden = model(chunk, hidden)
            continue
        goal = torch.from_numpy(target[safe]).cuda()
        w = torch.from_numpy(weights[safe]).cuda()
        logits, hidden = model(chunk, hidden)
        bce = F.binary_cross_entropy_with_logits(logits, goal, reduction="none") * w
        loss = bce[kept].mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        hidden = hidden.detach()
        losses.append(float(loss.detach()))
    return losses


def train_arms(
    arms: list[str],
    seeds: list[int],
    *,
    epochs: int = CLUSTER_EPOCHS,
    verify: bool = True,
) -> None:
    pending = [
        (arm, seed)
        for arm in arms
        for seed in seeds
        if not (FOLDER / "models" / arm / f"seed{seed}/complete.json").exists()
    ]
    if not pending:
        print("[train] All requested arms/seeds already complete.", flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Step 1 training")
    manifest = read(MANIFEST_PATH)

    train_data = _preload_split(manifest, "training", verify=verify)
    val_data = _preload_split(manifest, "validation", verify=verify)

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False

    for arm, seed in pending:
        spec = ARM_SPECS[arm]
        folder = FOLDER / "models" / arm / f"seed{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(seed)
        model = VelocityContextLikelihood(**spec).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        rng = np.random.default_rng(seed)
        history, best = [], float("inf")
        t_arm = time.perf_counter()
        for epoch in range(epochs):
            t_ep = time.perf_counter()
            model.train()
            losses = []
            for order in rng.permutation(len(train_data)):
                ev, q = train_data[int(order)]
                losses.extend(_train_chunk_epoch(model, optimizer, ev, q))
            model.eval()
            val_bce = _validation_bce(model, val_data, "cuda")
            row = dict(
                epoch=epoch,
                train_bce=float(np.mean(losses)),
                validation_bce=val_bce,
                elapsed_s=round(time.perf_counter() - t_ep, 1),
            )
            history.append(row)
            if val_bce < best:
                best = val_bce
                torch.save(
                    dict(model=model.cpu().state_dict(), spec=model.spec, epoch=epoch),
                    folder / "model.pt",
                )
                model.cuda()
            print(f"[train] {arm} seed{seed} {row}", flush=True)
        write_new(folder / "history.json", history)
        write_new(
            folder / "complete.json",
            dict(
                completed_at_utc=now(),
                arm=arm,
                spec=spec,
                seed=seed,
                epochs=epochs,
                training_trajectories=len(train_data),
                validation_bce=best,
                parameters=sum(p.numel() for p in model.parameters()),
                elapsed_s=round(time.perf_counter() - t_arm, 1),
                gpu=torch.cuda.get_device_name(0),
                checkpoint_sha256=sha256(folder / "model.pt"),
            ),
        )


def select_arms(arms: list[str]) -> dict:
    """TPE (threshold, strength) selection strictly on sub-04 validation."""
    results = {}
    pending = []
    for arm in arms:
        sel_path = FOLDER / "models" / arm / "selected.json"
        if sel_path.exists():
            results[arm] = read(sel_path)
        else:
            pending.append(arm)
    if not pending:
        print("[select] All requested arms already selected.", flush=True)
        return results

    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    manifest = read(MANIFEST_PATH)
    val_data = _preload_split(manifest, "validation", verify=False)
    val_events = [ev for ev, _ in val_data]
    baseline_precision = read(OUTPUT / "L0/validation/summary.json")["precision_pct"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for arm in pending:
        folder = FOLDER / "models" / arm
        sel_path = folder / "selected.json"
        models = [load_velocity_model(folder / f"seed{s}/model.pt") for s in SEEDS]
        arm_logits = [[predict_velocity(m, ev, q, device) for ev, q in val_data] for m in models]

        def measure(seed_idx, threshold, strength, *, _logits=arm_logits):
            metrics = quick_scores(val_events, _logits[seed_idx], threshold, strength)
            return objective_value(metrics, baseline_precision), metrics

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=2026),
            storage=f"sqlite:///{(folder / 'tpe.sqlite3').as_posix()}",
            study_name=f"step1_{arm}",
            load_if_exists=True,
        )

        def objective(trial, *, _measure=measure):
            th = trial.suggest_float("threshold", 0.25, 0.85)
            st = trial.suggest_float("strength", 0.0, 1.0)
            val, metrics = _measure(0, th, st)
            trial.set_user_attr("metrics", metrics)
            return val

        if not study.trials:
            study.enqueue_trial(dict(threshold=0.5, strength=0.0))
        study.optimize(objective, n_trials=max(0, 40 - len(study.trials)))
        top = sorted(
            (t for t in study.trials if t.value is not None), key=lambda t: t.value, reverse=True
        )[:3]
        repeats = []
        for trial in top:
            scores = [measure(s, **trial.params) for s in SEEDS]
            med_seed = int(np.argsort([v for v, _ in scores])[1])
            repeats.append(
                dict(
                    trial=trial.number,
                    parameters=trial.params,
                    seed_metrics=[m for _, m in scores],
                    median_objective=float(np.median([v for v, _ in scores])),
                    selected_seed=med_seed,
                )
            )
        winner = max(repeats, key=lambda r: r["median_objective"])
        out = dict(
            selected_at_utc=now(),
            arm=arm,
            repeats=repeats,
            selection=winner,
            scope="sub-04 validation only (40 TPE trials + top-3 three-seed repeats)",
        )
        write_new(sel_path, out)
        results[arm] = out
        print(
            f"[select] {arm}: params={winner['parameters']} obj={winner['median_objective']:.3f}",
            flush=True,
        )
    return results


# --------------------------------------------------------------------------------------
# 7. Open-Loop Evaluation on sub-04 final_validation
# --------------------------------------------------------------------------------------


@torch.no_grad()
def _predict_ref_p2(model, events: dict, q: np.ndarray, device: str) -> np.ndarray:
    from .context_c4 import chunk_tensors, chunks

    kin = compute_kinematics(q, "legacy2")
    batch_idx = np.asarray(events["time"], dtype=np.int64) // BATCH
    x24 = np.ascontiguousarray(
        np.concatenate([np.asarray(events["features"], dtype=np.float32), kin[batch_idx]], axis=1),
        dtype=np.float32,
    )
    offset = ((np.asarray(events["time"], dtype=np.int64) % BATCH) / BATCH).astype(np.float32)
    primary = np.asarray(events["primary"], dtype=bool)
    values = (x24, offset, primary, kin)
    layout = Layout(events, len(kin))
    model = model.to(device).eval()
    logits = np.zeros(len(x24), dtype=np.float32)
    hidden = None
    for a, b in chunks(layout):
        chunk = chunk_tensors(layout, values, a, b, device)
        out, hidden = model(chunk, hidden, history=True)
        valid = chunk["valid_np"]
        logits[chunk["index"][valid]] = out.cpu().numpy()[valid]
    return logits


def evaluate_sub04_open_loop(arms: list[str] | None = None) -> dict:
    """Seal open-loop decisions on sub-04 final_validation (20 records) and score."""
    from .evaluate import score_record
    from .posture_c4 import posture_strata

    analysis_path = FOLDER / "sub04_open_loop_analysis.json"
    if analysis_path.exists():
        return read(analysis_path)

    arms_to_run = [
        a for a in (arms or ALL_ARMS) if a != "setrec24_ref" or (P2_FOLDER / "setrec24").exists()
    ]
    manifest = read(MANIFEST_PATH)
    final_data = _preload_split(manifest, "final_validation", verify=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    seal_path = FOLDER / "sub04_decisions/sealed.json"
    if not seal_path.exists():
        files = {}
        for arm in arms_to_run:
            if arm == "setrec24_ref":
                params = read(P2_FOLDER / "setrec24/selected.json")["selection"]["parameters"]
            else:
                params = read(FOLDER / "models" / arm / "selected.json")["selection"]["parameters"]
            for seed in SEEDS:
                if arm == "setrec24_ref":
                    model = load_context(P2_FOLDER / f"setrec24/seed{seed}/model.pt")
                else:
                    model = load_velocity_model(FOLDER / "models" / arm / f"seed{seed}/model.pt")
                for events, q in final_data:
                    rec = events["record"]
                    case = (rec["subject"], rec["condition"], rec["snr_db"])
                    dest = FOLDER / f"sub04_decisions/{arm}/seed{seed}/{stub(*case)}.npz"
                    if not dest.exists():
                        if arm == "setrec24_ref":
                            logits = _predict_ref_p2(model, events, q, device)
                        else:
                            logits = predict_velocity(model, events, q, device)
                        binary = hold_calibration(
                            decode_record(events, logits, **params), events, BATCH, FS
                        )
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(dest, spikes=binary)
                    files[dest.relative_to(FOLDER).as_posix()] = sha256(dest)
                print(f"[sub04-decide] {arm} seed{seed}", flush=True)
        write_new(seal_path, dict(sealed_at_utc=now(), labels_opened=False, files=files))

    seal = read(seal_path)
    for rel, digest in seal["files"].items():
        if sha256(FOLDER / rel) != digest:
            raise ValueError(f"Sealed sub-04 decision changed: {rel}")

    rows_by_arm: dict[str, dict] = defaultdict(dict)
    clusters: dict[tuple[str, int], list] = defaultdict(list)
    sub04_records = {case: load_record(*case, phase="validation") for case in records(VALIDATION)}
    for case, rec in sub04_records.items():
        for unit, gt_idx in enumerate(rec["calibration"].gt_matched_indices):
            clusters[(case[1], int(gt_idx))].append((case[1], case[2], unit))

    for arm in arms_to_run:
        for seed in SEEDS:
            label = f"{arm}_seed{seed}"
            for case, rec in sub04_records.items():
                score_path = FOLDER / f"sub04_scores/{arm}/seed{seed}/{stub(*case)}.json"
                if not score_path.exists():
                    dec_path = FOLDER / f"sub04_decisions/{arm}/seed{seed}/{stub(*case)}.npz"
                    with np.load(dec_path) as arc:
                        binary = arc["spikes"]
                    res = score_record(rec, dict(spikes=binary), phase="validation")
                    strata = posture_strata(rec, binary)
                    for row in res["rows"]:
                        row["strata"] = {k: v[row["unit"]] for k, v in strata.items()}
                    write_new(score_path, res)
                for row in read(score_path)["rows"]:
                    rows_by_arm[label][(row["condition"], row["snr_db"], row["unit"])] = row

    table = {}
    for arm in arms_to_run:
        if arm != "setrec24_ctrl" and "setrec24_ctrl" in arms_to_run:
            table[f"{arm}_vs_setrec24_ctrl"] = {
                **cc.mean_of(arm, 1),
                **cc.mean_of("setrec24_ctrl", -1),
            }
        if arm != "setrec24_ref" and "setrec24_ref" in arms_to_run:
            table[f"{arm}_vs_setrec24_ref"] = {
                **cc.mean_of(arm, 1),
                **cc.mean_of("setrec24_ref", -1),
            }
    if "setrec_vel" in arms_to_run and "setrec_attn3" in arms_to_run:
        table["setrec_vel_vs_setrec_attn3"] = {
            **cc.mean_of("setrec_vel", 1),
            **cc.mean_of("setrec_attn3", -1),
        }
    if "setrec_vel_attn3" in arms_to_run and "setrec_vel" in arms_to_run:
        table["setrec_vel_attn3_vs_setrec_vel"] = {
            **cc.mean_of("setrec_vel_attn3", 1),
            **cc.mean_of("setrec_vel", -1),
        }

    point, effects = cc.bootstrap(rows_by_arm, clusters, table)
    bce = {}
    for arm in arms_to_run:
        if arm == "setrec24_ref":
            bce[arm] = [
                read(P2_FOLDER / f"setrec24/seed{s}/complete.json")["validation_bce"] for s in SEEDS
            ]
        else:
            bce[arm] = [
                read(FOLDER / "models" / arm / f"seed{s}/complete.json")["validation_bce"]
                for s in SEEDS
            ]

    out = dict(
        analysed_at_utc=now(),
        scope=(
            "Step 1 2x2 open-loop screening on sub-04 final_validation "
            "(20 records, 124 instances, paired cluster bootstrap)"
        ),
        arms=arms_to_run,
        validation_bce=bce,
        point_values=point,
        effects=effects,
    )
    write_new(analysis_path, out)
    return out


# --------------------------------------------------------------------------------------
# 8. Closed-Loop OOD Diagnostic (beta_max=0) on Confirmatory NeuroMotion Suite + Latency
# --------------------------------------------------------------------------------------


def _ood_diag_task(arguments):
    arm_dir, case, arm, seed, params, threads = arguments
    torch.set_num_threads(threads)
    subject, condition, snr = case
    name = nm.record_stub(subject, condition, snr)
    meta_path = arm_dir / "metadata" / f"{name}.json"
    if meta_path.exists():
        return name

    record = nm._load_conf_record(subject, condition, snr)
    settings = make_nomem_settings(cc.l2_settings())
    if arm == "setrec24_ref":
        ckpt = P2_FOLDER / f"setrec24/seed{seed}/model.pt"
        adapter = cc.make_context_adapter(record, load_context(ckpt), settings=settings, **params)
    else:
        ckpt = FOLDER / "models" / arm / f"seed{seed}/model.pt"
        adapter = make_velocity_adapter(
            record, load_velocity_model(ckpt), settings=settings, **params
        )
    pred = replay(record["raw"], adapter, collect_sources=False)
    pred.pop("sources", None)
    dest = arm_dir / "predictions" / f"{name}.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **pred)
    write_new(
        meta_path,
        dict(
            predicted_at_utc=now(),
            record=list(case),
            arm=arm,
            seed=seed,
            parameters=params,
            disable_memory=True,
            files={dest.relative_to(arm_dir).as_posix(): sha256(dest)},
        ),
    )
    return name


def evaluate_ood_diagnostic(
    arms: list[str] | None = None,
    *,
    workers: int = 4,
    threads: int = 2,
) -> dict:
    """Closed-loop (beta_max=0) OOD diagnostic of Step 1 open-loop heads on NeuroMotion."""
    analysis_path = FOLDER / "ood_closed_nomem_analysis.json"
    if analysis_path.exists():
        return read(analysis_path)

    arms_to_run = list(arms or TRAINABLE_ARMS)
    cases = [
        (subj, cond, snr)
        for subj, _ in nm.CONFIRMATORY_SUBJECTS
        for cond in nm.CONDITIONS
        for snr in nm.SNRS
        if (
            nm.FOLDER / "calibration" / subj / f"{nm.record_stub(subj, cond, snr)}_cbss.pkl"
        ).exists()
    ]
    if not cases:
        raise RuntimeError("NeuroMotion calibrations not found under EMBC_neuromotion/")

    arm_dirs: dict[str, Path] = {}
    for arm in arms_to_run:
        if arm == "setrec24_ref":
            params = read(P2_FOLDER / "setrec24/selected.json")["selection"]["parameters"]
        else:
            params = read(FOLDER / "models" / arm / "selected.json")["selection"]["parameters"]
        for seed in SEEDS:
            label = f"{arm}_seed{seed}"
            arm_dir = FOLDER / "ood_arms" / label
            arm_dirs[label] = arm_dir
            tasks = [(arm_dir, case, arm, seed, params, threads) for case in cases]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for fut in as_completed([pool.submit(_ood_diag_task, t) for t in tasks]):
                    print(f"[OOD {label}] {fut.result()}", flush=True)

    for label, arm_dir in arm_dirs.items():
        seal_path = arm_dir / "sealed.json"
        if not seal_path.exists():
            files = {}
            for case in cases:
                meta = read(arm_dir / "metadata" / f"{nm.record_stub(*case)}.json")
                files.update(meta["files"])
            write_new(seal_path, dict(sealed_at_utc=now(), arm=label, files=files, cases=cases))

    rows_by_arm: dict[str, dict] = {}
    clusters: dict[tuple[str, str, int], list] = defaultdict(list)

    ref_dirs: dict[str, Path] = {"pareto": nm.FOLDER / "arms/pareto"}
    for seed in SEEDS:
        ref_dirs[f"l2_seed{seed}"] = nm.FOLDER / f"arms/l2_seed{seed}"
        ref_dirs[f"p3_nomem_seed{seed}"] = nm.FOLDER / f"arms/p3_nomem_seed{seed}"

    for ref_label, ref_dir in ref_dirs.items():
        if not (ref_dir / "scores").exists():
            continue
        arm_rows = {}
        for case in cases:
            sp = ref_dir / "scores" / f"{nm.record_stub(*case)}.json"
            if not sp.exists():
                continue
            for row in read(sp)["rows"]:
                k = (row["subject"], row["condition"], row["snr_db"], row["unit"])
                arm_rows[k] = row
                if ref_label == "pareto":
                    clusters[(row["subject"], row["condition"], row["gt_unit"])].append(k)
        if arm_rows:
            rows_by_arm[ref_label] = arm_rows

    for label, arm_dir in arm_dirs.items():
        arm_rows = {}
        for case in cases:
            scored = nm._score_conf_record(arm_dir, case)
            if scored is None:
                continue
            for row in scored["rows"]:
                k = (row["subject"], row["condition"], row["snr_db"], row["unit"])
                arm_rows[k] = row
        rows_by_arm[label] = arm_rows

    if not clusters:
        first_arm = next(iter(rows_by_arm.values()))
        for k, row in first_arm.items():
            clusters[(row["subject"], row["condition"], row["gt_unit"])].append(k)

    def _summarize(subset_keys: list) -> dict:
        subset_clusters: dict = defaultdict(list)
        key_set = set(subset_keys)
        for cname, ckeys in clusters.items():
            matched = [k for k in ckeys if k in key_set]
            if matched:
                subset_clusters[cname] = matched

        table = {}
        for arm in arms_to_run:
            if arm != "setrec24_ctrl" and "setrec24_ctrl_seed0" in rows_by_arm:
                table[f"{arm}_vs_setrec24_ctrl"] = {
                    **cc.mean_of(arm, 1),
                    **cc.mean_of("setrec24_ctrl", -1),
                }
            if "pareto" in rows_by_arm:
                table[f"{arm}_vs_pareto"] = {**cc.mean_of(arm, 1), "pareto": -1.0}
            if "l2_seed0" in rows_by_arm:
                table[f"{arm}_vs_l2"] = {**cc.mean_of(arm, 1), **cc.mean_of("l2", -1)}
            if "p3_nomem_seed0" in rows_by_arm:
                table[f"{arm}_vs_p3_nomem"] = {**cc.mean_of(arm, 1), **cc.mean_of("p3_nomem", -1)}
        if "setrec_vel" in arms_to_run and "setrec_attn3" in arms_to_run:
            table["setrec_vel_vs_setrec_attn3"] = {
                **cc.mean_of("setrec_vel", 1),
                **cc.mean_of("setrec_attn3", -1),
            }
        if "setrec_vel_attn3" in arms_to_run and "setrec_vel" in arms_to_run:
            table["setrec_vel_attn3_vs_setrec_vel"] = {
                **cc.mean_of("setrec_vel_attn3", 1),
                **cc.mean_of("setrec_vel", -1),
            }
        sub_rows = {a: {k: rows_by_arm[a][k] for k in subset_keys} for a in rows_by_arm}
        point, effects = cc.bootstrap(sub_rows, subset_clusters, table)
        return dict(
            n_instances=len(subset_keys),
            n_clusters=len(subset_clusters),
            point_values=point,
            effects=effects,
        )

    all_keys = sorted(next(iter(rows_by_arm.values())))
    result = dict(
        analysed_at_utc=now(),
        scope=(
            "Step 1 closed-loop (beta_max=0) OOD diagnostic of 2x2 open-loop heads on "
            "conf-01..03 NeuroMotion (matched + OOD ramp3s + OOD sinusoid-0.1Hz)"
        ),
        arms=arms_to_run,
        all_conditions=_summarize(all_keys),
        matched_conditions=_summarize([k for k in all_keys if k[1] in nm.MATCHED_CONDITIONS]),
        ood_conditions=_summarize([k for k in all_keys if k[1] in nm.OOD_CONDITIONS]),
        by_condition={
            cond: _summarize([k for k in all_keys if k[1] == cond]) for cond in nm.CONDITIONS
        },
    )
    write_new(analysis_path, result)
    return result


def profile_step1_latency(*, threads: int = 4) -> dict:
    """Measure CPU head_ms and total_ms on sub-04 ramp5s 20 dB (904 batches) for all arms."""
    out_path = FOLDER / f"latency_t{threads}_cpu.json"
    if out_path.exists():
        return read(out_path)
    torch.set_num_threads(threads)
    rec = load_record("sub-04", "triangular-ramp5s", 20, phase="validation")
    settings = make_nomem_settings(cc.l2_settings())
    summary = {}
    for arm in TRAINABLE_ARMS:
        params = read(FOLDER / "models" / arm / "selected.json")["selection"]["parameters"]
        model = load_velocity_model(FOLDER / "models" / arm / "seed0/model.pt")
        n_params = sum(p.numel() for p in model.parameters())
        adapter = make_velocity_adapter(rec, model, settings=settings, **params)
        stages = attach_component_timers(adapter, sync_cuda=False)
        out = replay(rec["raw"], adapter, collect_sources=False)
        bm = np.asarray(out["batch_ms"])
        hm = np.asarray(stages["head_ms"])
        dm = np.asarray(stages["decide_ms"])
        summary[arm] = dict(
            parameters=int(n_params),
            batches=int(len(bm)),
            total_median_ms=float(np.median(bm)),
            total_p95_ms=float(np.percentile(bm, 95)),
            total_max_ms=float(np.max(bm)),
            decide_median_ms=float(np.median(dm)),
            head_median_ms=float(np.median(hm)),
            head_p95_ms=float(np.percentile(hm, 95)),
        )
        print(f"[latency] {arm}: {summary[arm]}", flush=True)
    result = dict(measured_at_utc=now(), threads=threads, record="sub-04_ramp5s_20dB", arms=summary)
    write_new(out_path, result)
    return result


# Keep optional local export helper for reproducibility if running offline on Windows
def export_labels_bundle() -> dict:
    """Export pre-labelled P2 sidecars locally (unused when running cluster-native pipeline)."""
    from .posture_c4 import FINAL as L2_FINAL
    from .posture_c4 import FOLDER as P1_FOLDER

    out_manifest = FOLDER / "bundle_manifest.json"
    if out_manifest.exists():
        return read(out_manifest)
    p1_manifest = read(P1_FOLDER / "posture_manifest.json")["sources"]
    labels_dir = FOLDER / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    entries: dict[str, dict] = {}
    for split_name, items in [
        ("training", [(p, c, "training") for p, c in l2_paths("training")]),
        ("validation", [(p, c, "validation") for p, c in l2_paths("validation")[-20:]]),
        (
            "final_validation",
            [
                (L2_FINAL / f"events/{stub(*c)}.npz", c, "final_validation")
                for c in records(VALIDATION)
            ],
        ),
    ]:
        for ev_path, case, phase_tag in items:
            role = "training" if phase_tag == "training" else "validation"
            guard(case[0], role)
            rel = ev_path.relative_to(OUTPUT).as_posix()
            k = posture_key(ev_path)
            q_path = P1_FOLDER / "posture" / f"{k}.npy"
            if sha256(q_path) != p1_manifest[rel]["q_sha256"]:
                raise ValueError(f"Posture checksum mismatch for {rel}")
            q = np.load(q_path).astype(np.float32)
            sc_path = labels_dir / f"{k}.npz"
            if phase_tag in ("training", "validation"):
                ev = labelled(ev_path, case, role)
                rec = ev["record"]
                cfg = rec["config"]
                counts = np.array([len(ref) for ref in ev["truth"]], dtype=np.int64)
                truth_times = np.concatenate(ev["truth"]) if len(ev["truth"]) else np.empty(0, int)
                np.savez_compressed(
                    sc_path,
                    target=np.asarray(ev["target"], dtype=np.uint8),
                    keep=np.asarray(ev["keep"], dtype=bool),
                    truth_times=truth_times.astype(np.int64),
                    truth_edges=np.r_[0, np.cumsum(counts)].astype(np.int64),
                    q=q,
                )
            else:
                rec = load_record(*case, phase="validation")
                cfg = rec["config"]
                np.savez_compressed(sc_path, q=q)
            entries[k] = dict(
                key=k,
                split=split_name,
                case=list(case),
                events_rel=rel,
                events_sha256=sha256(ev_path),
                sidecar_rel=sc_path.relative_to(FOLDER).as_posix(),
                sidecar_sha256=sha256(sc_path),
                samples=int(len(rec["raw"])),
                units=int(rec["calibration"].spikes.shape[1]),
                fs=int(cfg.fs),
                batch_size=int(cfg.batch_size),
                distance=int(cfg.spike_min_dist),
                gt_indices=np.asarray(rec["calibration"].gt_matched_indices).tolist(),
            )
    manifest = dict(
        exported_at_utc=now(),
        splits={
            s: [k for k, v in entries.items() if v["split"] == s]
            for s in ("training", "validation", "final_validation")
        },
        entries=entries,
    )
    write_new(out_manifest, manifest)
    return manifest


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    fe = sub.add_parser("fetch-fdsi-train", help="Fetch sub-01..03 from Zenodo via /tmp on cluster")
    fe.add_argument("--tmp-dir", type=Path, default=Path("/tmp/ensta_santiago_fdsi"))
    fe.add_argument("--workers", type=int, default=1)

    bd = sub.add_parser(
        "build-cluster-dataset", help="Generate neutral 180+20+20 bundle on cluster"
    )
    bd.add_argument("--workers", type=int, default=4)
    bd.add_argument("--threads", type=int, default=2)

    sub.add_parser("export-labels", help="Export compact pre-labelled P2 sidecar locally")

    tr = sub.add_parser("train", help="Train Step 1 open-loop 2x2 arms on CUDA GPU")
    tr.add_argument("--arms", nargs="+", choices=TRAINABLE_ARMS, default=list(TRAINABLE_ARMS))
    tr.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    tr.add_argument("--epochs", type=int, default=CLUSTER_EPOCHS)
    tr.add_argument("--no-verify", action="store_true")

    se = sub.add_parser("select", help="Run sub-04 TPE selection for Step 1 arms")
    se.add_argument("--arms", nargs="+", choices=TRAINABLE_ARMS, default=list(TRAINABLE_ARMS))

    ev = sub.add_parser("eval-sub04", help="Seal and score sub-04 open-loop final_validation")
    ev.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=list(ALL_ARMS))

    od = sub.add_parser("eval-ood-diag", help="Closed-loop (beta_max=0) diagnostic on NeuroMotion")
    od.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=list(TRAINABLE_ARMS))
    od.add_argument("--workers", type=int, default=4)
    od.add_argument("--threads", type=int, default=2)

    la = sub.add_parser("profile-latency", help="Measure 4-thread CPU latency for Step 1 arms")
    la.add_argument("--threads", type=int, default=4)

    ra = sub.add_parser("run-all", help="Run full cluster-native Step 1 pipeline end to end")
    ra.add_argument("--tmp-dir", type=Path, default=Path("/tmp/ensta_santiago_fdsi"))
    ra.add_argument("--dl-workers", type=int, default=1)
    ra.add_argument("--workers", type=int, default=4)
    ra.add_argument("--threads", type=int, default=2)
    ra.add_argument("--epochs", type=int, default=CLUSTER_EPOCHS)
    ra.add_argument("--no-verify", action="store_true")

    args = parser.parse_args(argv)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    if args.command == "fetch-fdsi-train":
        fetch_fdsi_train(
            tmp_dir=args.tmp_dir,
            workers=args.dl_workers if hasattr(args, "dl_workers") else args.workers,
        )
    elif args.command == "build-cluster-dataset":
        build_cluster_dataset(workers=args.workers, threads=args.threads)
    elif args.command == "export-labels":
        m = export_labels_bundle()
        print("Exported bundle entries:", len(m["entries"]))
    elif args.command == "train":
        train_arms(args.arms, args.seeds, epochs=args.epochs, verify=not args.no_verify)
    elif args.command == "select":
        select_arms(args.arms)
    elif args.command == "eval-sub04":
        res = evaluate_sub04_open_loop(args.arms)
        for k, v in res["effects"].items():
            print(f"sub-04 {k}: global={v['global_roa_pct']}, ramp5s={v['ramp5s_roa_pct']}")
    elif args.command == "eval-ood-diag":
        res = evaluate_ood_diagnostic(args.arms, workers=args.workers, threads=args.threads)
        for cond in nm.CONDITIONS:
            eff = res["by_condition"][cond]["effects"]
            val = eff.get("setrec_vel_vs_setrec24_ctrl", {}).get("global_roa_pct")
            print(f"OOD {cond}: vel_vs_ctrl={val}")
    elif args.command == "profile-latency":
        profile_step1_latency(threads=args.threads)
    elif args.command == "run-all":
        needs_train = any(
            not (FOLDER / "models" / arm / f"seed{s}/complete.json").exists()
            for arm in TRAINABLE_ARMS
            for s in SEEDS
        )
        needs_select = any(
            not (FOLDER / "models" / arm / "selected.json").exists() for arm in TRAINABLE_ARMS
        )
        needs_sub04 = not (FOLDER / "sub04_open_loop_analysis.json").exists()
        needed_splits: list[str] = []
        if needs_train:
            needed_splits.append("training")
        if needs_train or needs_select:
            needed_splits.append("validation")
        if needs_sub04:
            needed_splits.append("final_validation")

        if needs_train:
            fetch_fdsi_train(tmp_dir=args.tmp_dir, workers=args.dl_workers)
        if needed_splits:
            build_cluster_dataset(
                workers=args.workers, threads=args.threads, splits=tuple(needed_splits)
            )
            if FDSI_TRAIN_DATA != DATA and FDSI_TRAIN_DATA.exists():
                shutil.rmtree(FDSI_TRAIN_DATA, ignore_errors=True)
                print(
                    f"[run-all] Cleaned temporary sub-01..03 data in {FDSI_TRAIN_DATA}", flush=True
                )
        train_arms(list(TRAINABLE_ARMS), list(SEEDS), epochs=args.epochs, verify=not args.no_verify)
        select_arms(list(TRAINABLE_ARMS))
        sub04 = evaluate_sub04_open_loop(list(ALL_ARMS))
        print("=== SUB-04 OPEN-LOOP EFFECTS ===", flush=True)
        for k, v in sub04["effects"].items():
            print(f"  {k}: global={v['global_roa_pct']} | ramp5s={v['ramp5s_roa_pct']}", flush=True)
        ood = evaluate_ood_diagnostic(
            list(TRAINABLE_ARMS), workers=args.workers, threads=args.threads
        )
        print("=== NEUROMOTION CLOSED-LOOP (beta_max=0) EFFECTS ===", flush=True)
        for cond in nm.CONDITIONS:
            eff = ood["by_condition"][cond]["effects"]
            for k in (
                "setrec_vel_vs_setrec24_ctrl",
                "setrec_attn3_vs_setrec24_ctrl",
                "setrec_vel_attn3_vs_setrec24_ctrl",
                "setrec_vel_vs_setrec_attn3",
            ):
                if k in eff:
                    print(f"  {cond:20s} {k:34s}: {eff[k]['global_roa_pct']}", flush=True)
        profile_step1_latency(threads=4)


if __name__ == "__main__":
    main()
