"""EMBC 2027 Phase 3 (Step 1): Velocity representation vs self-attention horizon ablation.

Isolates why frozen ``setrec24`` tied L2 on fast out-of-distribution ``triangular-ramp3s``
(13.3 deg/s, half-period 3 s) despite beating L2 by +4.02 pp on ``sinusoid-0.1Hz``
(12.6 deg/s, half-period 5 s). Diagnostics showed:
  1. Legacy 1-step unsigned speed ``|q_t - q_{t-1}|/0.1s`` is noise-dominated and ignored
     by P3 (input weight norm 0.396, rank 24/25) and absent from the GRU summary.
  2. Legacy 2-s displacement ``dq_2s = q_t - q_{t-20}`` is the #1 largest input weight in
     P3's GRU (norm 5.316), but aliases across 3-s ramp corners (wrong sign 30.8% of the
     time, magnitude 1.65x outside training).

This module implements a clean 2x2 open-loop screening experiment on the exact P2 training
and validation data (420 sub-01..03 trajectories, sub-04 validation/TPE, zero sub-05
access) without modifying any frozen module or sealed output:

  - ``setrec24_ref``   : frozen P2 setrec24 control (1 prev batch, legacy [q, dq_2s]).
  - ``setrec_vel``     : 1 prev batch + causal multi-scale OLS kinematics (0.5 s & 2.0 s
                         slopes, smooth speed, 0.3 s acceleration, asinh-compressed) fed
                         to candidates, GRU, and zero-lag velocity-aware FiLM([h_{t-1}, kin_t]).
  - ``setrec_attn3``   : 2 prev batches (t-2, t-1, t = 300 ms) + legacy [q, dq_2s].
  - ``setrec_vel_attn3``: both wider attention (300 ms) and multi-scale velocity GRU/FiLM.

After sub-04 open-loop evaluation, all four frozen Step-1 arms are also diagnosed in closed
loop (``beta_max=0``, no L2 memory) on the existing confirmatory NeuroMotion recordings
(including OOD ``ramp3s`` and ``sinusoid-0.1Hz``) and profiled for CPU head latency.
"""

from __future__ import annotations

import argparse
import math
import os
import time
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
    OUTPUT,
    VALIDATION,
    guard,
    now,
    records,
    sha256,
    stub,
    write_new,
)
from .context_c4 import BATCH, BUDGET, CHUNK, CONTEXT_EPOCHS, Layout, load_context
from .data import load_record
from .embc_cluster import attach_component_timers, make_nomem_settings
from .memory_experiment import SEEDS, objective_value, read
from .memory_loop import MemoryConfig, make_memory_adapter
from .observer import load_observer
from .posture_c4 import LAG_BATCHES, hold_calibration, l2_paths
from .posture_c4 import key as posture_key
from .train_likelihood import decode_record, labelled, quick_scores

FOLDER = OUTPUT / "EMBC_step1_velocity"
BUNDLE_DIR = FOLDER / "labels"
MANIFEST_PATH = FOLDER / "bundle_manifest.json"
P2_FOLDER = OUTPUT / "P2_context_c4"

FS = 2048
DT_BATCH = BATCH / FS  # ~0.099609375 s
VEL_SCALE = 0.20  # 8 deg/s (fastest training ramp5s) in normalized [0, 1] units/s
BOOTSTRAP = 2000

EDGES_1 = (1, 2, 3, 4, 6, 9, 13, 19, 28, 41, 61, 91, 136, 204, 300)
EDGES_2 = (1, 2, 3, 4, 6, 9, 13, 19, 28, 41, 61, 91, 136, 204, 300, 410, 520)

ARM_SPECS: dict[str, dict] = {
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
    # Precompute weights for full window
    x_full = np.arange(window, dtype=np.float64) - 0.5 * (window - 1)
    w_full = x_full / (float(np.dot(x_full, x_full)) * dt)
    # Warm-up prefix (t = 1 .. min(window - 2, n - 1))
    prefix_end = min(window - 1, n)
    for t in range(1, prefix_end):
        seg = q[: t + 1]
        x = np.arange(t + 1, dtype=np.float64) - 0.5 * t
        out[t] = float(np.dot(x, seg) / (float(np.dot(x, x)) * dt))
    if n >= window:
        # Vectorized sliding dot product using strictly past/current samples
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
        # x: [S, K, W]; previous: [S, P*K, W]; bucket: [S, K, (P+1)*K]; valid: [S, (P+1)*K]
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
        """Return (logits [M, C, K], updated GRU hidden [1, M, W]).

        Strictly causal: batch c's FiLM uses h_{c-1} (and optionally current EMG-only kin_c),
        and attention attends only to batches [c - prev_batches .. c].
        """
        x, valid = chunk["x"], chunk["valid"]
        m, c, k, _ = x.shape
        p = self.prev_batches
        w = self.spec["width"]
        e = self.embed(torch.cat([x.clamp(-6, 6), chunk["offset"][..., None]], dim=-1))
        # chunk["px"]: [M, C, P*K, F], chunk["poffset"]: [M, C, P*K]
        pe = self.embed(torch.cat([chunk["px"].clamp(-6, 6), chunk["poffset"][..., None]], dim=-1))

        if hidden is None:
            hidden = torch.zeros(1, m, w, device=x.device, dtype=e.dtype)
        mask = valid[..., None].float()
        count = mask.sum(dim=2)
        mean = (e * mask).sum(dim=2) / count.clamp_min(1.0)
        peak = e.masked_fill(~valid[..., None], -1e4).amax(dim=2) * (count > 0)
        kin = chunk["kin"]  # [M, C, kin_dim]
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
    # Order from oldest (t - prev_batches) to most recent (t - 1)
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
    """Streaming online head for VelocityContextLikelihood inside ClosedLoop/MemoryLoop.

    Exact mathematical equivalent of ``predict_velocity()`` executed one 100-ms batch at a
    time using only current and past C1 posture estimates.
    """

    def __init__(self, model: VelocityContextLikelihood, owner, units: int, *, device="cpu"):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.owner = owner
        self.units = int(units)
        self.prev_batches = model.prev_batches
        self.kinematics_mode = model.kinematics_mode
        self.kin_dim = kinematics_dim(self.kinematics_mode)
        self.hidden: torch.Tensor | None = None
        self.history: list[dict] = []  # newest at the end, max length prev_batches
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
        # Causal slice of at most last 25 batches is sufficient for window=21 + accel lag 3
        q_win = np.asarray(self.q_history[-25:], dtype=np.float64)
        kin_t = compute_kinematics(q_win, self.kinematics_mode)[-1]  # (kin_dim,) float32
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
        # Pad missing oldest batches with zeros/False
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
# 4. Compact Lossless Label+Posture Sidecar (for fast cluster training without raw sub-01..03)
# --------------------------------------------------------------------------------------


def export_labels_bundle() -> dict:
    """Export compact pre-labelled metadata, targets, and C1 posture for all 460 P2 trajectories.

    Runs locally on Windows where L1/training_cache and P1_posture_c4 live. Strictly
    guards subjects (sub-01..04 only; sub-05 is never touched).
    """
    if MANIFEST_PATH.exists():
        return read(MANIFEST_PATH)

    from .posture_c4 import FINAL as L2_FINAL
    from .posture_c4 import FOLDER as P1_FOLDER

    p1_manifest = read(P1_FOLDER / "posture_manifest.json")["sources"]
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    train_list = [(p, c, "training") for p, c in l2_paths("training")]
    val_list = [(p, c, "validation") for p, c in l2_paths("validation")[-20:]]
    final_list = [
        (L2_FINAL / f"events/{stub(*c)}.npz", c, "final_validation") for c in records(VALIDATION)
    ]

    entries: dict[str, dict] = {}
    for split_name, items in [
        ("training", train_list),
        ("validation", val_list),
        ("final_validation", final_list),
    ]:
        split_keys = []
        for idx_i, (ev_path, case, phase_tag) in enumerate(items):
            role = "training" if phase_tag == "training" else "validation"
            guard(case[0], role)
            rel = ev_path.relative_to(OUTPUT).as_posix()
            k = posture_key(ev_path)
            q_path = P1_FOLDER / "posture" / f"{k}.npy"
            if sha256(q_path) != p1_manifest[rel]["q_sha256"]:
                raise ValueError(f"Posture checksum mismatch for {rel}")
            q = np.load(q_path).astype(np.float32)

            sidecar_path = BUNDLE_DIR / f"{k}.npz"
            if phase_tag in ("training", "validation"):
                ev = labelled(ev_path, case, role)
                rec = ev["record"]
                cfg = rec["config"]
                counts = np.array([len(ref) for ref in ev["truth"]], dtype=np.int64)
                truth_times = np.concatenate(ev["truth"]) if len(ev["truth"]) else np.empty(0, int)
                truth_edges = np.r_[0, np.cumsum(counts)]
                np.savez_compressed(
                    sidecar_path,
                    target=np.asarray(ev["target"], dtype=np.uint8),
                    keep=np.asarray(ev["keep"], dtype=bool),
                    truth_times=truth_times.astype(np.int64),
                    truth_edges=truth_edges.astype(np.int64),
                    q=q,
                )
                meta = dict(
                    key=k,
                    split=split_name,
                    case=list(case),
                    events_rel=rel,
                    events_sha256=sha256(ev_path),
                    sidecar_rel=sidecar_path.relative_to(FOLDER).as_posix(),
                    sidecar_sha256=sha256(sidecar_path),
                    samples=int(len(rec["raw"])),
                    units=int(rec["calibration"].spikes.shape[1]),
                    fs=int(cfg.fs),
                    batch_size=int(cfg.batch_size),
                    distance=int(cfg.spike_min_dist),
                    gt_indices=np.asarray(rec["calibration"].gt_matched_indices).tolist(),
                )
            else:
                # final_validation: no labels exported here; scored via official sub-04 GT
                rec = load_record(*case, phase="validation")
                cfg = rec["config"]
                np.savez_compressed(sidecar_path, q=q)
                meta = dict(
                    key=k,
                    split=split_name,
                    case=list(case),
                    events_rel=rel,
                    events_sha256=sha256(ev_path),
                    sidecar_rel=sidecar_path.relative_to(FOLDER).as_posix(),
                    sidecar_sha256=sha256(sidecar_path),
                    samples=int(len(rec["raw"])),
                    units=int(rec["calibration"].spikes.shape[1]),
                    fs=int(cfg.fs),
                    batch_size=int(cfg.batch_size),
                    distance=int(cfg.spike_min_dist),
                    gt_indices=np.asarray(rec["calibration"].gt_matched_indices).tolist(),
                )
            entries[k] = meta
            split_keys.append(k)
            if (idx_i + 1) % 60 == 0 or idx_i + 1 == len(items):
                print(f"[export-labels] {split_name}: {idx_i + 1}/{len(items)}", flush=True)

    manifest = dict(
        exported_at_utc=now(),
        scope="Lossless pre-labelled P2 train/val + posture bundle (sub-01..04 only)",
        splits={
            s: [k for k, v in entries.items() if v["split"] == s]
            for s in ("training", "validation", "final_validation")
        },
        entries=entries,
    )
    write_new(MANIFEST_PATH, manifest)
    return manifest


def load_bundle_trajectory(entry: dict, *, verify: bool = False) -> tuple[dict, np.ndarray]:
    """Load one trajectory (events dict + posture q) from events .npz + compact sidecar."""
    ev_path = OUTPUT / entry["events_rel"]
    sc_path = FOLDER / entry["sidecar_rel"]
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
# 5. Step 1 Training & Sub-04 TPE Selection (exact P2 recipe)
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
    epochs: int = CONTEXT_EPOCHS,
    verify: bool = True,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Step 1 training")
    manifest = read(MANIFEST_PATH)
    # Check if any work remains before preloading 420 trajectories into RAM
    pending = [
        (arm, seed)
        for arm in arms
        for seed in seeds
        if not (FOLDER / "models" / arm / f"seed{seed}/complete.json").exists()
    ]
    if not pending:
        print("[train] All requested arms/seeds already complete.", flush=True)
        return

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
    """TPE (threshold, strength) selection strictly on sub-04 L2 round-3 validation."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    manifest = read(MANIFEST_PATH)
    val_data = _preload_split(manifest, "validation", verify=False)
    val_events = [ev for ev, _ in val_data]
    baseline_precision = read(OUTPUT / "L0/validation/summary.json")["precision_pct"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    results = {}
    for arm in arms:
        folder = FOLDER / "models" / arm
        sel_path = folder / "selected.json"
        if sel_path.exists():
            results[arm] = read(sel_path)
            continue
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
            scope="sub-04 L2 round-3 validation only (identical to P2)",
        )
        write_new(sel_path, out)
        results[arm] = out
        print(
            f"[select] {arm}: params={winner['parameters']} obj={winner['median_objective']:.3f}",
            flush=True,
        )
    return results


# --------------------------------------------------------------------------------------
# 6. Open-Loop Evaluation on sub-04 final_validation (exact P2 benchmark)
# --------------------------------------------------------------------------------------


def _predict_ref_p2(model, events: dict, q: np.ndarray, device: str) -> np.ndarray:
    """Run frozen P2 ContextLikelihood('setrec') using bundle events + posture q."""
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
    """Seal open-loop decisions on L2 final_validation (20 sub-04 records) and score."""
    from .evaluate import score_record
    from .posture_c4 import posture_strata

    analysis_path = FOLDER / "sub04_open_loop_analysis.json"
    if analysis_path.exists():
        return read(analysis_path)

    arms_to_run = list(arms or ALL_ARMS)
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
        if arm != "setrec24_ref":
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
            "Step 1 open-loop evaluation on sealed L2 final_validation "
            "(sub-04, 20 records, 124 instances)"
        ),
        arms=arms_to_run,
        validation_bce=bce,
        point_values=point,
        effects=effects,
    )
    write_new(analysis_path, out)
    return out


# --------------------------------------------------------------------------------------
# 7. Closed-Loop OOD Diagnostic (beta_max=0) on Confirmatory NeuroMotion Suite + Latency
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

    arms_to_run = list(arms or ALL_ARMS)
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

    # Seal predictions before scoring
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

    # Include existing sealed Phase-2 Pareto, L2, and P3-nomem scores for direct comparison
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
                if not clusters:
                    clusters[(row["subject"], row["condition"], row["gt_unit"])].append(k)
        rows_by_arm[label] = arm_rows

    # Rebuild clusters cleanly if pareto wasn't present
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
            if arm != "setrec24_ref" and "setrec24_ref_seed0" in rows_by_arm:
                table[f"{arm}_vs_setrec24_ref"] = {
                    **cc.mean_of(arm, 1),
                    **cc.mean_of("setrec24_ref", -1),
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
            "Step 1 closed-loop (beta_max=0) OOD diagnostic of open-loop heads on "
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
    for arm in ALL_ARMS:
        if arm == "setrec24_ref":
            params = read(P2_FOLDER / "setrec24/selected.json")["selection"]["parameters"]
            adapter = cc.make_context_adapter(
                rec,
                load_context(P2_FOLDER / "setrec24/seed0/model.pt"),
                settings=settings,
                **params,
            )
            n_params = sum(p.numel() for p in adapter.head.model.parameters())
        else:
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


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("export-labels", help="Export compact pre-labelled P2 sidecar (run locally)")

    tr = sub.add_parser("train", help="Train Step 1 open-loop arms on CUDA GPU")
    tr.add_argument("--arms", nargs="+", choices=TRAINABLE_ARMS, default=list(TRAINABLE_ARMS))
    tr.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    tr.add_argument("--epochs", type=int, default=CONTEXT_EPOCHS)
    tr.add_argument("--no-verify", action="store_true")

    se = sub.add_parser("select", help="Run sub-04 TPE selection for Step 1 arms")
    se.add_argument("--arms", nargs="+", choices=TRAINABLE_ARMS, default=list(TRAINABLE_ARMS))

    ev = sub.add_parser("eval-sub04", help="Seal and score sub-04 open-loop final_validation")
    ev.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=list(ALL_ARMS))

    od = sub.add_parser("eval-ood-diag", help="Closed-loop (beta_max=0) diagnostic on NeuroMotion")
    od.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=list(ALL_ARMS))
    od.add_argument("--workers", type=int, default=4)
    od.add_argument("--threads", type=int, default=2)

    la = sub.add_parser("profile-latency", help="Measure 4-thread CPU latency for all Step 1 arms")
    la.add_argument("--threads", type=int, default=4)

    ra = sub.add_parser(
        "run-all", help="Run train -> select -> eval-sub04 -> eval-ood-diag -> latency"
    )
    ra.add_argument("--workers", type=int, default=4)
    ra.add_argument("--threads", type=int, default=2)
    ra.add_argument("--no-verify", action="store_true")

    args = parser.parse_args(argv)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    if args.command == "export-labels":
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
        for cond in ("triangular-ramp5s", "triangular-ramp3s", "sinusoid-0.1Hz"):
            print(
                f"OOD {cond}:",
                res["by_condition"][cond]["effects"]
                .get("setrec_vel_vs_setrec24_ref", {})
                .get("global_roa_pct"),
            )
    elif args.command == "profile-latency":
        profile_step1_latency(threads=args.threads)
    elif args.command == "run-all":
        train_arms(list(TRAINABLE_ARMS), list(SEEDS), verify=not args.no_verify)
        select_arms(list(TRAINABLE_ARMS))
        sub04 = evaluate_sub04_open_loop(list(ALL_ARMS))
        print("=== SUB-04 OPEN-LOOP EFFECTS ===", flush=True)
        for k, v in sub04["effects"].items():
            print(f"  {k}: global={v['global_roa_pct']} | ramp5s={v['ramp5s_roa_pct']}", flush=True)
        ood = evaluate_ood_diagnostic(list(ALL_ARMS), workers=args.workers, threads=args.threads)
        print("=== NEUROMOTION CLOSED-LOOP (beta_max=0) EFFECTS ===", flush=True)
        for cond in nm.CONDITIONS:
            eff = ood["by_condition"][cond]["effects"]
            for k in (
                "setrec_vel_vs_setrec24_ref",
                "setrec_attn3_vs_setrec24_ref",
                "setrec_vel_attn3_vs_setrec24_ref",
            ):
                if k in eff:
                    print(f"  {cond:20s} {k:32s}: {eff[k]['global_roa_pct']}", flush=True)
        profile_step1_latency(threads=4)


if __name__ == "__main__":
    main()
