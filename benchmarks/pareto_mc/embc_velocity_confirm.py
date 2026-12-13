"""EMBC 2027 Phase 3 (Step 2): Sealed confirmatory NeuroMotion cohort (conf-04..06).

Evaluates the preregistered Step 1 winner ``setrec_vel`` (trained strictly on FDSI
sub-01..03, selected and TPE-tuned strictly on FDSI sub-04) head-to-head against frozen
``Pareto``, ``L2``, ``P3 no mem``, and ``setrec24_ctrl`` on three brand-new unseen virtual
subjects (``conf-04..06``, seeds 210604-210606, 24 recordings) with zero retraining,
zero threshold retuning, and SHA-256 sealing of all spike predictions before scoring.

Storage discipline (Mesogip NFS-friendly):
  - Bulky NeuroMotion container (.sif) and raw/noisy EMG .npz files (~2.5 GB) stay in
    node-local /tmp (via ``EMBC_STEP2_EMG_DIR``) and are removed on job exit.
  - Only compact ground-truth spikes/angles, 5-s CBSS calibrations, compressed spike
    predictions, per-record scores, and final JSON analyses (<35 MB total) persist on NFS.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from . import closed_context as cc
from . import embc_neuromotion as nm
from . import embc_velocity as vel
from .backbone import build, replay
from .common import OUTPUT, ROOT, now, reference, sha256, write_new
from .context_c4 import load_context
from .embc_cluster import make_nomem_settings
from .evaluate import ramp_cycles
from .memory_experiment import SEEDS, read

FOLDER = OUTPUT / "EMBC_step2_confirm"
EMG_SCRATCH = Path(os.environ.get("EMBC_STEP2_EMG_DIR", FOLDER / "emg_tmp")).resolve()

STEP2_SUBJECTS = (
    ("conf-04", 210604),
    ("conf-05", 210605),
    ("conf-06", 210606),
)

ARM_FAMILIES = ("pareto", "l2", "p3_nomem", "setrec24_ctrl", "setrec_vel")


def all_step2_cases() -> list[tuple[str, str, int]]:
    return [
        (subj, cond, snr) for subj, _ in STEP2_SUBJECTS for cond in nm.CONDITIONS for snr in nm.SNRS
    ]


def _arm_specs() -> dict[str, dict]:
    """Return frozen specs for all 13 confirmatory arm runs (zero retraining/retuning)."""
    l2_h = cc.l2_heads()
    p3_h = cc.final_heads()
    ctrl_params = read(vel.FOLDER / "models/setrec24_ctrl/selected.json")["selection"]["parameters"]
    vel_params = read(vel.FOLDER / "models/setrec_vel/selected.json")["selection"]["parameters"]

    specs: dict[str, dict] = {"pareto": {"kind": "pareto", "disable_memory": False}}
    for seed in SEEDS:
        specs[f"l2_seed{seed}"] = {
            "kind": "l2",
            "checkpoint": l2_h[seed]["checkpoint"],
            "parameters": l2_h[seed]["parameters"],
            "disable_memory": False,
        }
        specs[f"p3_nomem_seed{seed}"] = {
            "kind": "p3_nomem",
            "checkpoint": p3_h[seed]["checkpoint"],
            "parameters": p3_h[seed]["parameters"],
            "disable_memory": True,
        }
        specs[f"setrec24_ctrl_seed{seed}"] = {
            "kind": "velocity_head",
            "arm": "setrec24_ctrl",
            "checkpoint": str(
                (vel.FOLDER / f"models/setrec24_ctrl/seed{seed}/model.pt").relative_to(OUTPUT)
            ).replace("\\", "/"),
            "parameters": ctrl_params,
            "disable_memory": True,
        }
        specs[f"setrec_vel_seed{seed}"] = {
            "kind": "velocity_head",
            "arm": "setrec_vel",
            "checkpoint": str(
                (vel.FOLDER / f"models/setrec_vel/seed{seed}/model.pt").relative_to(OUTPUT)
            ).replace("\\", "/"),
            "parameters": vel_params,
            "disable_memory": True,
        }
    return specs


# --------------------------------------------------------------------------------------
# 1. Containerized NeuroMotion generation (bulky EMGs in /tmp, compact GT on NFS)
# --------------------------------------------------------------------------------------


def generate_step2_dataset(
    sif_path: Path,
    *,
    subjects=STEP2_SUBJECTS,
    conditions=nm.CONDITIONS,
) -> None:
    """Generate conf-04..06 via official NeuroMotion container into EMG_SCRATCH."""
    engine = nm._detect_container_engine()
    script_path = ROOT / "external/pareto_mc_muniverse/src/muniverse/datasets/_run_neuromotion.py"
    if not script_path.exists():
        raise FileNotFoundError(
            f"Missing MUniverse runner script: {script_path}. "
            "Clone https://github.com/dfarinagroup/muniverse into external/pareto_mc_muniverse."
        )
    if not sif_path.exists():
        raise FileNotFoundError(f"Container image not found: {sif_path}")

    gt_root = FOLDER / "ground_truth"
    gt_root.mkdir(parents=True, exist_ok=True)
    EMG_SCRATCH.mkdir(parents=True, exist_ok=True)
    use_gpu = torch.cuda.is_available()

    for subject, seed in subjects:
        gt_dir = gt_root / subject
        noisy_dir = EMG_SCRATCH / subject / "noisy"
        gt_dir.mkdir(parents=True, exist_ok=True)
        noisy_dir.mkdir(parents=True, exist_ok=True)

        muaps_cache: dict[str, np.ndarray] = {}
        selected_cols_subject: list[int] | None = None

        for cond_idx, condition in enumerate(conditions):
            base = f"{subject}_FDSI_{condition}"
            spikes_path = gt_dir / f"{base}_spikes.npz"
            angle_path = gt_dir / f"{base}_angle.npz"
            meta_path = gt_dir / f"{base}_metadata.json"

            all_noisy_exist = all(
                (noisy_dir / f"{nm.record_stub(subject, condition, snr)}_emg.npz").exists()
                for snr in nm.SNRS
            )
            if spikes_path.exists() and angle_path.exists() and all_noisy_exist:
                print(f"[SKIP] {base} already present in scratch/GT", flush=True)
                continue

            effort, angle = nm.make_profiles(condition)
            cfg = nm.make_neuromotion_config(seed + cond_idx * 1000)

            with tempfile.TemporaryDirectory(prefix=f"nm2_{subject}_{condition}_") as tmp:
                run_dir = Path(tmp)
                (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
                inputs = {"effort_profile": effort, "angle_profile": angle}
                if muaps_cache:
                    inputs["muaps"] = muaps_cache["muaps"]
                    inputs["muap_angle_labels"] = muaps_cache["muap_angle_labels"]
                np.savez(run_dir / "input_data.npz", **inputs)

                print(
                    f"[GEN] {base} (seed={seed}, reuse_muaps={bool(muaps_cache)}, gpu={use_gpu})",
                    flush=True,
                )
                nm._run_container(engine, sif_path, script_path, run_dir, use_gpu=use_gpu)

                with np.load(run_dir / "emg_data.npz", allow_pickle=True) as arc:
                    emg_3d = np.asarray(arc["emg"], dtype=np.float32)
                    spikes_obj = arc["spikes"]
                    if not muaps_cache:
                        muaps_cache["muaps"] = np.asarray(arc["muaps"], dtype=np.float32)
                        muaps_cache["muap_angle_labels"] = np.asarray(arc["muap_angle_labels"])

            if selected_cols_subject is None:
                clean_emg, selected_cols_subject = nm.select_optimal_10x10(emg_3d)
            else:
                sub = emg_3d[:, selected_cols_subject, :]
                clean_emg = np.ascontiguousarray(sub.reshape(100, -1).T, dtype=np.float32)

            binary_spikes = nm.spikes_list_to_binary(spikes_obj, len(angle))
            if not spikes_path.exists():
                np.savez_compressed(spikes_path, spikes=binary_spikes)
            if not angle_path.exists():
                np.savez_compressed(angle_path, angle=angle)

            noisy_hashes: dict[str, str] = {}
            for snr in nm.SNRS:
                noise_seed = seed * 10 + cond_idx * 100 + snr
                noisy_emg = nm.add_gaussian_noise(clean_emg, snr, noise_seed)
                noisy_path = noisy_dir / f"{nm.record_stub(subject, condition, snr)}_emg.npz"
                np.savez_compressed(noisy_path, emg=noisy_emg)
                noisy_hashes[str(snr)] = sha256(noisy_path)

            if not meta_path.exists():
                write_new(
                    meta_path,
                    {
                        "generated_at_utc": now(),
                        "subject": subject,
                        "subject_seed": seed,
                        "condition": condition,
                        "fs": nm.FS,
                        "duration_s": nm.DURATION_S,
                        "selected_columns": selected_cols_subject,
                        "n_units_total": int(binary_spikes.shape[1]),
                        "n_active_units": int((binary_spikes.sum(0) > 0).sum()),
                        "noisy_emg_sha256": noisy_hashes,
                        "container": str(sif_path.name),
                        "engine": engine,
                    },
                )
            active_count = int((binary_spikes.sum(0) > 0).sum())
            print(f"[DONE] {base}: emg={clean_emg.shape}, active_units={active_count}", flush=True)

        muaps_cache.clear()


# --------------------------------------------------------------------------------------
# 2. 5-second CBSS calibration (exact FDSI recipe)
# --------------------------------------------------------------------------------------


def _calibrate_one(args: tuple[str, str, int, int]) -> tuple[str, int]:
    subject, condition, snr, threads = args
    torch.set_num_threads(threads)
    reference()
    from adapt_decomp import CBSS

    name = nm.record_stub(subject, condition, snr)
    cal_dir = FOLDER / "calibration" / subject
    cal_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = cal_dir / f"{name}_cbss.pkl"
    meta_path = cal_dir / f"{name}_cbss.json"
    if pkl_path.exists() and meta_path.exists():
        return name, read(meta_path)["n_units_kept"]

    noisy_path = EMG_SCRATCH / subject / "noisy" / f"{name}_emg.npz"
    spikes_path = FOLDER / "ground_truth" / subject / f"{subject}_FDSI_{condition}_spikes.npz"
    with np.load(noisy_path, allow_pickle=False) as arc:
        emg = np.asarray(arc["emg"], dtype=np.float32)
    with np.load(spikes_path, allow_pickle=False) as arc:
        gt_binary = np.asarray(arc["spikes"], dtype=np.uint8)

    n_cal = int(nm.CALIB_S * nm.FS)
    timestamps = np.arange(n_cal, dtype=np.float64) / nm.FS
    cfg = nm.fdsi_cbss_config(random_seed=42)
    raw_res = CBSS(cfg).decompose(emg[:n_cal], timestamps)
    try:
        selected = raw_res.select_supervised(gt_binary[:n_cal], roa_th=0.9, fs=nm.FS)
        n_kept = int(selected.spikes.shape[1])
        selected.save(pkl_path)
    except ValueError as err:
        write_new(
            meta_path,
            {"calibrated_at_utc": now(), "record": name, "n_units_kept": 0, "warning": str(err)},
        )
        return name, 0

    write_new(
        meta_path,
        {
            "calibrated_at_utc": now(),
            "record": name,
            "n_units_raw": int(raw_res.spikes.shape[1]),
            "n_units_kept": n_kept,
            "gt_matched_indices": [int(x) for x in selected.gt_matched_indices],
            "calib_roa": [float(x) for x in selected.roa],
            "pkl_sha256": sha256(pkl_path),
        },
    )
    return name, n_kept


def calibrate_step2(*, workers: int = 8, threads: int = 2) -> None:
    tasks = [(s, c, n, threads) for s, c, n in all_step2_cases()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_calibrate_one, t) for t in tasks]
        for fut in as_completed(futs):
            name, kept = fut.result()
            print(f"[CALIB] {name}: kept={kept} units (RoA>=0.9)", flush=True)


# --------------------------------------------------------------------------------------
# 3. Sealed closed-loop evaluation + scoring + pooled conf-01..06 synthesis
# --------------------------------------------------------------------------------------


def _load_step2_record(subject: str, condition: str, snr: int) -> dict:
    reference()
    from adapt_decomp import CBSSResult

    name = nm.record_stub(subject, condition, snr)
    emg_path = EMG_SCRATCH / subject / "noisy" / f"{name}_emg.npz"
    cal_path = FOLDER / "calibration" / subject / f"{name}_cbss.pkl"
    with np.load(emg_path, allow_pickle=False) as arc:
        raw = torch.from_numpy(np.asarray(arc["emg"], dtype=np.float32))
    calibration = CBSSResult.load(cal_path)
    config = nm.fdsi_adapt_config()
    return {
        "raw": raw,
        "calibration": calibration,
        "config": config,
        "subject": subject,
        "condition": condition,
        "snr_db": snr,
        "raw_sha256": sha256(emg_path),
        "calibration_sha256": sha256(cal_path),
    }


def _eval_step2_task(arguments) -> str:
    arm_dir, case, spec, threads = arguments
    torch.set_num_threads(threads)
    subject, condition, snr = case
    name = nm.record_stub(subject, condition, snr)
    meta_path = arm_dir / "metadata" / f"{name}.json"
    if meta_path.exists():
        return name

    cal_path = FOLDER / "calibration" / subject / f"{name}_cbss.pkl"
    if not cal_path.exists():
        return f"{name} (skipped: 0 calibrated units)"

    record = _load_step2_record(subject, condition, snr)
    settings = cc.l2_settings()
    if spec["disable_memory"]:
        settings = make_nomem_settings(settings)

    kind = spec["kind"]
    if kind == "pareto":
        adapter = build(record["calibration"], copy.deepcopy(record["config"]))
    elif kind == "l2":
        adapter = cc.make_l2_adapter(
            record, OUTPUT / spec["checkpoint"], settings=settings, **spec["parameters"]
        )
    elif kind == "p3_nomem":
        adapter = cc.make_context_adapter(
            record,
            load_context(OUTPUT / spec["checkpoint"]),
            settings=settings,
            **spec["parameters"],
        )
    elif kind == "velocity_head":
        adapter = vel.make_velocity_adapter(
            record,
            vel.load_velocity_model(OUTPUT / spec["checkpoint"]),
            settings=settings,
            **spec["parameters"],
        )
    else:
        raise ValueError(f"Unknown arm kind: {kind!r}")

    pred = replay(record["raw"], adapter, collect_sources=False)
    pred.pop("sources", None)
    dest = arm_dir / "predictions" / f"{name}.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **pred)
    write_new(
        meta_path,
        {
            "predicted_at_utc": now(),
            "record": list(case),
            "spec": spec,
            "files": {dest.relative_to(arm_dir).as_posix(): sha256(dest)},
        },
    )
    return name


def _score_step2_record(arm_dir: Path, case: tuple[str, str, int]) -> dict | None:
    reference()
    from adapt_decomp import CBSSResult
    from adapt_decomp.spikes import rate_of_agreement_paired

    from benchmarks.robust_mvdr.phases import angle_phases, masked

    subject, condition, snr = case
    name = nm.record_stub(subject, condition, snr)
    cal_path = FOLDER / "calibration" / subject / f"{name}_cbss.pkl"
    pred_path = arm_dir / "predictions" / f"{name}.npz"
    if not cal_path.exists() or not pred_path.exists():
        return None

    score_path = arm_dir / "scores" / f"{name}.json"
    if score_path.exists():
        return read(score_path)

    cal = CBSSResult.load(cal_path)
    with np.load(pred_path, allow_pickle=False) as arc:
        binary = np.asarray(arc["spikes"], dtype=np.uint8)
    with np.load(
        FOLDER / "ground_truth" / subject / f"{subject}_FDSI_{condition}_spikes.npz",
        allow_pickle=False,
    ) as arc:
        truth = np.asarray(arc["spikes"], dtype=np.uint8)[:, cal.gt_matched_indices]
    with np.load(
        FOLDER / "ground_truth" / subject / f"{subject}_FDSI_{condition}_angle.npz",
        allow_pickle=False,
    ) as arc:
        angle = np.asarray(arc["angle"], dtype=np.float32)

    roa, _, lag = rate_of_agreement_paired(truth, binary, fs=nm.FS, tol_spike_ms=2)
    nr, npred = truth.sum(0), binary.sum(0)
    tp = np.rint(roa * (nr + npred) / (1 + roa))
    precision = np.divide(tp, npred, out=np.zeros_like(tp), where=npred > 0)
    recall = np.divide(tp, nr, out=np.zeros_like(tp), where=nr > 0)

    phases = angle_phases(angle, nm.FS)
    phase_scores = {
        k: (
            rate_of_agreement_paired(masked(truth, m), masked(binary, m), fs=nm.FS, tol_spike_ms=2)[
                0
            ].tolist()
            if m.sum() >= nm.FS
            else [None] * truth.shape[1]
        )
        for k, m in phases.items()
    }
    cycles = ramp_cycles(angle, nm.FS) if condition.startswith("triangular") else []
    cycle_scores = [
        rate_of_agreement_paired(truth[a:b], binary[a:b], fs=nm.FS, tol_spike_ms=2)[0].tolist()
        for a, b in cycles
    ]
    strata = cc.strata_for(truth, angle, binary)
    rows = []
    for j in range(truth.shape[1]):
        rows.append(
            {
                "subject": subject,
                "condition": condition,
                "snr_db": snr,
                "unit": j,
                "gt_unit": int(cal.gt_matched_indices[j]),
                "roa": float(roa[j]),
                "precision": float(precision[j]),
                "recall": float(recall[j]),
                "lag_samples": int(lag[j]),
                "phases": {k: v[j] for k, v in phase_scores.items()},
                "cycles": [vals[j] for vals in cycle_scores],
                "strata": {k: v[j] for k, v in strata.items()},
            }
        )
    out = {"record": name, "rows": rows}
    write_new(score_path, out)
    return out


def _confirmatory_effect_table() -> dict[str, dict[str, float]]:
    return {
        "setrec_vel_vs_pareto": {**cc.mean_of("setrec_vel", 1), "pareto": -1.0},
        "setrec_vel_vs_l2": {**cc.mean_of("setrec_vel", 1), **cc.mean_of("l2", -1)},
        "setrec_vel_vs_p3_nomem": {**cc.mean_of("setrec_vel", 1), **cc.mean_of("p3_nomem", -1)},
        "setrec_vel_vs_setrec24_ctrl": {
            **cc.mean_of("setrec_vel", 1),
            **cc.mean_of("setrec24_ctrl", -1),
        },
        "setrec24_ctrl_vs_p3_nomem": {
            **cc.mean_of("setrec24_ctrl", 1),
            **cc.mean_of("p3_nomem", -1),
        },
        "setrec24_ctrl_vs_l2": {**cc.mean_of("setrec24_ctrl", 1), **cc.mean_of("l2", -1)},
        "setrec24_ctrl_vs_pareto": {**cc.mean_of("setrec24_ctrl", 1), "pareto": -1.0},
        "p3_nomem_vs_l2": {**cc.mean_of("p3_nomem", 1), **cc.mean_of("l2", -1)},
        "p3_nomem_vs_pareto": {**cc.mean_of("p3_nomem", 1), "pareto": -1.0},
        "l2_vs_pareto": {**cc.mean_of("l2", 1), "pareto": -1.0},
    }


def _summarize_cohort(rows_by_arm: dict[str, dict], clusters: dict, scope: str) -> dict:
    table = _confirmatory_effect_table()

    def _subset(subset_keys: list) -> dict:
        if not subset_keys:
            return {}
        key_set = set(subset_keys)
        sub_clusters = {
            cname: [k for k in ckeys if k in key_set]
            for cname, ckeys in clusters.items()
            if any(k in key_set for k in ckeys)
        }
        sub_rows = {a: {k: rows_by_arm[a][k] for k in subset_keys} for a in rows_by_arm}
        point, effects = cc.bootstrap(sub_rows, sub_clusters, table)
        return {
            "n_instances": len(subset_keys),
            "n_clusters": len(sub_clusters),
            "point_values": point,
            "effects": effects,
        }

    all_keys = sorted(next(iter(rows_by_arm.values())))
    return {
        "analysed_at_utc": now(),
        "scope": scope,
        "arms": list(ARM_FAMILIES),
        "all_conditions": _subset(all_keys),
        "matched_conditions": _subset([k for k in all_keys if k[1] in nm.MATCHED_CONDITIONS]),
        "ood_conditions": _subset([k for k in all_keys if k[1] in nm.OOD_CONDITIONS]),
        "by_condition": {
            cond: _subset([k for k in all_keys if k[1] == cond]) for cond in nm.CONDITIONS
        },
    }


def evaluate_step2(*, workers: int = 8, threads: int = 2) -> tuple[dict, dict | None]:
    """Run sealed evaluation on conf-04..06 and compute both held-out & pooled analyses."""
    conf_path = FOLDER / "confirmatory_analysis.json"
    pooled_path = FOLDER / "pooled_conf01_06_analysis.json"
    if conf_path.exists() and pooled_path.exists():
        return read(conf_path), read(pooled_path)

    cases = [
        (s, c, n)
        for s, c, n in all_step2_cases()
        if (FOLDER / "calibration" / s / f"{nm.record_stub(s, c, n)}_cbss.pkl").exists()
    ]
    if not cases:
        raise RuntimeError("No calibrated Step 2 records found; run generate and calibrate first")

    specs = _arm_specs()
    arm_dirs: dict[str, Path] = {}
    for arm_name, spec in specs.items():
        arm_dir = FOLDER / "arms" / arm_name
        arm_dirs[arm_name] = arm_dir
        tasks = [(arm_dir, case, spec, threads) for case in cases]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for fut in as_completed([pool.submit(_eval_step2_task, t) for t in tasks]):
                print(f"[EVAL {arm_name}] {fut.result()}", flush=True)

    # Seal EVERY arm before opening any ground-truth score
    for arm_name, arm_dir in arm_dirs.items():
        seal_path = arm_dir / "sealed.json"
        if not seal_path.exists():
            files = {}
            for case in cases:
                meta = read(arm_dir / "metadata" / f"{nm.record_stub(*case)}.json")
                files.update(meta["files"])
            write_new(
                seal_path,
                {"sealed_at_utc": now(), "arm": arm_name, "files": files, "cases": cases},
            )
        else:
            seal = read(seal_path)
            for rel, digest in seal["files"].items():
                if sha256(arm_dir / rel) != digest:
                    raise ValueError(f"Sealed prediction changed: {arm_name}/{rel}")

    rows_step2: dict[str, dict] = {}
    clusters_step2: dict[tuple[str, str, int], list] = defaultdict(list)
    for arm_name, arm_dir in arm_dirs.items():
        arm_rows = {}
        for case in cases:
            scored = _score_step2_record(arm_dir, case)
            if scored is None:
                continue
            for row in scored["rows"]:
                k = (row["subject"], row["condition"], row["snr_db"], row["unit"])
                arm_rows[k] = row
                if arm_name == "pareto":
                    clusters_step2[(row["subject"], row["condition"], row["gt_unit"])].append(k)
        rows_step2[arm_name] = arm_rows

    if not conf_path.exists():
        conf_res = _summarize_cohort(
            rows_step2,
            clusters_step2,
            scope=(
                "Preregistered sealed confirmatory NeuroMotion cohort (conf-04..06, "
                "seeds 210604-210606, 24 recordings; zero retraining, zero threshold retuning)"
            ),
        )
        write_new(conf_path, conf_res)
    else:
        conf_res = read(conf_path)

    # Also build pooled 6-subject synthesis (conf-01..06, 48 recordings) if conf-01..03 scores exist
    pooled_res = _build_pooled_conf01_06(rows_step2, clusters_step2, pooled_path)
    return conf_res, pooled_res


def _build_pooled_conf01_06(
    rows_step2: dict[str, dict],
    clusters_step2: dict,
    pooled_path: Path,
) -> dict | None:
    if pooled_path.exists():
        return read(pooled_path)

    step1_sources: dict[str, Path] = {"pareto": nm.FOLDER / "arms/pareto"}
    for seed in SEEDS:
        step1_sources[f"l2_seed{seed}"] = nm.FOLDER / f"arms/l2_seed{seed}"
        step1_sources[f"p3_nomem_seed{seed}"] = nm.FOLDER / f"arms/p3_nomem_seed{seed}"
        step1_sources[f"setrec24_ctrl_seed{seed}"] = (
            vel.FOLDER / f"ood_arms/setrec24_ctrl_seed{seed}"
        )
        step1_sources[f"setrec_vel_seed{seed}"] = vel.FOLDER / f"ood_arms/setrec_vel_seed{seed}"

    if not all((p / "scores").exists() for p in step1_sources.values()):
        print("[pooled] Skipping conf-01..06 pooled synthesis (Step 1 scores missing)", flush=True)
        return None

    step1_cases = [
        (subj, cond, snr)
        for subj, _ in nm.CONFIRMATORY_SUBJECTS
        for cond in nm.CONDITIONS
        for snr in nm.SNRS
        if (
            nm.FOLDER / "calibration" / subj / f"{nm.record_stub(subj, cond, snr)}_cbss.pkl"
        ).exists()
    ]

    pooled_rows: dict[str, dict] = {a: dict(r) for a, r in rows_step2.items()}
    pooled_clusters: dict[tuple[str, str, int], list] = defaultdict(
        list, {k: list(v) for k, v in clusters_step2.items()}
    )

    for arm_name, src_dir in step1_sources.items():
        for case in step1_cases:
            sp = src_dir / "scores" / f"{nm.record_stub(*case)}.json"
            if not sp.exists():
                return None
            for row in read(sp)["rows"]:
                k = (row["subject"], row["condition"], row["snr_db"], row["unit"])
                pooled_rows[arm_name][k] = row
                if arm_name == "pareto":
                    pooled_clusters[(row["subject"], row["condition"], row["gt_unit"])].append(k)

    pooled_res = _summarize_cohort(
        pooled_rows,
        pooled_clusters,
        scope=(
            "Pooled 6-subject unseen NeuroMotion cohort (conf-01..06, seeds 210601-210606, "
            "48 recordings; all heads frozen strictly on FDSI sub-01..04)"
        ),
    )
    write_new(pooled_path, pooled_res)
    return pooled_res


def _needs_emg() -> bool:
    cases = all_step2_cases()
    for s, c, n in cases:
        if not (FOLDER / "calibration" / s / f"{nm.record_stub(s, c, n)}_cbss.json").exists():
            return True
    specs = _arm_specs()
    for arm_name in specs:
        for s, c, n in cases:
            cal = FOLDER / "calibration" / s / f"{nm.record_stub(s, c, n)}_cbss.pkl"
            if cal.exists():
                meta = FOLDER / "arms" / arm_name / "metadata" / f"{nm.record_stub(s, c, n)}.json"
                if not meta.exists():
                    return True
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    ge = sub.add_parser("generate", help="Generate conf-04..06 via NeuroMotion container into /tmp")
    ge.add_argument("--sif", type=Path, required=True)

    ca = sub.add_parser("calibrate", help="Run 5-s FDSI CBSS calibrations on conf-04..06")
    ca.add_argument("--workers", type=int, default=8)
    ca.add_argument("--threads", type=int, default=2)

    ev = sub.add_parser(
        "evaluate", help="Run sealed evaluation on conf-04..06 + pooled conf-01..06"
    )
    ev.add_argument("--workers", type=int, default=8)
    ev.add_argument("--threads", type=int, default=2)

    ra = sub.add_parser("run-all", help="Run full Step 2 confirmatory pipeline end to end")
    ra.add_argument("--sif", type=Path, required=True)
    ra.add_argument("--workers", type=int, default=8)
    ra.add_argument("--threads", type=int, default=2)

    args = parser.parse_args(argv)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    if args.command == "generate":
        generate_step2_dataset(args.sif)
    elif args.command == "calibrate":
        calibrate_step2(workers=args.workers, threads=args.threads)
    elif args.command == "evaluate":
        conf_res, pooled_res = evaluate_step2(workers=args.workers, threads=args.threads)
        _print_summary("CONFIRMATORY conf-04..06 (HELD-OUT)", conf_res)
        if pooled_res is not None:
            _print_summary("POOLED conf-01..06 (6 SUBJECTS)", pooled_res)
    elif args.command == "run-all":
        if _needs_emg():
            generate_step2_dataset(args.sif)
            calibrate_step2(workers=args.workers, threads=args.threads)
        conf_res, pooled_res = evaluate_step2(workers=args.workers, threads=args.threads)
        _print_summary("CONFIRMATORY conf-04..06 (HELD-OUT)", conf_res)
        if pooled_res is not None:
            _print_summary("POOLED conf-01..06 (6 SUBJECTS)", pooled_res)


def _print_summary(title: str, res: dict) -> None:
    print(f"\n=== {title} ===", flush=True)
    for label, blk in (
        ("ALL", res["all_conditions"]),
        ("MATCHED", res["matched_conditions"]),
        ("OOD", res["ood_conditions"]),
        *[(c, res["by_condition"][c]) for c in nm.CONDITIONS],
    ):
        eff = blk["effects"]
        print(
            f"  {label:20s} vel_vs_ctrl={eff['setrec_vel_vs_setrec24_ctrl']['global_roa_pct']} | "
            f"vel_vs_p3nm={eff['setrec_vel_vs_p3_nomem']['global_roa_pct']} | "
            f"vel_vs_l2={eff['setrec_vel_vs_l2']['global_roa_pct']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
