"""Ingest Scorio Trace and Scorio Lite into compact, verified, read-only .npz grade tensors.

Strictly preserves publisher seed order (80 attempts per task per model_key).
Uses `full_data_id` for SuperGPQA to avoid stage-local `data_id` collisions.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
from datasets import load_dataset


TRACE_MODELS_3 = [
    "Qwen3-30B-A3B-Thinking-2507",
    "gpt-oss-20b_medium",
    "Phi-4-reasoning",
]
TRACE_MODELS_4 = [
    "Qwen3-30B-A3B-Thinking-2507",
    "gpt-oss-20b_medium",
    "Phi-4-reasoning",
    "gpt-oss-20b_high",
]
LITE_MODELS_4 = [
    "Qwen3.6-35B-A3B",
    "gpt-oss-20b_medium",
    "gpt-oss-20b_low",
    "gpt-oss-20b_high",
]


def _extract_tensor(
    ds,
    model_keys: list[str],
    id_col: str,
    label_col: str,
    extra_cols: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, list]]:
    """Build (N, M, 80) int8 tensor ordered by (sorted task_id, model_keys order, sorted numeric seed)."""
    keep_cols = ["model_key", id_col, "seed", label_col] + (extra_cols or [])
    df = ds.select_columns(keep_cols).to_pandas()
    df = df[df["model_key"].isin(model_keys)].copy()

    # Check common task IDs across all requested model_keys
    task_sets = [set(df.loc[df["model_key"] == mk, id_col].unique()) for mk in model_keys]
    common_ids = sorted(set.intersection(*task_sets))
    if not common_ids:
        avail = sorted(ds.unique("model_key"))
        raise ValueError(f"No common tasks for {model_keys}. Available model_keys: {avail}")

    id_to_idx = {tid: i for i, tid in enumerate(common_ids)}
    n = len(common_ids)
    m = len(model_keys)
    grades = np.full((n, m, 80), -1, dtype=np.int8)

    for m_idx, mk in enumerate(model_keys):
        sub = df[df["model_key"] == mk]
        sub = sub[sub[id_col].isin(id_to_idx)].sort_values([id_col, "seed"], kind="mergesort")
        for tid, grp in sub.groupby(id_col, sort=False):
            arr = grp[label_col].to_numpy(dtype=np.int8)
            if len(arr) != 80:
                raise ValueError(f"Expected 80 trials for {mk} task {tid}, got {len(arr)}")
            if not np.isin(arr, [0, 1]).all():
                raise ValueError(f"Non-binary labels for {mk} task {tid}")
            grades[id_to_idx[tid], m_idx, :] = arr

    assert (grades >= 0).all(), "Missing entries in extracted grade tensor"

    meta: dict[str, list] = {}
    if extra_cols:
        first_sub = df[df["model_key"] == model_keys[0]].drop_duplicates(subset=[id_col]).set_index(id_col)
        for col in extra_cols:
            meta[col] = [str(first_sub.loc[tid, col]) for tid in common_ids]

    return grades, np.asarray(common_ids), meta


def ingest_all(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}

    # 1. Scorio Trace splits: A0 (aime25, aime24) and B1 (brumo25, hmmt25_feb)
    trace_specs = [
        ("A0_aime25_3", "aime25", TRACE_MODELS_3),
        ("A0_aime24_3", "aime24", TRACE_MODELS_3),
        ("A0_aime25_4", "aime25", TRACE_MODELS_4),
        ("A0_aime24_4", "aime24", TRACE_MODELS_4),
        ("B1_brumo25_3", "brumo25", TRACE_MODELS_3),
        ("B1_hmmt25_feb_3", "hmmt25_feb", TRACE_MODELS_3),
    ]
    loaded_trace = {}
    for name, split, mkeys in trace_specs:
        if split not in loaded_trace:
            loaded_trace[split] = load_dataset("harimo/scorio-trace", "meta", split=split)
        grades, task_ids, _ = _extract_tensor(loaded_trace[split], mkeys, "data_id", "is_correct")
        path = out_dir / f"{name}.npz"
        np.savez_compressed(path, grades=grades, task_ids=task_ids, model_keys=np.asarray(mkeys))
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest[name] = {
            "source": "harimo/scorio-trace:meta",
            "split": split,
            "shape": list(grades.shape),
            "model_keys": mkeys,
            "mean_acc": [float(grades[:, j, :].mean()) for j in range(len(mkeys))],
            "pass5_rate": [float(grades[:, j, :5].all(1).mean()) for j in range(len(mkeys))],
            "sha256": sha,
            "file": path.name,
        }
        print(f"Saved {name}: shape={grades.shape}, acc={[round(x,3) for x in manifest[name]['mean_acc']]}")

    # 2. Scorio Lite math splits: B3 (cmimc_2025, smt_2025, hmmt_feb_2026) + I1 rep (aime_2026, hmmt_nov_2025)
    lite_math_specs = [
        ("B3_cmimc_2025_4", "cmimc_2025"),
        ("B3_smt_2025_4", "smt_2025"),
        ("B3_hmmt_feb_2026_4", "hmmt_feb_2026"),
        ("I1_aime_2026_4", "aime_2026"),
        ("I1_hmmt_nov_2025_4", "hmmt_nov_2025"),
    ]
    for name, split in lite_math_specs:
        ds = load_dataset("harimo/scorio-lite", "meta-math", split=split)
        grades, task_ids, _ = _extract_tensor(ds, LITE_MODELS_4, "data_id", "evalscope_is_correct")
        path = out_dir / f"{name}.npz"
        np.savez_compressed(path, grades=grades, task_ids=task_ids, model_keys=np.asarray(LITE_MODELS_4))
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest[name] = {
            "source": "harimo/scorio-lite:meta-math",
            "split": split,
            "shape": list(grades.shape),
            "model_keys": LITE_MODELS_4,
            "mean_acc": [float(grades[:, j, :].mean()) for j in range(len(LITE_MODELS_4))],
            "pass5_rate": [float(grades[:, j, :5].all(1).mean()) for j in range(len(LITE_MODELS_4))],
            "sha256": sha,
            "file": path.name,
        }
        print(f"Saved {name}: shape={grades.shape}, acc={[round(x,3) for x in manifest[name]['mean_acc']]}")

    # 3. Scorio Lite SuperGPQA: B2 (3,600 tasks x 4 configs x 80 trials + 72 fields)
    ds_gpqa = load_dataset("harimo/scorio-lite", "meta-gpqa", split="super_gpqa")
    grades, task_ids, meta = _extract_tensor(
        ds_gpqa,
        LITE_MODELS_4,
        "full_data_id",
        "evalscope_is_correct",
        extra_cols=["field", "discipline"],
    )
    path = out_dir / "B2_super_gpqa_4.npz"
    np.savez_compressed(
        path,
        grades=grades,
        task_ids=task_ids,
        model_keys=np.asarray(LITE_MODELS_4),
        field=np.asarray(meta["field"]),
        discipline=np.asarray(meta["discipline"]),
    )
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest["B2_super_gpqa_4"] = {
        "source": "harimo/scorio-lite:meta-gpqa",
        "split": "super_gpqa",
        "shape": list(grades.shape),
        "n_fields": len(set(meta["field"])),
        "model_keys": LITE_MODELS_4,
        "mean_acc": [float(grades[:, j, :].mean()) for j in range(len(LITE_MODELS_4))],
        "pass5_rate": [float(grades[:, j, :5].all(1).mean()) for j in range(len(LITE_MODELS_4))],
        "sha256": sha,
        "file": path.name,
    }
    print(f"Saved B2_super_gpqa_4: shape={grades.shape}, fields={manifest['B2_super_gpqa_4']['n_fields']}, acc={[round(x,3) for x in manifest['B2_super_gpqa_4']['mean_acc']]}")

    man_path = out_dir / "data_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote manifest to {man_path}")
    return manifest


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/data_cache")
    ingest_all(out)
