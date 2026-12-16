"""Fast update script: re-run MultiLID across 4 operating points and fix Pillar 1 FP scope."""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import MultiLIDClassifier
from src.config import PAPER_TABLE1_REF, RAW_RESULTS_DIR, TABLES_DIR
from src.metrics import compute_cs_false_positives, evaluate_dataset, normalize_label_set

ORIG_DATASETS = [
    "cs_tur_eng", "cs_eus_spa", "cs_hin_eng", "cs_npi_eng",
    "mono_eus", "mono_spa", "mono_tur", "mono_hin", "mono_npi", "mono_eng",
]
MONO_DATASETS = {"mono_eus", "mono_spa", "mono_tur", "mono_hin", "mono_npi", "mono_eng"}
OPENLID_UNSUPPORTED = {"cs_hin_eng", "cs_npi_eng", "mono_hin", "mono_npi"}


def _l2_bucket(b: int | None) -> str:
    if b is None:
        return "unknown"
    if b <= 20:
        return "<= 20 B"
    if b <= 40:
        return "21-40 B"
    return "> 40 B"


def main() -> None:
    raw_jsonl = RAW_RESULTS_DIR / "predictions_and_diagnostics.jsonl"
    records = [json.loads(line) for line in raw_jsonl.read_text(encoding="utf-8").splitlines()]
    print(f"Loaded {len(records)} raw records.")

    multilid = MultiLIDClassifier()
    timings_ms: List[float] = []

    for r in records:
        t0 = time.perf_counter()
        lbls_dyn, diag_dyn = multilid.predict(r["text"], mode="dynamic")
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
        lbls_05, _ = multilid.predict(r["text"], mode="fixed", fixed_threshold=0.5)
        lbls_03, _ = multilid.predict(r["text"], mode="fixed", fixed_threshold=0.3)
        lbls_015, _ = multilid.predict(r["text"], mode="fixed", fixed_threshold=0.15)

        r["pred_multilid_dyn"] = sorted(normalize_label_set(lbls_dyn))
        r["pred_multilid_05"] = sorted(normalize_label_set(lbls_05))
        r["pred_multilid_03"] = sorted(normalize_label_set(lbls_03))
        r["pred_multilid_015"] = sorted(normalize_label_set(lbls_015))
        r["diag_multilid_dyn"] = diag_dyn

    with open(raw_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Updated {raw_jsonl} (mean MultiLID ms/sent={np.mean(timings_ms):.3f})")

    # Build preds_store from raw records + existing pillar2_method_comparison for OpenLID
    existing_p2 = pd.read_csv(TABLES_DIR / "pillar2_method_comparison.csv")
    vanilla_ms = float(existing_p2.loc[existing_p2["method"] == "vanilla_glot", "mean_ms_per_sent"].dropna().iloc[0])
    masklid_ms = float(existing_p2.loc[existing_p2["method"] == "masklid_glot", "mean_ms_per_sent"].dropna().iloc[0])

    preds_by_method_ds: Dict[str, Dict[str, Tuple[List[Set[str]], List[Set[str]]]]] = defaultdict(dict)
    by_ds: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_ds[r["dataset"]].append(r)

    for ds_name, ds_recs in by_ds.items():
        golds = [set(r["gold"]) for r in ds_recs]
        for m_name, field in [
            ("vanilla_glot", "pred_vanilla_glot"),
            ("masklid_glot", "pred_masklid_glot"),
            ("multilid_dyn", "pred_multilid_dyn"),
            ("multilid_05", "pred_multilid_05"),
            ("multilid_03", "pred_multilid_03"),
            ("multilid_015", "pred_multilid_015"),
        ]:
            preds_by_method_ds[m_name][ds_name] = (golds, [set(r[field]) for r in ds_recs])

    # Update Pillar 1 reproduction CSV: restrict FP calculation to ORIG_DATASETS + record FP_from_mono
    p1_df = pd.read_csv(TABLES_DIR / "pillar1_table1_reproduction.csv")
    for idx, row in p1_df.iterrows():
        ds_name = row["dataset"]
        if not row["is_cs"]:
            continue
        target_gold = preds_by_method_ds["masklid_glot"][ds_name][0][0]
        orig_mask_sub = {k: v for k, v in preds_by_method_ds["masklid_glot"].items() if k in ORIG_DATASETS}
        orig_base_sub = {k: v for k, v in preds_by_method_ds["vanilla_glot"].items() if k in ORIG_DATASETS}
        mono_mask_sub = {k: v for k, v in preds_by_method_ds["masklid_glot"].items() if k in MONO_DATASETS}
        p1_df.at[idx, "glot_mask_FP"] = compute_cs_false_positives(target_gold, orig_mask_sub)
        p1_df.at[idx, "glot_base_FP"] = compute_cs_false_positives(target_gold, orig_base_sub)
        p1_df.at[idx, "glot_mask_FP_from_mono"] = compute_cs_false_positives(target_gold, mono_mask_sub)
    p1_df.to_csv(TABLES_DIR / "pillar1_table1_reproduction.csv", index=False)

    # Rebuild Pillar 2 method comparison CSV (keeping OpenLID rows from existing_p2)
    open_rows = existing_p2[existing_p2["method"].isin(["vanilla_open", "masklid_open"])].to_dict("records")
    new_rows = []
    for m_name in ["vanilla_glot", "masklid_glot", "multilid_dyn", "multilid_05", "multilid_03", "multilid_015"]:
        for ds_name, (g, p) in preds_by_method_ds[m_name].items():
            is_cs = ds_name.startswith("cs_")
            ev = evaluate_dataset(g, p, is_cs)
            fp = compute_cs_false_positives(g[0], preds_by_method_ds[m_name]) if is_cs else 0
            sig_sums = [r["diag_multilid_dyn"]["sigmoid_sum"] for r in by_ds[ds_name]] if m_name.startswith("multilid") else []
            ms = (
                vanilla_ms if m_name == "vanilla_glot"
                else masklid_ms if m_name == "masklid_glot"
                else round(float(np.mean(timings_ms)), 3) if m_name == "multilid_dyn"
                else None
            )
            new_rows.append({
                "method": m_name,
                "dataset": ds_name,
                "is_cs": is_cs,
                "S": ev["S"],
                "EM": ev["EM"],
                "PM": ev["PM"],
                "pct_EM": round(ev["pct_EM"], 2),
                "pct_PM": round(ev["pct_PM"], 2),
                "FP": fp,
                "false_cs": ev["false_cs"],
                "pct_false_cs": round(ev["pct_false_cs"], 2),
                "mean_sigmoid_sum": round(float(np.mean(sig_sums)), 3) if sig_sums else None,
                "mean_ms_per_sent": ms,
            })
    pd.DataFrame(new_rows + open_rows).to_csv(TABLES_DIR / "pillar2_method_comparison.csv", index=False)

    # Rebuild Pillar 2 L2 byte-length strata CSV
    strata_rows = []
    for bkt in ["<= 20 B", "21-40 B", "> 40 B"]:
        sub = [r for r in records if r["is_cs"] and _l2_bucket(r["l2_byte_len"]) == bkt]
        for m_key, field in [
            ("vanilla_glot", "pred_vanilla_glot"),
            ("masklid_glot", "pred_masklid_glot"),
            ("multilid_dyn", "pred_multilid_dyn"),
            ("multilid_05", "pred_multilid_05"),
        ]:
            ev = evaluate_dataset([set(r["gold"]) for r in sub], [set(r[field]) for r in sub], is_cs=True)
            strata_rows.append({
                "l2_bucket": bkt,
                "method": m_key,
                "S": ev["S"],
                "EM": ev["EM"],
                "pct_EM": round(ev["pct_EM"], 2),
                "PM": ev["PM"],
                "pct_PM": round(ev["pct_PM"], 2),
            })
    pd.DataFrame(strata_rows).to_csv(TABLES_DIR / "pillar2_l2_length_strata.csv", index=False)
    print("Updated Pillar 1 & Pillar 2 CSV tables cleanly.")


if __name__ == "__main__":
    main()
