"""Run all 4 experimental pillars for MaskLID CS221 and export structured tables & logs."""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import MultiLIDClassifier, VanillaThresholdLID
from src.config import (
    FLORES_GLOTLID_LABELS,
    GLOTLID_V3_PATH,
    OPENLID_PATH,
    PAPER_TABLE1_REF,
    RAW_RESULTS_DIR,
    TABLES_DIR,
)
from src.datasets_loader import Sample, load_all_datasets
from src.masklid_engine import FastTextBackbone, MaskLIDEngine
from src.metrics import compute_cs_false_positives, evaluate_dataset, normalize_label_set

ORIG_DATASETS = [
    "cs_tur_eng", "cs_eus_spa", "cs_hin_eng", "cs_npi_eng",
    "mono_eus", "mono_spa", "mono_tur", "mono_hin", "mono_npi", "mono_eng",
]
EXT_CS_DATASETS = ["cs_spa_eng", "cs_msa_ea", "cs_zho_eng"]
ALL_CS_DATASETS = ["cs_tur_eng", "cs_eus_spa", "cs_hin_eng", "cs_npi_eng"] + EXT_CS_DATASETS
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
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    RAW_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading datasets...")
    datasets = load_all_datasets()

    print("Loading GlotLID v3, OpenLID, and MultiLID...")
    glot_bb = FastTextBackbone(GLOTLID_V3_PATH, FLORES_GLOTLID_LABELS, renormalize=True)
    open_bb = FastTextBackbone(OPENLID_PATH, allowed_labels=None, renormalize=True)

    glot_mask = MaskLIDEngine(glot_bb)
    open_mask = MaskLIDEngine(open_bb)
    glot_van = VanillaThresholdLID(glot_bb, threshold=0.3, top_k=2)
    open_van = VanillaThresholdLID(open_bb, threshold=0.3, top_k=2)
    multilid = MultiLIDClassifier()

    # Store predictions for all methods & datasets
    preds_store: Dict[str, Dict[str, Tuple[List[Set[str]], List[Set[str]]]]] = {}
    timings_ms: Dict[str, List[float]] = {
        "vanilla_glot": [],
        "masklid_glot": [],
        "multilid_dyn": [],
    }
    raw_records: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Run core methods across all 13 datasets
    # ------------------------------------------------------------------
    method_names = [
        "vanilla_glot", "masklid_glot",
        "vanilla_open", "masklid_open",
        "multilid_dyn", "multilid_05", "multilid_03",
    ]
    for m in method_names:
        preds_store[m] = {}

    for ds_name, samples in datasets.items():
        print(f"Evaluating dataset: {ds_name} (#S={len(samples)})")
        golds = [set(s.gold_labels) for s in samples]

        # GlotLID Vanilla & MaskLID
        p_vg, p_mg = [], []
        for s in samples:
            t0 = time.perf_counter()
            lbls_v, top5_v = glot_van.predict(s.text)
            timings_ms["vanilla_glot"].append((time.perf_counter() - t0) * 1000.0)
            p_vg.append(set(lbls_v))

            t0 = time.perf_counter()
            lbls_m, diag_m = glot_mask.predict(
                s.text,
                gold_l2_tokens=s.l2_tokens,
                gold_labels=s.gold_labels,
                return_diagnostics=True,
            )
            timings_ms["masklid_glot"].append((time.perf_counter() - t0) * 1000.0)
            p_mg.append(set(lbls_m))

            raw_records.append({
                "dataset": ds_name,
                "is_cs": s.is_cs,
                "text": s.text,
                "gold": sorted(normalize_label_set(s.gold_labels)),
                "byte_len": s.byte_len,
                "l1_label": s.l1_label,
                "l2_label": s.l2_label,
                "l2_byte_len": s.l2_byte_len,
                "l2_word_count": s.l2_word_count,
                "l2_tokens": s.l2_tokens,
                "has_unspaced_cjk_latin": s.has_unspaced_cjk_latin,
                "pred_vanilla_glot": sorted(normalize_label_set(lbls_v)),
                "pred_masklid_glot": sorted(normalize_label_set(lbls_m)),
                "diag_masklid": diag_m,
            })

        preds_store["vanilla_glot"][ds_name] = (golds, p_vg)
        preds_store["masklid_glot"][ds_name] = (golds, p_mg)

        # OpenLID Vanilla & MaskLID (skip datasets with unsupported romanized HI/NE)
        if ds_name not in OPENLID_UNSUPPORTED:
            p_vo, p_mo = [], []
            for s in samples:
                lbls_vo, _ = open_van.predict(s.text)
                lbls_mo, _ = open_mask.predict(s.text, return_diagnostics=False)
                p_vo.append(set(lbls_vo))
                p_mo.append(set(lbls_mo))
            preds_store["vanilla_open"][ds_name] = (golds, p_vo)
            preds_store["masklid_open"][ds_name] = (golds, p_mo)

        # MultiLID (Dynamic, 0.5, 0.3)
        p_mdyn, p_m05, p_m03 = [], [], []
        idx_offset = len(raw_records) - len(samples)
        for i, s in enumerate(samples):
            t0 = time.perf_counter()
            lbls_dyn, diag_dyn = multilid.predict(s.text, mode="dynamic")
            timings_ms["multilid_dyn"].append((time.perf_counter() - t0) * 1000.0)
            lbls_05, _ = multilid.predict(s.text, mode="fixed", fixed_threshold=0.5)
            lbls_03, _ = multilid.predict(s.text, mode="fixed", fixed_threshold=0.3)

            p_mdyn.append(set(lbls_dyn))
            p_m05.append(set(lbls_05))
            p_m03.append(set(lbls_03))

            raw_records[idx_offset + i]["pred_multilid_dyn"] = sorted(normalize_label_set(lbls_dyn))
            raw_records[idx_offset + i]["pred_multilid_05"] = sorted(normalize_label_set(lbls_05))
            raw_records[idx_offset + i]["pred_multilid_03"] = sorted(normalize_label_set(lbls_03))
            raw_records[idx_offset + i]["diag_multilid_dyn"] = diag_dyn

        preds_store["multilid_dyn"][ds_name] = (golds, p_mdyn)
        preds_store["multilid_05"][ds_name] = (golds, p_m05)
        preds_store["multilid_03"][ds_name] = (golds, p_m03)

    # Save raw JSONL
    raw_jsonl = RAW_RESULTS_DIR / "predictions_and_diagnostics.jsonl"
    with open(raw_jsonl, "w", encoding="utf-8") as f:
        for rec in raw_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Saved raw diagnostics -> {raw_jsonl}")

    # ------------------------------------------------------------------
    # PILLAR 1: Table 1 Reproduction (Paper vs. Reproduce)
    # ------------------------------------------------------------------
    p1_rows = []
    for ds_name in ORIG_DATASETS:
        is_cs = ds_name.startswith("cs_")
        golds = preds_store["masklid_glot"][ds_name][0]
        target_gold = golds[0]
        ref = PAPER_TABLE1_REF[ds_name]

        row: Dict[str, Any] = {
            "dataset": ds_name,
            "is_cs": is_cs,
            "S_repro": len(golds),
            "S_paper": ref["S"],
        }
        for key, m_name in [
            ("glot_mask", "masklid_glot"),
            ("glot_base", "vanilla_glot"),
            ("open_mask", "masklid_open"),
            ("open_base", "vanilla_open"),
        ]:
            if ds_name in preds_store[m_name]:
                g, p = preds_store[m_name][ds_name]
                ev = evaluate_dataset(g, p, is_cs)
                fp = compute_cs_false_positives(target_gold, preds_store[m_name]) if is_cs else None
                row[f"{key}_EM"] = ev["EM"]
                row[f"{key}_PM"] = ev["PM"]
                row[f"{key}_pct_EM"] = round(ev["pct_EM"], 2)
                row[f"{key}_FP"] = fp
            else:
                row[f"{key}_EM"] = None
                row[f"{key}_PM"] = None
                row[f"{key}_pct_EM"] = None
                row[f"{key}_FP"] = None

            pref = ref[key]
            row[f"{key}_paper_EM"] = pref[0] if pref else None
            row[f"{key}_paper_PM"] = pref[1] if pref else None
            row[f"{key}_paper_FP"] = pref[2] if (pref and len(pref) > 2) else None
        p1_rows.append(row)

    pd.DataFrame(p1_rows).to_csv(TABLES_DIR / "pillar1_table1_reproduction.csv", index=False)

    # ------------------------------------------------------------------
    # PILLAR 2: Cross-Method Comparison + Rank Shift + L2 Byte-Length Strata
    # ------------------------------------------------------------------
    p2_rows = []
    for m_name in method_names:
        for ds_name, (g, p) in preds_store[m_name].items():
            is_cs = ds_name.startswith("cs_")
            ev = evaluate_dataset(g, p, is_cs)
            fp = compute_cs_false_positives(g[0], preds_store[m_name]) if is_cs else 0
            sig_sums = [
                r["diag_multilid_dyn"]["sigmoid_sum"]
                for r in raw_records
                if r["dataset"] == ds_name and "diag_multilid_dyn" in r
            ] if m_name.startswith("multilid") else []
            p2_rows.append({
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
                "mean_ms_per_sent": round(float(np.mean(timings_ms[m_name])), 3) if m_name in timings_ms else None,
            })
    pd.DataFrame(p2_rows).to_csv(TABLES_DIR / "pillar2_method_comparison.csv", index=False)

    # Rank shift & Crowding Sibling Languages (GlotLID Round 1 vs Round 2 on CS datasets)
    rank_rows = []
    for ds_name in ALL_CS_DATASETS:
        ds_recs = [r for r in raw_records if r["dataset"] == ds_name]
        r1_ranks = []
        r1_probs = []
        r2_probs = []
        r2_rank1_hits = 0
        crowding_langs = Counter()

        for r in ds_recs:
            d = r["diag_masklid"]
            gold_set = set(r["gold"])
            rk1 = d["round1_true_l2_rank"]
            pb1 = d["round1_true_l2_prob"]
            if rk1 is not None:
                r1_ranks.append(rk1)
                r1_probs.append(pb1)
            # Record non-gold languages appearing in R1 top-5 before L2
            for lbl, _ in d["round1_top5"]:
                lbl_norm = list(normalize_label_set([lbl]))[0]
                if lbl_norm not in gold_set:
                    crowding_langs[lbl_norm] += 1

            # Check Round 2 probability of L2 (from round2_top5 or peek_round2_top1)
            l1 = d["round1_l1"]
            l1_norm = list(normalize_label_set([l1]))[0] if l1 else None
            l2_targets = gold_set - ({l1_norm} if l1_norm else set())
            r2_list = d["round2_top5"]
            if r2_list:
                top2_lbl = list(normalize_label_set([r2_list[0][0]]))[0]
                if top2_lbl in l2_targets:
                    r2_rank1_hits += 1
                    r2_probs.append(r2_list[0][1])
                else:
                    found = [pb for lb, pb in r2_list if list(normalize_label_set([lb]))[0] in l2_targets]
                    r2_probs.append(found[0] if found else 0.0)
            elif d["peek_round2_top1"]:
                pk_lbl, pk_prob = d["peek_round2_top1"]
                if list(normalize_label_set([pk_lbl]))[0] in l2_targets:
                    r2_probs.append(pk_prob)
                else:
                    r2_probs.append(0.0)

        rank_rows.append({
            "dataset": ds_name,
            "S": len(ds_recs),
            "r1_l2_median_rank": float(np.median(r1_ranks)) if r1_ranks else None,
            "r1_l2_mean_rank": round(float(np.mean(r1_ranks)), 2) if r1_ranks else None,
            "r1_l2_mean_prob": round(float(np.mean(r1_probs)), 4) if r1_probs else None,
            "r2_l2_mean_prob": round(float(np.mean(r2_probs)), 4) if r2_probs else None,
            "r2_l2_top1_rate_pct": round(100.0 * r2_rank1_hits / len(ds_recs), 2) if ds_recs else 0.0,
            "top_crowding_langs": ", ".join(f"{k}({v})" for k, v in crowding_langs.most_common(4)),
        })
    pd.DataFrame(rank_rows).to_csv(TABLES_DIR / "pillar2_rank_shift.csv", index=False)

    # L2 Byte-Length Stratification (across all CS sentences with token-level L2 byte length)
    strata_rows = []
    buckets = ["<= 20 B", "21-40 B", "> 40 B"]
    for bkt in buckets:
        sub = [r for r in raw_records if r["is_cs"] and _l2_bucket(r["l2_byte_len"]) == bkt]
        for m_key, pred_field in [
            ("vanilla_glot", "pred_vanilla_glot"),
            ("masklid_glot", "pred_masklid_glot"),
            ("multilid_dyn", "pred_multilid_dyn"),
            ("multilid_05", "pred_multilid_05"),
        ]:
            g = [set(r["gold"]) for r in sub]
            p = [set(r[pred_field]) for r in sub]
            ev = evaluate_dataset(g, p, is_cs=True)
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

    # ------------------------------------------------------------------
    # PILLAR 3: Extended Datasets & Error Taxonomy
    # ------------------------------------------------------------------
    tax_rows = []
    for ds_name in ALL_CS_DATASETS:
        ds_recs = [r for r in raw_records if r["dataset"] == ds_name]
        n = len(ds_recs)
        pct_words_masked = []
        collateral_rates = []
        term_counts = Counter()

        for r in ds_recs:
            d = r["diag_masklid"]
            tw = max(d["total_words"], 1)
            pct_words_masked.append(100.0 * d["round1_masked_count"] / tw)
            if r["l2_word_count"]:
                collateral_rates.append(100.0 * d["collateral_masked_l2_count"] / r["l2_word_count"])
            term_counts[d["termination_reason"]] += 1

        ev_m = evaluate_dataset([set(r["gold"]) for r in ds_recs], [set(r["pred_masklid_glot"]) for r in ds_recs], True)
        tax_rows.append({
            "dataset": ds_name,
            "S": n,
            "masklid_pct_EM": round(ev_m["pct_EM"], 2),
            "mean_pct_words_masked_r1": round(float(np.mean(pct_words_masked)), 2),
            "mean_collateral_l2_masked_pct": round(float(np.mean(collateral_rates)), 2) if collateral_rates else None,
            "pct_found_2_langs": round(100.0 * term_counts["found_2_langs"] / n, 2),
            "pct_blocked_by_tau": round(100.0 * term_counts["remained_bytes_below_tau"] / n, 2),
            "pct_same_lang_repeated": round(100.0 * term_counts["same_lang_repeated"] / n, 2),
            "pct_retry_failed": round(100.0 * (term_counts["retry_low_conf"] + term_counts["retry_short_masked"]) / n, 2),
        })
    pd.DataFrame(tax_rows).to_csv(TABLES_DIR / "pillar3_error_taxonomy.csv", index=False)

    # ------------------------------------------------------------------
    # PILLAR 4: Hyperparameter Ablation (tau x alpha on 4 Orig CS + mono_eng)
    # ------------------------------------------------------------------
    ab_rows = []
    taus = [5, 10, 15, 20, 25, 30, 40]
    alphas = [1, 3, 5, 10]
    ab_datasets = ["cs_tur_eng", "cs_eus_spa", "cs_hin_eng", "cs_npi_eng", "mono_eng"]
    for alpha in alphas:
        for tau in taus:
            cs_em_sum = 0
            cs_s_sum = 0
            eng_em = 0
            eng_s = 0
            eng_fcs = 0
            for ds_name in ab_datasets:
                is_cs = ds_name.startswith("cs_")
                samples = datasets[ds_name]
                golds = [set(s.gold_labels) for s in samples]
                preds = [
                    set(glot_mask.predict(s.text, alpha=alpha, min_length=tau, return_diagnostics=False)[0])
                    for s in samples
                ]
                ev = evaluate_dataset(golds, preds, is_cs=is_cs)
                if is_cs:
                    cs_em_sum += ev["EM"]
                    cs_s_sum += ev["S"]
                else:
                    eng_em = ev["EM"]
                    eng_s = ev["S"]
                    eng_fcs = ev["false_cs"]
            ab_rows.append({
                "alpha": alpha,
                "tau": tau,
                "cs_pooled_EM": cs_em_sum,
                "cs_pooled_S": cs_s_sum,
                "cs_pooled_pct_EM": round(100.0 * cs_em_sum / cs_s_sum, 2),
                "mono_eng_EM": eng_em,
                "mono_eng_S": eng_s,
                "mono_eng_pct_EM": round(100.0 * eng_em / eng_s, 2),
                "mono_eng_pct_false_cs": round(100.0 * eng_fcs / eng_s, 2),
            })
    pd.DataFrame(ab_rows).to_csv(TABLES_DIR / "pillar4_ablation_tau_alpha.csv", index=False)
    print("All 4 experimental pillars completed! Tables saved to", TABLES_DIR)


if __name__ == "__main__":
    main()
