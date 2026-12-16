"""Extract qualitative error cases with word-level logit ranks for report & slides."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FLORES_GLOTLID_LABELS, GLOTLID_V3_PATH, RAW_RESULTS_DIR, TABLES_DIR
from src.masklid_engine import FastTextBackbone


def inspect_word_logits(backbone: FastTextBackbone, text: str, target_langs: List[str]) -> List[Dict[str, Any]]:
    v_words = backbone.compute_v_per_word(text)
    rows = []
    for k, val in v_words.items():
        word = k.split("_", 1)[1]
        logits = val["logits"]
        lbl_order = [t[0].replace("__label__", "") for t in logits]
        top3 = [(t[0].replace("__label__", ""), round(t[1], 3)) for t in logits[:3]]
        ranks = {lg: (lbl_order.index(lg) + 1 if lg in lbl_order else None) for lg in target_langs}
        rows.append({"word": word, "top3": top3, "gold_ranks": ranks})
    return rows


def main() -> None:
    raw_path = RAW_RESULTS_DIR / "predictions_and_diagnostics.jsonl"
    records = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
    bb = FastTextBackbone(GLOTLID_V3_PATH, FLORES_GLOTLID_LABELS, renormalize=True)

    cases: List[Dict[str, Any]] = []

    def add_case(case_id: str, title: str, rec: Dict[str, Any], langs: List[str]) -> None:
        cases.append({
            "case_id": case_id,
            "title": title,
            "dataset": rec["dataset"],
            "text": rec["text"],
            "gold": rec["gold"],
            "pred_vanilla": rec["pred_vanilla_glot"],
            "pred_masklid": rec["pred_masklid_glot"],
            "pred_multilid": rec["pred_multilid_dyn"],
            "diag_masklid": rec["diag_masklid"],
            "word_logits": inspect_word_logits(bb, rec["text"], langs),
        })

    # 1. TR-EN success (MaskLID fixes Vanilla)
    for r in records:
        if r["dataset"] == "cs_tur_eng" and set(r["pred_masklid_glot"]) == set(r["gold"]) and set(r["pred_vanilla_glot"]) != set(r["gold"]):
            if 10 <= len(r["text"].split()) <= 20:
                add_case("tr_en_success", "TR-EN: MaskLID giải phóng Softmax thành công", r, ["tur_Latn", "eng_Latn"])
                break

    # 2. TR-EN single-word blocked by tau <= 20B
    for r in records:
        if r["dataset"] == "cs_tur_eng" and r["diag_masklid"]["termination_reason"] == "remained_bytes_below_tau":
            if 6 <= len(r["text"].split()) <= 16:
                add_case("tr_en_short_l2", "TR-EN: Bỏ sót do phần L2 <= 20 byte (ngưỡng tau)", r, ["tur_Latn", "eng_Latn"])
                break

    # 3. ES-EN cognate collateral masking
    for r in records:
        if r["dataset"] == "cs_spa_eng" and r["diag_masklid"]["collateral_masked_l2_count"] >= 2 and set(r["pred_masklid_glot"]) != set(r["gold"]):
            if 8 <= len(r["text"].split()) <= 20:
                add_case("es_en_cognate", "ES-EN: Từ đồng dạng (cognates) bị che nhầm ở Vòng 1", r, ["spa_Latn", "eng_Latn"])
                break

    # 4. MSA-EA dialect overlap collapse
    for r in records:
        if r["dataset"] == "cs_msa_ea" and r["diag_masklid"]["collateral_masked_l2_count"] >= 2 and set(r["pred_masklid_glot"]) != set(r["gold"]):
            if 6 <= len(r["text"].split()) <= 18:
                add_case("msa_ea_dialect", "MSA-EA: Sụp đổ phương ngữ Ả Rập do trùng n-gram", r, ["arb_Arab", "arz_Arab"])
                break

    # 5. ASCEND unspaced CJK-Latin merged token
    for r in records:
        if r["dataset"] == "cs_zho_eng" and r["has_unspaced_cjk_latin"] and set(r["pred_masklid_glot"]) != set(r["gold"]):
            add_case("ascend_unspaced", "ASCEND: Dính chữ Hán-Anh không khoảng trắng thành 1 token", r, ["cmn_Hani", "eng_Latn"])
            break

    # 6. MultiLID monolingual False Positive (while MaskLID is exact)
    for r in records:
        if not r["is_cs"] and len(r["pred_multilid_dyn"]) >= 2 and set(r["pred_masklid_glot"]) == set(r["gold"]):
            if 6 <= len(r["text"].split()) <= 18:
                add_case("multilid_mono_fp", "Đơn ngữ: MultiLID báo động giả đa nhãn do Sigmoid độc lập", r, list(r["gold"]))
                break

    out_path = TABLES_DIR / "pillar3_qualitative_cases.json"
    out_path.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Extracted {len(cases)} qualitative cases -> {out_path}")


if __name__ == "__main__":
    main()
