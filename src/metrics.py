"""Evaluation metrics matching MaskLID (ACL 2024, Section 4.3 & 4.4)."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Set, Tuple

from .config import LABEL_ALIASES


def normalize_label(label: str) -> str:
    clean = label.replace("__label__", "").strip()
    return LABEL_ALIASES.get(clean, clean)


def normalize_label_set(labels: Iterable[str]) -> Set[str]:
    return {normalize_label(l) for l in labels if l}


def evaluate_dataset(
    gold_sets: Sequence[Set[str]],
    pred_sets: Sequence[Set[str]],
    is_cs: bool,
) -> Dict[str, float]:
    """Compute #S, #EM, #PM, %EM, %PM, and #FalseCS (monolingual over-prediction)."""
    total = len(gold_sets)
    em = 0
    pm = 0
    false_cs = 0

    for g, p in zip(gold_sets, pred_sets):
        g_norm = normalize_label_set(g)
        p_norm = normalize_label_set(p)
        if p_norm == g_norm:
            em += 1
        if is_cs:
            if len(p_norm & g_norm) >= 1:
                pm += 1
        else:
            if len(g_norm & p_norm) == len(g_norm):
                pm += 1
            if len(p_norm) >= 2:
                false_cs += 1

    return {
        "S": total,
        "EM": em,
        "PM": pm,
        "pct_EM": (100.0 * em / total) if total else 0.0,
        "pct_PM": (100.0 * pm / total) if total else 0.0,
        "false_cs": false_cs,
        "pct_false_cs": (100.0 * false_cs / total) if (total and not is_cs) else 0.0,
    }


def compute_cs_false_positives(
    cs_target_gold: Set[str],
    all_dataset_records: Dict[str, Tuple[Sequence[Set[str]], Sequence[Set[str]]]],
) -> int:
    """Count predictions equal to `cs_target_gold` on any dataset whose true label != `cs_target_gold`."""
    target = normalize_label_set(cs_target_gold)
    fp = 0
    for _, (golds, preds) in all_dataset_records.items():
        for g, p in zip(golds, preds):
            if normalize_label_set(g) != target and normalize_label_set(p) == target:
                fp += 1
    return fp
