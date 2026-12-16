"""Faithful MaskLID engine (ACL 2024) with non-invasive diagnostic tracing."""

from __future__ import annotations

import re
import string
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import fasttext
import numpy as np
from threadpoolctl import ThreadpoolController

from .config import FLORES_GLOTLID_LABELS, MASKLID_PAPER_PARAMS

_BLAS_CTRL = ThreadpoolController()


class FastTextBackbone:
    """Wrapper over GlotLID v3 or OpenLID exposing word-level logit matrix V(s)."""

    def __init__(
        self,
        model_path: Path,
        allowed_labels: Optional[Sequence[str]] = None,
        renormalize: bool = False,
    ) -> None:
        self.model = fasttext.load_model(str(model_path))
        self.output_matrix = self.model.get_output_matrix()
        self.all_labels = self.model.get_labels()
        self.renormalize = renormalize
        self._word_cache: Dict[str, np.ndarray] = {}

        if allowed_labels is not None:
            allowed_set = set(allowed_labels)
            self.language_indices = [
                i for i, lbl in enumerate(self.all_labels) if lbl in allowed_set
            ]
        else:
            self.language_indices = list(range(len(self.all_labels)))
        self.labels = [self.all_labels[i] for i in self.language_indices]
        self.label_to_pos = {lbl: idx for idx, lbl in enumerate(self.labels)}

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x)

    @staticmethod
    def _normalize_text(text: str) -> str:
        replace_map = {ord(c): " " for c in "\n_:•#{|}" + string.digits}
        return re.sub(r"\s+", " ", text.translate(replace_map)).strip()

    def predict_probs(self, text: str) -> Tuple[List[str], np.ndarray]:
        """Return (labels, probs) sorted descending by probability."""
        with _BLAS_CTRL.limit(limits=1, user_api="blas"):
            clean = text.replace("\r", " ").replace("\n", " ")
            sv = self.model.get_sentence_vector(clean)
            logits = np.dot(self.output_matrix, sv)
            if self.renormalize:
                probs = self._softmax(logits[self.language_indices])
            else:
                probs = self._softmax(logits)[self.language_indices]
            order = np.argsort(probs)[::-1]
            return [self.labels[i] for i in order], probs[order]

    def _word_vector(self, word: str) -> np.ndarray:
        vec = self._word_cache.get(word)
        if vec is None:
            ids = self.model.get_subwords(word)[1]
            if len(ids) == 0:
                vec = np.zeros(self.output_matrix.shape[1], dtype=np.float32)
            else:
                vec = np.sum([self.model.get_input_vector(i) for i in ids], axis=0)
            if len(self._word_cache) >= 200_000:
                self._word_cache.clear()
            self._word_cache[word] = vec
        return vec

    def compute_v_per_word(self, text: str) -> Dict[str, Dict[str, Any]]:
        norm = self._normalize_text(text)
        words = [w for w in self.model.get_line(norm)[0] if w != "</s>"]
        if not words:
            return {}
        with _BLAS_CTRL.limit(limits=1, user_api="blas"):
            vectors = np.stack([self._word_vector(w) for w in words])
            scores = vectors @ self.output_matrix[self.language_indices].T
            order = np.argsort(-scores, axis=1, kind="stable")
        out: Dict[str, Dict[str, Any]] = {}
        for i, w in enumerate(words):
            logits_sorted = [(self.labels[j], float(scores[i, j])) for j in order[i]]
            out[f"{i}_{w}"] = {"logits": logits_sorted}
        return out


class MaskLIDEngine:
    """Faithful MaskLID algorithm (commit ef9319ba / ACL 2024) + diagnostic logger."""

    def __init__(self, backbone: FastTextBackbone) -> None:
        self.backbone = backbone

    @staticmethod
    def _utf8_bytes(text: str) -> int:
        return len(text.encode("utf-8"))

    @staticmethod
    def _mask_label_top_k(
        dict_text: Dict[str, Dict[str, Any]],
        label: str,
        top_keep: int,
        top_remove: int,
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        dict_remained = deepcopy(dict_text)
        dict_deleted: Dict[str, Dict[str, Any]] = {}
        for key, val in dict_text.items():
            labels = [t[0] for t in val["logits"]]
            if label in labels[:top_keep]:
                dict_deleted[key] = dict_remained[key]
            if label in labels[:top_remove]:
                dict_remained.pop(key, None)
        return dict_remained, dict_deleted

    def predict(
        self,
        text: str,
        alpha: int = MASKLID_PAPER_PARAMS["alpha"],
        beta: int = MASKLID_PAPER_PARAMS["beta"],
        max_lambda: int = MASKLID_PAPER_PARAMS["max_lambda"],
        min_length: int = MASKLID_PAPER_PARAMS["min_length"],
        min_prob: float = MASKLID_PAPER_PARAMS["min_prob"],
        max_retry: int = MASKLID_PAPER_PARAMS["max_retry"],
        alpha_step_increase: int = MASKLID_PAPER_PARAMS["alpha_step_increase"],
        beta_step_increase: int = MASKLID_PAPER_PARAMS["beta_step_increase"],
        gold_l2_tokens: Optional[Sequence[str]] = None,
        gold_labels: Optional[Sequence[str]] = None,
        return_diagnostics: bool = False,
    ) -> Tuple[List[str], Optional[Dict[str, Any]]]:
        """Run MaskLID and optionally return internal diagnostic trace."""
        dict_data = self.backbone.compute_v_per_word(text)
        all_words = [k.split("_", 1)[1] for k in dict_data.keys()]

        info: Dict[int, Dict[str, Any]] = {}
        index = 0
        retry = 0
        cur_text = text
        cur_alpha = alpha
        cur_beta = beta

        # Diagnostic variables
        r1_top5: List[Tuple[str, float]] = []
        r1_l1: Optional[str] = None
        r1_l1_prob: float = 0.0
        r1_true_l2_rank: Optional[int] = None
        r1_true_l2_prob: Optional[float] = None
        r1_masked_words: List[str] = []
        r1_assigned_words: List[str] = []
        remained_bytes_after_r1: int = 0
        r2_top5: List[Tuple[str, float]] = []
        peek_r2_top1: Optional[Tuple[str, float]] = None
        termination_reason: str = "completed"

        while index < max_lambda and retry < max_retry:
            labels_sorted, probs_sorted = self.backbone.predict_probs(cur_text)
            label = labels_sorted[0]
            prob = float(probs_sorted[0])

            if index == 0 and retry == 0:
                r1_top5 = [(labels_sorted[i].replace("__label__", ""), float(probs_sorted[i])) for i in range(min(5, len(labels_sorted)))]
                r1_l1 = label.replace("__label__", "")
                r1_l1_prob = prob
                if gold_labels:
                    g_set = [f"__label__{g}" if not g.startswith("__label__") else g for g in gold_labels]
                    other_golds = [g for g in g_set if g != label]
                    if other_golds:
                        best_rank = None
                        best_prob = None
                        for og in other_golds:
                            if og in labels_sorted:
                                rk = labels_sorted.index(og) + 1
                                pb = float(probs_sorted[rk - 1])
                                if best_rank is None or rk < best_rank:
                                    best_rank, best_prob = rk, pb
                        r1_true_l2_rank = best_rank
                        r1_true_l2_prob = best_prob

            if index == 1 and retry == 0:
                r2_top5 = [(labels_sorted[i].replace("__label__", ""), float(probs_sorted[i])) for i in range(min(5, len(labels_sorted)))]

            prev_text = cur_text
            dict_remained, dict_masked = self._mask_label_top_k(dict_data, label, cur_beta, cur_alpha)

            masked_text = " ".join(x.split("_", 1)[1] for x in dict_masked.keys())
            remained_text = " ".join(x.split("_", 1)[1] for x in dict_remained.keys())

            if index == 0 and retry == 0:
                r1_masked_words = [
                    x.split("_", 1)[1] for x in dict_data.keys() if x not in dict_remained
                ]
                r1_assigned_words = [x.split("_", 1)[1] for x in dict_masked.keys()]
                remained_bytes_after_r1 = self._utf8_bytes(remained_text)
                if remained_text.strip():
                    p_lbls, p_probs = self.backbone.predict_probs(remained_text)
                    peek_r2_top1 = (p_lbls[0].replace("__label__", ""), float(p_probs[0]))

            accepted = False
            if self._utf8_bytes(masked_text) > min_length or index == 0:
                t_lbls, t_probs = self.backbone.predict_probs(masked_text) if masked_text.strip() else ([""], [0.0])
                if (float(t_probs[0]) > min_prob and t_lbls[0] == label) or index == 0:
                    info[index] = {
                        "label": label.replace("__label__", ""),
                        "text": masked_text,
                    }
                    dict_data = dict_remained
                    cur_text = remained_text
                    index += 1
                    accepted = True
                else:
                    termination_reason = "retry_low_conf"
            else:
                termination_reason = "retry_short_masked"

            if not accepted:
                cur_text = prev_text
                cur_beta += beta_step_increase
                cur_alpha += alpha_step_increase
                retry += 1
                continue

            if self._utf8_bytes(cur_text) < min_length:
                if index == 1:
                    termination_reason = "remained_bytes_below_tau"
                break

        pred_labels = list(dict.fromkeys(v["label"] for v in info.values()))
        if len(pred_labels) >= 2:
            termination_reason = "found_2_langs"
        elif index >= max_lambda and len(pred_labels) == 1:
            termination_reason = "same_lang_repeated"

        if not return_diagnostics:
            return pred_labels, None

        gold_l2_set = {t.lower() for t in (gold_l2_tokens or [])}
        collateral_l2 = [w for w in r1_masked_words if w.lower() in gold_l2_set]

        diag = {
            "round1_top5": r1_top5,
            "round1_l1": r1_l1,
            "round1_l1_prob": r1_l1_prob,
            "round1_true_l2_rank": r1_true_l2_rank,
            "round1_true_l2_prob": r1_true_l2_prob,
            "total_words": len(all_words),
            "round1_masked_count": len(r1_masked_words),
            "round1_masked_words": r1_masked_words,
            "round1_assigned_words": r1_assigned_words,
            "collateral_masked_l2_words": collateral_l2,
            "collateral_masked_l2_count": len(collateral_l2),
            "remained_bytes_after_r1": remained_bytes_after_r1,
            "round2_top5": r2_top5,
            "peek_round2_top1": peek_r2_top1,
            "termination_reason": termination_reason,
        }
        return pred_labels, diag
