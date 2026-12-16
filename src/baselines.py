"""Baseline models: Vanilla Softmax Thresholding & MultiLID (FastText One-vs-All)."""

from __future__ import annotations

import random
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import fasttext
import numpy as np
import pandas as pd
from threadpoolctl import ThreadpoolController

from .config import (
    DATA_CACHE_DIR,
    FLORES200_URL,
    LINCE_PARQUET_TEMPLATE,
    MULTILID_PATH,
)
from .datasets_loader import clean_text, download_file
from .masklid_engine import FastTextBackbone

_BLAS_CTRL = ThreadpoolController()

# Excluded in Burchell et al. (EACL 2024) download-data.sh
_FLORES_EXCLUDE = {"arb_Latn", "aka_Latn", "min_Arab"}


class VanillaThresholdLID:
    """Sentence-level FastText LID with softmax threshold p > 0.3 (top-2 max)."""

    def __init__(self, backbone: FastTextBackbone, threshold: float = 0.3, top_k: int = 2) -> None:
        self.backbone = backbone
        self.threshold = threshold
        self.top_k = top_k

    def predict(self, text: str) -> Tuple[List[str], List[Tuple[str, float]]]:
        labels, probs = self.backbone.predict_probs(text)
        selected = [
            labels[i].replace("__label__", "")
            for i in range(min(self.top_k, len(labels)))
            if float(probs[i]) > self.threshold
        ]
        top5 = [
            (labels[i].replace("__label__", ""), float(probs[i]))
            for i in range(min(5, len(labels)))
        ]
        return selected, top5


def prepare_multilid_training_data() -> Path:
    """Build balanced & shuffled training corpus from FLORES-200 (201 langs) + LinCE train (hin_Latn, npi_Latn)."""
    train_txt = DATA_CACHE_DIR / "multilid_train_203langs_shuffled.txt"
    if train_txt.exists() and train_txt.stat().st_size > 1_000_000:
        return train_txt

    flores_tar = DATA_CACHE_DIR / "flores200_dataset.tar.gz"
    download_file(FLORES200_URL, flores_tar, timeout=180)

    by_lang: Dict[str, List[str]] = defaultdict(list)

    with tarfile.open(flores_tar, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            parts = Path(member.name).parts
            if len(parts) >= 3 and parts[-2] in ("dev", "devtest"):
                lang_code = Path(parts[-1]).stem
                if lang_code in _FLORES_EXCLUDE:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                for raw_line in fobj.read().decode("utf-8", errors="replace").splitlines():
                    cleaned = clean_text(raw_line)
                    if cleaned:
                        by_lang[lang_code].append(f"__label__{lang_code} {cleaned}")

    # Add monolingual romanized Hindi and Nepali from LinCE TRAIN splits only (zero test leakage)
    rng = random.Random(42)
    for cfg, lang_code in [("lid_hineng", "hin_Latn"), ("lid_nepeng", "npi_Latn")]:
        pq_path = DATA_CACHE_DIR / f"lince_{cfg}_train.parquet"
        download_file(LINCE_PARQUET_TEMPLATE.format(config=cfg, split="train"), pq_path)
        df = pd.read_parquet(pq_path, columns=["words", "lid"])
        mono_lines: List[str] = []
        for words, lid_tags in zip(df["words"], df["lid"]):
            tags = list(lid_tags)
            if "lang2" in tags and "lang1" not in tags:
                cleaned = clean_text(" ".join(words))
                if len(cleaned.encode("utf-8")) > 20:
                    mono_lines.append(f"__label__{lang_code} {cleaned}")
        if mono_lines:
            # Oversample deterministically to ~2,000 lines to match FLORES-200 class balance
            oversampled = [rng.choice(mono_lines) for _ in range(2000)]
            by_lang[lang_code].extend(oversampled)

    all_lines: List[str] = []
    for lang_lines in by_lang.values():
        all_lines.extend(lang_lines)

    rng.shuffle(all_lines)
    train_txt.write_text("\n".join(all_lines) + "\n", encoding="utf-8")
    return train_txt


def load_or_train_multilid(force_retrain: bool = False) -> fasttext.FastText._FastText:
    """Load cached MultiLID OVA model or train it with FastText loss='ova' on shuffled 203-lang corpus."""
    if not force_retrain and MULTILID_PATH.exists() and MULTILID_PATH.stat().st_size > 10_000_000:
        return fasttext.load_model(str(MULTILID_PATH))

    train_txt = prepare_multilid_training_data()
    model = fasttext.train_supervised(
        input=str(train_txt),
        loss="ova",
        dim=128,
        minn=2,
        maxn=5,
        wordNgrams=1,
        epoch=10,
        lr=0.25,
        bucket=1_000_000,
        thread=8,
        verbose=2,
    )
    MULTILID_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MULTILID_PATH))
    return model


class MultiLIDClassifier:
    """FastText One-vs-All multi-label LID classifier (Burchell et al., EACL 2024)."""

    def __init__(self) -> None:
        self.model = load_or_train_multilid()

    def predict(
        self,
        text: str,
        mode: str = "dynamic",
        fixed_threshold: float = 0.5,
    ) -> Tuple[List[str], Dict[str, object]]:
        """Predict labels using FastText C++ OVA forward pass under 'dynamic' or 'fixed' threshold."""
        clean = text.replace("\r", " ").replace("\n", " ").strip()
        with _BLAS_CTRL.limit(limits=1, user_api="blas"):
            res = self.model.f.predict(clean, -1, 0.0, "")

        probs = np.array([p for p, _ in res], dtype=np.float64)
        labels = [lbl.replace("__label__", "") for _, lbl in res]

        if mode == "dynamic":
            thr = float(np.max(probs) - np.std(probs))
        else:
            thr = fixed_threshold

        selected = [lbl for lbl, p in zip(labels, probs) if p > thr]
        if not selected and labels:
            selected = [labels[0]]

        diag = {
            "top5": [(labels[i], float(probs[i])) for i in range(min(5, len(labels)))],
            "sigmoid_sum": float(np.sum(probs)),
            "threshold_used": thr,
            "num_labels_predicted": len(selected),
        }
        return selected, diag
