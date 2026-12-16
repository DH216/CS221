"""Dataset download, cleaning, and byte-length filtering matching MaskLID (ACL 2024)."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import emoji
import pandas as pd
import requests

from .config import (
    ASCEND_PARQUET_API,
    BASCO_URL,
    DATA_CACHE_DIR,
    LINCE_PARQUET_TEMPLATE,
    TR_EN_URL_CANDIDATES,
)

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
HASHTAG_RE = re.compile(r"#")
RESERVED_RT_RE = re.compile(r"\b(RT|FAV)\b", re.IGNORECASE)
DIGITS_RE = re.compile(r"\d+")
UNSPACED_CJK_LATIN_RE = re.compile(r"[\u4e00-\u9fff][A-Za-z]|[A-Za-z][\u4e00-\u9fff]")
CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]+")
LATIN_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


@dataclass
class Sample:
    """Single evaluation instance with optional token-level L2 metadata."""

    dataset: str
    text: str
    gold_labels: Tuple[str, ...]
    is_cs: bool
    byte_len: int
    l1_label: Optional[str] = None
    l2_label: Optional[str] = None
    l2_byte_len: Optional[int] = None
    l2_word_count: Optional[int] = None
    l2_tokens: List[str] = field(default_factory=list)
    has_unspaced_cjk_latin: bool = False


def clean_text(text: str) -> str:
    """Clean social media noise (URLs, @mentions, emojis, control chars) while keeping scripts intact."""
    s = unicodedata.normalize("NFKC", str(text))
    s = emoji.replace_emoji(s, " ")
    s = URL_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = HASHTAG_RE.sub("", s)
    s = RESERVED_RT_RE.sub(" ", s)
    s = DIGITS_RE.sub(" ", s)
    s = "".join(ch if unicodedata.category(ch)[0] != "C" else " " for ch in s)
    return re.sub(r"\s+", " ", s).strip()


def utf8_bytes(text: str) -> int:
    return len(text.encode("utf-8"))


def download_file(url: str, dest: Path, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    resp = requests.get(url, timeout=timeout, stream=True)
    resp.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 64):
            if chunk:
                f.write(chunk)
    tmp.replace(dest)
    return dest


def _extract_token_l2_stats(
    tokens_by_lang: Dict[str, List[str]],
) -> Tuple[Optional[str], Optional[str], Optional[int], Optional[int], List[str]]:
    """Identify majority (L1) and minority (L2) languages by UTF-8 byte length."""
    non_empty = {lang: toks for lang, toks in tokens_by_lang.items() if toks}
    if len(non_empty) < 2:
        return None, None, None, None, []
    sorted_langs = sorted(
        non_empty.items(),
        key=lambda kv: utf8_bytes(" ".join(kv[1])),
        reverse=True,
    )
    l1_label = sorted_langs[0][0]
    l2_label, l2_toks = sorted_langs[-1]
    l2_text = clean_text(" ".join(l2_toks))
    return l1_label, l2_label, utf8_bytes(l2_text), len(l2_toks), l2_toks


def load_tr_en() -> Tuple[List[Sample], List[Sample]]:
    """Load Turkish-English CS and derived Turkish monolingual datasets."""
    dest = DATA_CACHE_DIR / "tr_en_tagged.txt"
    if not dest.exists():
        for url in TR_EN_URL_CANDIDATES:
            try:
                download_file(url, dest)
                break
            except Exception:
                continue

    raw_lines = dest.read_text(encoding="utf-8", errors="replace").splitlines()
    cs_samples: List[Sample] = []
    mono_tur_samples: List[Sample] = []

    words_acc: List[str] = []
    tags_acc: List[str] = []

    def flush_sentence():
        if not words_acc:
            return
        tur_toks = [w for w, tg in zip(words_acc, tags_acc) if tg == "t"]
        eng_toks = [w for w, tg in zip(words_acc, tags_acc) if tg == "e"]
        has_t = len(tur_toks) > 0
        has_e = len(eng_toks) > 0
        sent = clean_text(" ".join(words_acc))
        blen = utf8_bytes(sent)
        if has_t and has_e and blen > 40:
            l1, l2, l2_b, l2_wc, l2_toks = _extract_token_l2_stats(
                {"tur_Latn": tur_toks, "eng_Latn": eng_toks}
            )
            cs_samples.append(
                Sample(
                    dataset="cs_tur_eng",
                    text=sent,
                    gold_labels=("tur_Latn", "eng_Latn"),
                    is_cs=True,
                    byte_len=blen,
                    l1_label=l1,
                    l2_label=l2,
                    l2_byte_len=l2_b,
                    l2_word_count=l2_wc,
                    l2_tokens=l2_toks,
                )
            )
        # MaskLID Appendix D: remove English tokens to create Turkish monolingual set
        if has_t:
            tur_only = clean_text(" ".join(w for w, tg in zip(words_acc, tags_acc) if tg != "e"))
            t_blen = utf8_bytes(tur_only)
            if t_blen > 20:
                mono_tur_samples.append(
                    Sample(
                        dataset="mono_tur",
                        text=tur_only,
                        gold_labels=("tur_Latn",),
                        is_cs=False,
                        byte_len=t_blen,
                    )
                )

    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            flush_sentence()
            words_acc, tags_acc = [], []
            continue
        parts = stripped.rsplit(None, 1)
        if len(parts) == 2:
            w, tg = parts[0].strip(), parts[1].strip().lower()
            words_acc.append(w)
            tags_acc.append(tg)
        else:
            flush_sentence()
            words_acc, tags_acc = [], []
    flush_sentence()

    return cs_samples, mono_tur_samples


def load_basco() -> Tuple[List[Sample], List[Sample], List[Sample]]:
    """Load BaSCo Basque-Spanish CS and monolingual datasets."""
    dest = DATA_CACHE_DIR / "basco_valid_utterances.json"
    download_file(BASCO_URL, dest)
    raw = json.loads(dest.read_text(encoding="utf-8"))

    cs_samples: List[Sample] = []
    mono_eus: List[Sample] = []
    mono_spa: List[Sample] = []

    for item in raw:
        ref_text = clean_text(item.get("referent", ""))
        src = item.get("source_lang", "")
        r_blen = utf8_bytes(ref_text)
        if r_blen > 20:
            if src == "eu":
                mono_eus.append(
                    Sample("mono_eus", ref_text, ("eus_Latn",), False, r_blen)
                )
            elif src == "es":
                mono_spa.append(
                    Sample("mono_spa", ref_text, ("spa_Latn",), False, r_blen)
                )

        # Iterate over all CS utterances per referent (matches reformat-basco-json.py & Table 1 #S~440)
        for cs_entry in item.get("code-switching", []):
            cs_text = clean_text(cs_entry.get("text", ""))
            c_blen = utf8_bytes(cs_text)
            if c_blen > 40:
                cs_samples.append(
                    Sample("cs_eus_spa", cs_text, ("eus_Latn", "spa_Latn"), True, c_blen)
                )

    return cs_samples, mono_eus, mono_spa


def load_lince_pair(
    config_name: str,
    lang1_code: str,
    lang2_code: str,
    cs_dataset_name: str,
    mono2_dataset_name: Optional[str] = None,
) -> Tuple[List[Sample], List[Sample], List[Sample]]:
    """Load a LinCE LID validation parquet split and return (cs, mono_lang2, mono_lang1)."""
    dest = DATA_CACHE_DIR / f"lince_{config_name}_validation.parquet"
    url = LINCE_PARQUET_TEMPLATE.format(config=config_name, split="validation")
    download_file(url, dest)
    df = pd.read_parquet(dest, columns=["words", "lid"])

    cs_samples: List[Sample] = []
    mono2_samples: List[Sample] = []
    mono1_samples: List[Sample] = []

    for words, lid_tags in zip(df["words"], df["lid"]):
        words_list = list(words)
        tags_list = list(lid_tags)
        l1_toks = [w for w, tg in zip(words_list, tags_list) if tg == "lang1"]
        l2_toks = [w for w, tg in zip(words_list, tags_list) if tg == "lang2"]
        has_l1 = len(l1_toks) > 0
        has_l2 = len(l2_toks) > 0

        sent = clean_text(" ".join(words_list))
        blen = utf8_bytes(sent)

        if has_l1 and has_l2:
            if blen > 40:
                maj, min_l, min_b, min_wc, min_toks = _extract_token_l2_stats(
                    {lang1_code: l1_toks, lang2_code: l2_toks}
                )
                cs_samples.append(
                    Sample(
                        dataset=cs_dataset_name,
                        text=sent,
                        gold_labels=tuple(sorted([lang1_code, lang2_code])),
                        is_cs=True,
                        byte_len=blen,
                        l1_label=maj,
                        l2_label=min_l,
                        l2_byte_len=min_b,
                        l2_word_count=min_wc,
                        l2_tokens=min_toks,
                    )
                )
        elif has_l2 and not has_l1:
            if blen > 20 and mono2_dataset_name:
                mono2_samples.append(
                    Sample(mono2_dataset_name, sent, (lang2_code,), False, blen)
                )
        elif has_l1 and not has_l2:
            if blen > 20:
                mono1_samples.append(
                    Sample("mono_eng_pool", sent, (lang1_code,), False, blen)
                )

    return cs_samples, mono2_samples, mono1_samples


def load_ascend_test() -> List[Sample]:
    """Load ASCEND Chinese-English mixed utterances from test split."""
    dest = DATA_CACHE_DIR / "ascend_test.parquet"
    if not dest.exists():
        parquet_urls = requests.get(ASCEND_PARQUET_API, timeout=30).json()
        download_file(parquet_urls[0], dest)

    df = pd.read_parquet(dest)
    mixed = df[df["language"] == "mixed"]
    samples: List[Sample] = []

    for text in mixed["transcription"]:
        cleaned = clean_text(text)
        blen = utf8_bytes(cleaned)
        if blen <= 40:
            continue
        unspaced = bool(UNSPACED_CJK_LATIN_RE.search(cleaned))
        cjk_parts = CJK_CHAR_RE.findall(cleaned)
        lat_parts = LATIN_WORD_RE.findall(cleaned)
        if cjk_parts and lat_parts:
            l1, l2, l2_b, l2_wc, l2_toks = _extract_token_l2_stats(
                {"cmn_Hani": cjk_parts, "eng_Latn": lat_parts}
            )
        else:
            l1, l2, l2_b, l2_wc, l2_toks = "cmn_Hani", "eng_Latn", None, None, []

        samples.append(
            Sample(
                dataset="cs_zho_eng",
                text=cleaned,
                gold_labels=("cmn_Hani", "eng_Latn"),
                is_cs=True,
                byte_len=blen,
                l1_label=l1,
                l2_label=l2,
                l2_byte_len=l2_b,
                l2_word_count=l2_wc,
                l2_tokens=l2_toks,
                has_unspaced_cjk_latin=unspaced,
            )
        )
    return samples


def load_all_datasets() -> Dict[str, List[Sample]]:
    """Load all 7 CS datasets and 6 monolingual datasets."""
    cs_tur_eng, mono_tur = load_tr_en()
    cs_eus_spa, mono_eus, mono_spa = load_basco()
    cs_hin_eng, mono_hin, eng_from_hin = load_lince_pair(
        "lid_hineng", "eng_Latn", "hin_Latn", "cs_hin_eng", "mono_hin"
    )
    cs_npi_eng, mono_npi, eng_from_npi = load_lince_pair(
        "lid_nepeng", "eng_Latn", "npi_Latn", "cs_npi_eng", "mono_npi"
    )
    mono_eng = [
        Sample("mono_eng", s.text, ("eng_Latn",), False, s.byte_len)
        for s in (eng_from_hin + eng_from_npi)
    ]

    cs_spa_eng, _, _ = load_lince_pair(
        "lid_spaeng", "eng_Latn", "spa_Latn", "cs_spa_eng", None
    )
    cs_msa_ea, _, _ = load_lince_pair(
        "lid_msaea", "arb_Arab", "arz_Arab", "cs_msa_ea", None
    )
    cs_zho_eng = load_ascend_test()

    return {
        "cs_tur_eng": cs_tur_eng,
        "cs_eus_spa": cs_eus_spa,
        "cs_hin_eng": cs_hin_eng,
        "cs_npi_eng": cs_npi_eng,
        "mono_eus": mono_eus,
        "mono_spa": mono_spa,
        "mono_tur": mono_tur,
        "mono_hin": mono_hin,
        "mono_npi": mono_npi,
        "mono_eng": mono_eng,
        "cs_spa_eng": cs_spa_eng,
        "cs_msa_ea": cs_msa_ea,
        "cs_zho_eng": cs_zho_eng,
    }
