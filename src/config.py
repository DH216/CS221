"""Central configuration for MaskLID CS221 experiments."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CACHE_DIR = PROJECT_ROOT / "data_cache"
MODELS_CACHE_DIR = PROJECT_ROOT / "models_cache"
RESULTS_DIR = PROJECT_ROOT / "results"
RAW_RESULTS_DIR = RESULTS_DIR / "raw"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

# Model download URLs
GLOTLID_V3_URL = "https://huggingface.co/cis-lmu/glotlid/resolve/main/model_v3.bin"
OPENLID_URL = "https://huggingface.co/laurievb/OpenLID/resolve/main/model.bin"

GLOTLID_V3_PATH = MODELS_CACHE_DIR / "glotlid_v3.bin"
OPENLID_PATH = MODELS_CACHE_DIR / "openlid.bin"
MULTILID_PATH = MODELS_CACHE_DIR / "multilid_ova.bin"

# Dataset URLs (all verified HTTP 200 endpoints)
TR_EN_URL_CANDIDATES = [
    "https://raw.githubusercontent.com/zeynepyirmibes/code-switching-tr-en/master/TR-EN%20CS%20Corpus%20-%20with%20language%20tags.txt",
    "https://raw.githubusercontent.com/zeynepyirmibes/code-switching-tr-en/main/TR-EN%20CS%20Corpus%20-%20with%20language%20tags.txt",
]
BASCO_URL = "https://raw.githubusercontent.com/Vicomtech/BaSCo-Corpus/main/valid_utterances.json"
LINCE_PARQUET_TEMPLATE = (
    "https://huggingface.co/datasets/lince-benchmark/lince/resolve/refs%2Fconvert%2Fparquet/"
    "{config}/{split}/0000.parquet"
)
ASCEND_PARQUET_API = "https://huggingface.co/api/datasets/CAiRE/ASCEND/parquet/main/test"
FLORES200_URL = "https://tinyurl.com/flores200dataset"

# Exact 200-label subset from cisnlp/MaskLID (commit ef9319ba, ACL 2024)
# Includes hin_Latn and npi_Latn for romanized Hindi/Nepali evaluation.
FLORES_GLOTLID_LABELS = [
    "__label__eng_Latn", "__label__arb_Arab", "__label__rus_Cyrl", "__label__por_Latn",
    "__label__pol_Latn", "__label__ekk_Latn", "__label__ell_Grek", "__label__slk_Latn",
    "__label__slv_Latn", "__label__nld_Latn", "__label__lvs_Latn", "__label__hun_Latn",
    "__label__dan_Latn", "__label__swe_Latn", "__label__lit_Latn", "__label__fin_Latn",
    "__label__mlt_Latn", "__label__cmn_Hani", "__label__nob_Latn", "__label__kor_Hang",
    "__label__ind_Latn", "__label__uzn_Latn", "__label__fil_Latn", "__label__ukr_Cyrl",
    "__label__hin_Deva", "__label__hin_Latn", "__label__afr_Latn", "__label__mar_Deva",
    "__label__ceb_Latn", "__label__ilo_Latn", "__label__zul_Latn", "__label__heb_Hebr",
    "__label__xho_Latn", "__label__vie_Latn", "__label__jpn_Jpan", "__label__guj_Gujr",
    "__label__hrv_Latn", "__label__tur_Latn", "__label__nya_Latn", "__label__tsn_Latn",
    "__label__sna_Latn", "__label__tso_Latn", "__label__tha_Thai", "__label__spa_Latn",
    "__label__deu_Latn", "__label__eus_Latn", "__label__bul_Cyrl", "__label__amh_Ethi",
    "__label__fra_Latn", "__label__ewe_Latn", "__label__mkd_Cyrl", "__label__nso_Latn",
    "__label__tam_Taml", "__label__lin_Latn", "__label__twi_Latn", "__label__yor_Latn",
    "__label__als_Latn", "__label__ibo_Latn", "__label__ben_Beng", "__label__ita_Latn",
    "__label__tpi_Latn", "__label__azj_Latn", "__label__run_Latn", "__label__mya_Mymr",
    "__label__kin_Latn", "__label__ron_Latn", "__label__ces_Latn", "__label__kat_Geor",
    "__label__urd_Arab", "__label__zsm_Latn", "__label__pap_Latn", "__label__bem_Latn",
    "__label__mal_Mlym", "__label__kir_Cyrl", "__label__hye_Armn", "__label__smo_Latn",
    "__label__sin_Sinh", "__label__fij_Latn", "__label__kan_Knda", "__label__pan_Guru",
    "__label__hau_Latn", "__label__epo_Latn", "__label__gaz_Latn", "__label__tir_Ethi",
    "__label__bos_Latn", "__label__srp_Cyrl", "__label__hat_Latn", "__label__pag_Latn",
    "__label__lua_Latn", "__label__war_Latn", "__label__tel_Telu", "__label__tat_Cyrl",
    "__label__sag_Latn", "__label__lug_Latn", "__label__tum_Latn", "__label__swh_Latn",
    "__label__umb_Latn", "__label__som_Latn", "__label__gle_Latn", "__label__kng_Latn",
    "__label__mos_Latn", "__label__lus_Latn", "__label__khk_Cyrl", "__label__asm_Beng",
    "__label__tuk_Latn", "__label__quy_Latn", "__label__ayr_Latn", "__label__luo_Latn",
    "__label__tgk_Cyrl", "__label__cat_Latn", "__label__ssw_Latn", "__label__nno_Latn",
    "__label__cym_Latn", "__label__kik_Latn", "__label__kmb_Latn", "__label__ory_Orya",
    "__label__bel_Cyrl", "__label__bho_Deva", "__label__apc_Arab", "__label__bak_Cyrl",
    "__label__jav_Latn", "__label__yue_Hani", "__label__pbt_Arab", "__label__khm_Khmr",
    "__label__npi_Deva", "__label__npi_Latn", "__label__gug_Latn", "__label__uig_Arab",
    "__label__fur_Latn", "__label__kbp_Latn", "__label__hne_Deva", "__label__kam_Latn",
    "__label__gla_Latn", "__label__kab_Latn", "__label__arz_Arab", "__label__kaz_Cyrl",
    "__label__mri_Latn", "__label__lim_Latn", "__label__srd_Latn", "__label__sun_Latn",
    "__label__plt_Latn", "__label__mni_Beng", "__label__isl_Latn", "__label__vec_Latn",
    "__label__glg_Latn", "__label__scn_Latn", "__label__fao_Latn", "__label__san_Deva",
    "__label__ltz_Latn", "__label__cjk_Latn", "__label__ast_Latn", "__label__lmo_Latn",
    "__label__szl_Latn", "__label__oci_Latn", "__label__fon_Latn", "__label__min_Latn",
    "__label__wol_Latn", "__label__lij_Latn", "__label__ajp_Arab", "__label__snd_Arab",
    "__label__dik_Latn", "__label__ary_Arab", "__label__lao_Laoo", "__label__ars_Arab",
    "__label__bjn_Latn", "__label__shn_Mymr", "__label__crh_Latn", "__label__aeb_Arab",
    "__label__ace_Latn", "__label__ckb_Arab", "__label__dyu_Latn", "__label__ltg_Latn",
    "__label__kmr_Latn", "__label__ban_Latn", "__label__mai_Deva", "__label__fuv_Latn",
    "__label__kac_Latn", "__label__taq_Latn", "__label__bam_Latn", "__label__sat_Olck",
    "__label__tzm_Tfng", "__label__bug_Latn", "__label__dzo_Tibt", "__label__kas_Deva",
    "__label__fas_Arab", "__label__nus_Latn", "__label__knc_Latn", "__label__mag_Deva",
    "__label__taq_Tfng", "__label__kas_Arab", "__label__knc_Arab", "__label__bjn_Arab",
    "__label__ace_Arab", "__label__kea_Latn", "__label__awa_Deva", "__label__acm_Arab",
    "__label__bod_Tibt", "__label__sot_Latn", "__label__ydd_Hebr", "__label__azb_Arab",
]

# Default MaskLID hyperparameters (ACL 2024 Paper Section 4 / Appendix C.2)
MASKLID_PAPER_PARAMS = {
    "alpha": 3,
    "beta": 15,
    "max_lambda": 2,
    "min_length": 20,
    "min_prob": 0.90,
    "max_retry": 3,
    "alpha_step_increase": 3,
    "beta_step_increase": 5,
}

# Paper Table 1 reference numbers for Paper vs. Reproduce comparison
PAPER_TABLE1_REF = {
    "cs_tur_eng": {"S": 333, "glot_mask": (91, 328, 0), "glot_base": (4, 327, 0), "open_mask": (68, 327, 0), "open_base": (4, 326, 0)},
    "cs_eus_spa": {"S": 440, "glot_mask": (43, 430, 0), "glot_base": (9, 426, 0), "open_mask": (47, 426, 0), "open_base": (9, 424, 3)},
    "cs_hin_eng": {"S": 253, "glot_mask": (29, 219, 0), "glot_base": (5, 211, 0), "open_mask": None, "open_base": None},
    "cs_npi_eng": {"S": 712, "glot_mask": (22, 444, 0), "glot_base": (0, 420, 0), "open_mask": None, "open_base": None},
    "mono_eus": {"S": 357, "glot_mask": (354, 354), "glot_base": (353, 353), "open_mask": (355, 355), "open_base": (355, 355)},
    "mono_spa": {"S": 347, "glot_mask": (335, 337), "glot_base": (337, 340), "open_mask": (297, 300), "open_base": (287, 311)},
    "mono_tur": {"S": 340, "glot_mask": (333, 337), "glot_base": (335, 337), "open_mask": (329, 334), "open_base": (329, 335)},
    "mono_hin": {"S": 29,  "glot_mask": (18, 19),   "glot_base": (17, 18),   "open_mask": None,       "open_base": None},
    "mono_npi": {"S": 197, "glot_mask": (63, 75),   "glot_base": (68, 72),   "open_mask": None,       "open_base": None},
    "mono_eng": {"S": 508, "glot_mask": (459, 490), "glot_base": (486, 490), "open_mask": (428, 469), "open_base": (455, 462)},
}

# Canonicalize Chinese script variants for fair cross-method evaluation on ASCEND
LABEL_ALIASES = {
    "zho_Hans": "cmn_Hani",
    "zho_Hant": "cmn_Hani",
    "zho_Hani": "cmn_Hani",
    "cmn_Hani": "cmn_Hani",
}
