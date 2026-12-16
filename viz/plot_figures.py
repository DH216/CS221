"""Generate 6 publication-ready, self-explanatory Vietnamese figures for MaskLID CS221."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, TABLES_DIR

# Okabe-Ito colorblind-safe palette
OI = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "grey": "#666666",
    "dark": "#1A1A1A",
}


def setup_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def add_header_and_takeaway(
    fig: plt.Figure,
    title: str,
    subtitle: str,
    takeaway: str,
    title_y: float = 0.965,
    sub_y: float = 0.915,
    box_y: float = 0.025,
) -> None:
    """Place clear title, parameter/N subtitle, and framed Key Takeaway box."""
    fig.text(
        0.5, title_y, title,
        ha="center", va="top", fontsize=12.5, fontweight="bold", color=OI["dark"],
    )
    fig.text(
        0.5, sub_y, subtitle,
        ha="center", va="top", fontsize=9.2, color="#4A5568",
    )
    fig.text(
        0.5, box_y, takeaway,
        ha="center", va="bottom", fontsize=9.0, color=OI["dark"],
        bbox=dict(
            boxstyle="round,pad=0.55",
            facecolor="#F0F5FA",
            edgecolor=OI["blue"],
            linewidth=1.1,
        ),
    )


def save_both(fig: plt.Figure, stem: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIGURES_DIR / f"{stem}.png"
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=600)
    fig.savefig(pdf_path)
    plt.close(fig)
    with Image.open(png_path) as im:
        im.convert("RGB").save(png_path, dpi=(600, 600))
    print(f"Exported {png_path.name} & {pdf_path.name}")


def plot_fig1(p1: pd.DataFrame) -> None:
    cs = p1[p1["is_cs"] == True].copy()
    labels_map = {
        "cs_tur_eng": "Thổ Nhĩ Kỳ – Anh\n(TR–EN, N=339)",
        "cs_eus_spa": "Basque – Tây Ban Nha\n(BaSCo, N=441)",
        "cs_hin_eng": "Hindi – Anh\n(LinCE Latin, N=256)",
        "cs_npi_eng": "Nepali – Anh\n(LinCE Latin, N=729)",
    }
    x = np.arange(len(cs))
    w = 0.20

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    fig.subplots_adjust(top=0.83, bottom=0.22, left=0.08, right=0.97)

    series = [
        ("GlotLID Gốc (Softmax > 0.3)", "glot_base", OI["sky"], "//"),
        ("GlotLID + MaskLID", "glot_mask", OI["blue"], ""),
        ("OpenLID Gốc (Softmax > 0.3)", "open_base", OI["orange"], ".."),
        ("OpenLID + MaskLID", "open_mask", OI["vermillion"], ""),
    ]

    for idx, (lbl, prefix, col, hatch) in enumerate(series):
        vals = []
        annots = []
        for _, r in cs.iterrows():
            v = r[f"{prefix}_pct_EM"]
            em = r[f"{prefix}_EM"]
            s = r["S_repro"]
            if pd.isna(v):
                vals.append(0.0)
                annots.append("N/A")
            else:
                vals.append(float(v))
                annots.append(f"{v:.1f}%\n({int(em)}/{int(s)})")
        bars = ax.bar(
            x + (idx - 1.5) * w, vals, width=w,
            label=lbl, color=col, edgecolor="#222222", linewidth=0.6, hatch=hatch,
        )
        for b, ann in zip(bars, annots):
            if ann == "N/A":
                continue
            ax.text(
                b.get_x() + b.get_width() / 2, b.get_height() + 0.6, ann,
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=OI["dark"],
            )

    ax.set_xticks(x)
    ax.set_xticklabels([labels_map[d] for d in cs["dataset"]], fontsize=9.5)
    ax.set_ylabel("Tỷ lệ nhận diện đúng cả 2 ngôn ngữ (% Exact Match)", fontsize=9.8)
    ax.set_ylim(0, 31)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, fontsize=8.8, ncol=2)

    add_header_and_takeaway(
        fig,
        "Hình 1: Hiệu quả nhận diện Code-Switching (% Exact Match) khi bật MaskLID trên 4 tập gốc",
        "Tái lập Bảng 1 (ACL 2024) | Cấu hình: α=3, β=15, λ=2, τ=20 byte | Nhãn trên cột: % (#EM / #S)",
        "KẾT LUẬN: MaskLID tăng tỷ lệ nhận diện đúng cả 2 ngôn ngữ gấp 5–21 lần so với Softmax gốc (TR–EN: 1.2% → 24.5%),\n"
        "đồng thời giữ 0 ca dương tính giả từ các tập đơn ngữ (#FP_mono = 0). OpenLID không hỗ trợ Hindi/Nepali chữ Latin (N/A).",
    )
    save_both(fig, "fig1_table1_reproduction")


def plot_fig2(rs: pd.DataFrame) -> None:
    order = ["cs_tur_eng", "cs_eus_spa", "cs_hin_eng", "cs_npi_eng", "cs_spa_eng", "cs_msa_ea", "cs_zho_eng"]
    name_map = {
        "cs_tur_eng": "TR–EN",
        "cs_eus_spa": "EU–ES",
        "cs_hin_eng": "HI–EN",
        "cs_npi_eng": "NE–EN",
        "cs_spa_eng": "ES–EN",
        "cs_msa_ea": "MSA–EA",
        "cs_zho_eng": "ZH–EN",
    }
    df = rs.set_index("dataset").loc[order].reset_index()
    x = np.arange(len(df))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 6.0))
    fig.subplots_adjust(top=0.81, bottom=0.23, left=0.07, right=0.98, wspace=0.25)

    # Panel A: R1 median rank of L2 + top crowding language annotation
    bars1 = ax1.bar(x, df["r1_l2_median_rank"], width=0.55, color=OI["vermillion"], edgecolor="#222222", alpha=0.88)
    for b, rk, cr in zip(bars1, df["r1_l2_median_rank"], df["top_crowding_langs"]):
        top_sib = cr.split(",")[0].split("(")[0].strip()
        ax1.text(
            b.get_x() + b.get_width() / 2, b.get_height() + 0.4,
            f"Hạng {int(rk)}\n({top_sib})", ha="center", va="bottom", fontsize=7.6, color=OI["dark"],
        )
    ax1.set_title("A. Thứ hạng trung vị của L₂ ở Vòng 1 (càng cao càng bị chèn)", fontsize=10.0, fontweight="bold", pad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([name_map[d] for d in df["dataset"]], fontsize=9.0)
    ax1.set_ylabel("Thứ hạng trung vị của L₂ trong Softmax", fontsize=9.3)
    ax1.set_ylim(0, 22)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Mean probability of L2 in Round 1 vs Round 2
    b_r1 = ax2.bar(x - w / 2, df["r1_l2_mean_prob"] * 100, width=w, label="Vòng 1 (Chưa che L₁)", color=OI["sky"], edgecolor="#222222")
    b_r2 = ax2.bar(x + w / 2, df["r2_l2_mean_prob"] * 100, width=w, label="Vòng 2 (Đã che L₁)", color=OI["blue"], edgecolor="#222222")
    for b in b_r1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.7, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.2)
    for b in b_r2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.7, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax2.axhline(30, color=OI["green"], linestyle="--", linewidth=1.1, label="Ngưỡng Baseline (30%)")
    ax2.set_title("B. Xác suất trung bình P(L₂) trước và sau khi che L₁", fontsize=10.0, fontweight="bold", pad=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([name_map[d] for d in df["dataset"]], fontsize=9.0)
    ax2.set_ylabel("Xác suất Softmax trung bình P(L₂) (%)", fontsize=9.3)
    ax2.set_ylim(0, 54)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8.3, frameon=True)

    add_header_and_takeaway(
        fig,
        "Hình 2: Cơ chế giải phóng Softmax — Thứ hạng và xác suất ngôn ngữ phụ (L₂) trước và sau khi che L₁",
        "Phân tích nhật ký dự đoán nội tại trên GlotLID v3 qua 7 tập Code-Switching (Tổng N = 3.062 câu)",
        "KẾT LUẬN: Ở Vòng 1, L₁ và các ngôn ngữ họ hàng gần (như azj_Latn với tiếng Thổ, hin_Latn với tiếng Nepal) chiếm lĩnh đỉnh Softmax\n"
        "đẩy L₂ xuống hạng trung vị 8–17 (P < 4%). Sau khi che các từ top-α của L₁, xác suất P(L₂) tăng vọt 10–27 lần ở Vòng 2.",
    )
    save_both(fig, "fig2_l2_rank_prob_shift")


def plot_fig3(p2: pd.DataFrame) -> None:
    # Compute Pooled CS %EM (over 4 orig CS sets) vs Pooled Monolingual %False-CS (over 6 mono sets)
    orig_cs = {"cs_tur_eng", "cs_eus_spa", "cs_hin_eng", "cs_npi_eng"}
    mono_sets = {"mono_eus", "mono_spa", "mono_tur", "mono_hin", "mono_npi", "mono_eng"}

    points = []
    configs = [
        ("vanilla_glot", "Vanilla GlotLID (p>0.3)", OI["sky"], "s", 95),
        ("masklid_glot", "MaskLID (GlotLID v3)", OI["blue"], "*", 220),
        ("vanilla_open", "Vanilla OpenLID (p>0.3)", OI["orange"], "D", 85),
        ("masklid_open", "MaskLID (OpenLID)", OI["vermillion"], "^", 120),
        ("multilid_05", "MultiLID OVA (p>0.5)", OI["purple"], "o", 80),
        ("multilid_dyn", "MultiLID OVA (Động max-std)", OI["purple"], "o", 105),
        ("multilid_03", "MultiLID OVA (p>0.3)", OI["purple"], "o", 80),
        ("multilid_015", "MultiLID OVA (p>0.15)", OI["purple"], "o", 80),
    ]
    for m_key, lbl, col, mk, sz in configs:
        sub = p2[p2["method"] == m_key]
        # Use common supported sets for fair comparison
        cs_sub = sub[sub["dataset"].isin(orig_cs)]
        mn_sub = sub[sub["dataset"].isin(mono_sets)]
        cs_em_pct = 100.0 * cs_sub["EM"].sum() / cs_sub["S"].sum()
        mn_fcs_pct = 100.0 * mn_sub["false_cs"].sum() / mn_sub["S"].sum()
        points.append((m_key, lbl, mn_fcs_pct, cs_em_pct, col, mk, sz))

    fig, ax = plt.subplots(figsize=(10.2, 6.0))
    fig.subplots_adjust(top=0.82, bottom=0.22, left=0.09, right=0.96)

    # Ideal Top-Left quadrant shading
    ax.axvspan(0, 8, ymin=0.45, ymax=1.0, color="#E6F4EA", alpha=0.65, zorder=0)
    ax.text(4.0, 14.8, "VÙNG LÝ TƯỞNG\n(%EM cao, %Báo động giả thấp)", ha="center", va="center",
            fontsize=8.5, fontweight="bold", color=OI["green"])

    # Connect MultiLID threshold trajectory
    ml_pts = [p for p in points if p[0].startswith("multilid_")]
    ax.plot([p[2] for p in ml_pts], [p[3] for p in ml_pts], color=OI["purple"], linestyle="--", linewidth=1.4, alpha=0.8)

    offsets = {
        "vanilla_glot": (-2.2, 2.8),
        "masklid_glot": (1.0, 0.3),
        "vanilla_open": (1.6, 1.8),
        "masklid_open": (1.0, -0.5),
        "multilid_05": (-1.5, 1.5),
        "multilid_dyn": (-1.2, 1.5),
        "multilid_03": (-1.8, 1.5),
        "multilid_015": (-4.5, 2.2),
    }

    for m_key, lbl, x_val, y_val, col, mk, sz in points:
        ax.scatter(x_val, y_val, c=col, marker=mk, s=sz, edgecolors="#222222", linewidths=0.8, zorder=4)
        dx, dy = offsets.get(m_key, (0.5, 0.5))
        ax.annotate(
            f"{lbl}\n({x_val:.1f}%, {y_val:.2f}%)",
            xy=(x_val, y_val), xytext=(x_val + dx, y_val + dy),
            fontsize=7.8, fontweight="bold" if "masklid" in m_key else "normal",
            color=OI["dark"],
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7),
        )

    ax.set_xlabel("Tỷ lệ báo động giả đa nhãn trên 6 tập Đơn ngữ (% False-CS ↓ — Càng thấp càng tốt)", fontsize=9.6)
    ax.set_ylabel("Tỷ lệ nhận diện đúng CS gộp (% Exact Match ↑)", fontsize=9.6)
    ax.set_xlim(-0.5, 32.5)
    ax.set_ylim(-0.8, 17.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    add_header_and_takeaway(
        fig,
        "Hình 3: Đánh đổi giữa Tỷ lệ bắt đúng Code-Switching (%EM ↑) và Báo động giả Đơn ngữ (%False-CS ↓)",
        "So sánh MaskLID, Vanilla Softmax và quỹ đạo ngưỡng của MultiLID OVA (huấn luyện 203 nhãn đơn ngữ FLORES-200 + LinCE)",
        "KẾT LUẬN: Không có dữ liệu CS huấn luyện, các đầu ra Sigmoid độc lập của MultiLID bị triệt tiêu điểm trên câu pha trộn (~0% EM)\n"
        "nhưng lại đẩy %False-CS đơn ngữ lên 8.6%–30.1% khi hạ ngưỡng; MaskLID đạt 10.1%–15.9% EM với chỉ 4.4%–7.4% False-CS.",
    )
    save_both(fig, "fig3_method_tradeoff_multilid")


def plot_fig4(strata: pd.DataFrame) -> None:
    buckets = ["<= 20 B", "21-40 B", "> 40 B"]
    b_labels = [
        "Ngắn (≤ 20 Byte)\nThường chỉ 1–2 từ L₂\n(N = 1.821)",
        "Trung bình (21–40 Byte)\nCụm từ L₂ rõ ràng\n(N = 603)",
        "Dài (> 40 Byte)\nMệnh đề L₂ hoàn chỉnh\n(N = 197)",
    ]
    x = np.arange(len(buckets))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10.2, 6.0))
    fig.subplots_adjust(top=0.82, bottom=0.23, left=0.09, right=0.97)

    methods = [
        ("vanilla_glot", "Vanilla GlotLID (Softmax > 0.3)", OI["sky"], "//"),
        ("masklid_glot", "MaskLID (GlotLID v3, τ = 20B)", OI["blue"], ""),
        ("multilid_dyn", "MultiLID (OVA Động)", OI["purple"], ".."),
    ]
    for idx, (m_key, lbl, col, hatch) in enumerate(methods):
        sub = strata[strata["method"] == m_key].set_index("l2_bucket").loc[buckets]
        vals = sub["pct_EM"].values
        ems = sub["EM"].values
        ss = sub["S"].values
        bars = ax.bar(
            x + (idx - 1) * w, vals, width=w,
            label=lbl, color=col, edgecolor="#222222", linewidth=0.6, hatch=hatch,
        )
        for b, v, em, s in zip(bars, vals, ems, ss):
            ax.text(
                b.get_x() + b.get_width() / 2, b.get_height() + 0.8,
                f"{v:.1f}%\n({int(em)}/{int(s)})",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold" if m_key == "masklid_glot" else "normal",
            )

    ax.axvline(0.5, color=OI["vermillion"], linestyle="--", linewidth=1.3)
    ax.text(0.53, 44.5, "Ranh giới ngưỡng dừng\nτ = 20 Byte của MaskLID", color=OI["vermillion"], fontsize=8.6, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(b_labels, fontsize=9.3)
    ax.set_ylabel("Tỷ lệ nhận diện đúng cả 2 ngôn ngữ (% Exact Match)", fontsize=9.6)
    ax.set_ylim(0, 52)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, fontsize=8.8)

    add_header_and_takeaway(
        fig,
        "Hình 4: Hiệu năng phát hiện Code-Switching phân tầng theo độ dài phần ngôn ngữ phụ (L₂)",
        "Tổng hợp trên toàn bộ câu CS có gán nhãn từ (TR–EN, HI–EN, NE–EN, ES–EN, MSA–EA, ZH–EN | Tổng N = 2.621 câu)",
        "KẾT LUẬN: Điểm mù lớn nhất của MaskLID nằm ở nhóm L₂ ≤ 20 Byte (chỉ đạt 2.4%) vì điều kiện dừng τ = 20B chủ động ngắt\n"
        "để tránh đoán nhầm từ vay mượn đơn lẻ; khi phần L₂ vượt > 40 Byte, tỷ lệ nhận diện đúng của MaskLID tăng vọt lên 43.1%.",
    )
    save_both(fig, "fig4_l2_byte_length_strata")


def plot_fig5(p2: pd.DataFrame, tax: pd.DataFrame) -> None:
    ds_order = ["cs_tur_eng", "cs_spa_eng", "cs_msa_ea", "cs_zho_eng"]
    ds_labels = [
        "Thổ – Anh\nTR–EN\n(N=339)",
        "Tây Ban Nha – Anh\nLinCE ES–EN\n(N=926)",
        "Ả Rập Chuẩn – Ai Cập\nLinCE MSA–EA\n(N=158)",
        "Trung – Anh (Dính chữ)\nASCEND ZH–EN\n(N=213)",
    ]
    x = np.arange(len(ds_order))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 6.2))
    fig.subplots_adjust(top=0.81, bottom=0.24, left=0.07, right=0.98, wspace=0.25)

    # Panel A: %EM across methods
    w = 0.25
    for idx, (m_key, lbl, col) in enumerate([
        ("vanilla_glot", "Vanilla GlotLID", OI["sky"]),
        ("masklid_glot", "MaskLID (GlotLID)", OI["blue"]),
        ("multilid_dyn", "MultiLID (OVA Động)", OI["purple"]),
    ]):
        sub = p2[(p2["method"] == m_key) & (p2["dataset"].isin(ds_order))].set_index("dataset").loc[ds_order]
        bars = ax1.bar(x + (idx - 1) * w, sub["pct_EM"], width=w, label=lbl, color=col, edgecolor="#222222", linewidth=0.6)
        for b, v in zip(bars, sub["pct_EM"]):
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax1.set_title("A. Tỷ lệ nhận diện đúng (% Exact Match)", fontsize=10.0, fontweight="bold", pad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ds_labels, fontsize=8.0)
    ax1.set_ylabel("% Exact Match (↑)", fontsize=9.3)
    ax1.set_ylim(0, 34)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True)

    # Panel B: Mechanistic error breakdown
    t_sub = tax.set_index("dataset").loc[ds_order]
    w2 = 0.25
    bars_c = ax2.bar(x - w2, t_sub["mean_collateral_l2_masked_pct"], width=w2, label="% Từ L₂ bị che nhầm Vòng 1", color=OI["vermillion"], edgecolor="#222222")
    bars_t = ax2.bar(x, t_sub["pct_blocked_by_tau"], width=w2, label="% Dừng sớm do còn ≤ 20B (τ)", color=OI["orange"], edgecolor="#222222")
    bars_r = ax2.bar(x + w2, t_sub["pct_same_lang_repeated"], width=w2, label="% Lặp lại cùng nhãn L₁ Vòng 2", color=OI["grey"], edgecolor="#222222")
    for bars in (bars_c, bars_t, bars_r):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.2)

    ax2.set_title("B. Chỉ số chẩn đoán nguyên nhân thất bại của MaskLID", fontsize=10.0, fontweight="bold", pad=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ds_labels, fontsize=8.0)
    ax2.set_ylabel("Tỷ lệ (%) trong tập dữ liệu", fontsize=9.3)
    ax2.set_ylim(0, 86)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    add_header_and_takeaway(
        fig,
        "Hình 5: Sức chịu đựng và nguyên nhân thất bại của MaskLID trên các bộ dữ liệu mở rộng",
        "Đối chiếu 3 kịch bản giao thoa: Đồng dạng Latin (ES–EN), Phương ngữ gần (MSA–EA) và Hán–Anh không khoảng trắng (ASCEND)",
        "KẾT LUẬN: Mỗi tập lộ 1 cơ chế gãy khác nhau: (1) MSA–EA bị che nhầm tới 38.5% từ L₂ do trùng gốc từ Ả Rập; (2) ES–EN lặp lại L₁\n"
        "(48.1%) vì từ chung không vào top-α; (3) ASCEND chỉ đạt 5.6% vì 100% câu dính chữ Hán–Anh thành 1 token (72.3% bị chặn bởi τ).",
    )
    save_both(fig, "fig5_cross_dataset_stress_test")


def plot_fig6(ab: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 6.0))
    fig.subplots_adjust(top=0.81, bottom=0.23, left=0.07, right=0.98, wspace=0.23)

    styles = {
        1: (OI["sky"], "o", "--"),
        3: (OI["blue"], "s", "-"),
        5: (OI["vermillion"], "^", "-."),
        10: (OI["purple"], "D", ":"),
    }

    for alpha in [1, 3, 5, 10]:
        sub = ab[ab["alpha"] == alpha].sort_values("tau")
        col, mk, ls = styles[alpha]
        lw = 2.4 if alpha == 3 else 1.6
        ax1.plot(sub["tau"], sub["cs_pooled_pct_EM"], color=col, marker=mk, linestyle=ls, linewidth=lw, label=f"α = {alpha}")
        ax2.plot(sub["tau"], sub["mono_eng_pct_false_cs"], color=col, marker=mk, linestyle=ls, linewidth=lw, label=f"α = {alpha}")

    # Mark paper default (alpha=3, tau=20)
    def_row = ab[(ab["alpha"] == 3) & (ab["tau"] == 20)].iloc[0]
    ax1.scatter([20], [def_row["cs_pooled_pct_EM"]], color=OI["orange"], s=220, marker="*", edgecolors="#111111", zorder=6, label="Mặc định (α=3, τ=20B)")
    ax2.scatter([20], [def_row["mono_eng_pct_false_cs"]], color=OI["orange"], s=220, marker="*", edgecolors="#111111", zorder=6, label="Mặc định (α=3, τ=20B)")

    ax1.set_title("A. Tỷ lệ bắt đúng CS gộp (%EM ↑) theo τ và α", fontsize=10.0, fontweight="bold", pad=8)
    ax1.set_xlabel("Ngưỡng độ dài còn lại tối thiểu τ (Byte)", fontsize=9.3)
    ax1.set_ylabel("Pooled CS % Exact Match (N = 1.765)", fontsize=9.3)
    ax1.set_ylim(0, 22)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True)

    ax2.set_title("B. Báo động giả trên Single English (%False-CS ↓)", fontsize=10.0, fontweight="bold", pad=8)
    ax2.set_xlabel("Ngưỡng độ dài còn lại tối thiểu τ (Byte)", fontsize=9.3)
    ax2.set_ylabel("Single English % False-CS (N = 513)", fontsize=9.3)
    ax2.set_ylim(0, 41)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True)

    add_header_and_takeaway(
        fig,
        "Hình 6: Phân tích độ nhạy siêu tham số — Đánh đổi giữa nhận diện CS và bảo vệ câu Đơn ngữ",
        "Khảo sát lưới τ = 5, 10, 15, 20, 25, 30, 40 byte và α = 1, 3, 5, 10 trên GlotLID v3 (4 tập CS gốc & Single English)",
        "KẾT LUẬN: Giảm τ xuống 10B nâng %EM gộp từ 10.1% lên 15.2% nhưng làm báo động giả tiếng Anh tăng gấp đôi (5.9% → 12.3%).\n"
        "Cấu hình mặc định (α = 3, τ = 20B) là điểm cân bằng Pareto tối ưu giữa độ nhạy phát hiện CS và độ sạch trên văn bản đơn ngữ.",
    )
    save_both(fig, "fig6_ablation_tau_alpha")


def main() -> None:
    setup_style()
    p1 = pd.read_csv(TABLES_DIR / "pillar1_table1_reproduction.csv")
    p2 = pd.read_csv(TABLES_DIR / "pillar2_method_comparison.csv")
    rs = pd.read_csv(TABLES_DIR / "pillar2_rank_shift.csv")
    st = pd.read_csv(TABLES_DIR / "pillar2_l2_length_strata.csv")
    tx = pd.read_csv(TABLES_DIR / "pillar3_error_taxonomy.csv")
    ab = pd.read_csv(TABLES_DIR / "pillar4_ablation_tau_alpha.csv")

    plot_fig1(p1)
    plot_fig2(rs)
    plot_fig3(p2)
    plot_fig4(st)
    plot_fig5(p2, tx)
    plot_fig6(ab)

    manifest = {
        "source_tables": [
            "pillar1_table1_reproduction.csv",
            "pillar2_method_comparison.csv",
            "pillar2_rank_shift.csv",
            "pillar2_l2_length_strata.csv",
            "pillar3_error_taxonomy.csv",
            "pillar4_ablation_tau_alpha.csv",
        ],
        "palette": "Okabe-Ito (colorblind-safe)",
        "dpi": 600,
        "formats": ["png", "pdf"],
    }
    (FIGURES_DIR / "figure_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("All 6 figures + manifest generated successfully.")


if __name__ == "__main__":
    main()
