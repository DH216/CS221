"""Generate polished Microsoft Word (.docx) report for MaskLID CS221 project."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
OUT_DOCX = PROJECT_ROOT / "docs" / "BAO_CAO_MASKLID_CS221.docx"


def set_cell_bg(cell, hex_color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr_cells = table.rows[0].cells
    for j, h in enumerate(headers):
        hdr_cells[j].text = h
        set_cell_bg(hdr_cells[j], "1E3A8A")
        for p in hdr_cells[j].paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(9.5)
                run.font.color.rgb = RGBColor(255, 255, 255)

    for i, r in enumerate(rows):
        row_cells = table.rows[i + 1].cells
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(r):
            row_cells[j].text = str(val)
            set_cell_bg(row_cells[j], bg)
            for p in row_cells[j].paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.size = Pt(9.0)


def add_figure(doc: Document, filename: str, caption: str) -> None:
    img_path = FIGURES_DIR / filename
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(img_path), width=Inches(6.3))
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in cap.runs:
        run.italic = True
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(74, 85, 104)


def main() -> None:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11.5)

    # Title block
    t = doc.add_heading("BÁO CÁO ĐỒ ÁN MÔN HỌC CS221", level=0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph(
        "Tái lập, Mở rộng & Phân tích Cơ chế: MaskLID — Code-Switching Language Identification through Iterative Masking (ACL 2024 Short)"
    )
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in sub.runs:
        run.bold = True
        run.font.size = Pt(12)
        run.font.color.rgb = RGBColor(0, 114, 178)

    # Section 1
    doc.add_heading("1. Giới thiệu bài toán & Động lực nghiên cứu", level=1)
    doc.add_paragraph(
        "Nhận diện ngôn ngữ chuyển mã (Code-Switching Language Identification — CS-LID) là bài toán xác định tập hợp các ngôn ngữ "
        "cùng xuất hiện trong một phát ngôn (ví dụ xen kẽ Thổ Nhĩ Kỳ – Anh hoặc Tây Ban Nha – Anh). Các mô hình LID cấp câu hiện đại "
        "như OpenLID (201 nhãn) và GlotLID v3 (~2.100 nhãn) sử dụng kiến trúc FastText với lớp đầu ra Softmax, vốn được huấn luyện trên văn bản đơn ngữ. "
        "Khi gặp câu chuyển mã chứa ngôn ngữ chính L1 và ngôn ngữ phụ L2, Softmax truyền thống thất bại do hai cơ chế: "
        "(1) Bão hòa Softmax (Softmax Saturation): tổng xác suất bằng 1 khiến L1 hút gần hết xác suất (>0.80–0.99), đẩy L2 xuống dưới ngưỡng 0.30; "
        "(2) Chèn lấn theo họ ngôn ngữ (Language-Family Crowding): các ngôn ngữ họ hàng gần với L1 chia sẻ subword n-gram nên chiếm hết các thứ hạng Top-2 đến Top-10."
    )
    doc.add_paragraph(
        "MaskLID (Kargaran, Yvon, & Schütze, ACL 2024) đề xuất giải pháp hoàn toàn không cần huấn luyện lại (training-free), "
        "không cần tài nguyên ngoài (resource-free), tận dụng ma trận trọng số tuyến tính V(s) = b_c · x_t của FastText để che (mask) "
        "các từ gắn mạnh với L1 (top-α = 3), rồi cho mô hình tự phân loại lại phần văn bản còn lại (nếu dài hơn ngưỡng τ = 20 byte) để làm lộ L2."
    )

    # Section 2
    doc.add_heading("2. Thiết lập thực nghiệm (3 Phương pháp × 13 Tập dữ liệu)", level=1)
    doc.add_paragraph(
        "Toàn bộ văn bản được làm sạch (loại bỏ @mention, URL, ký hiệu #, emoji, chữ số) và lọc theo đúng chuẩn bài báo: "
        "câu Code-Switching > 40 byte UTF-8 và câu Đơn ngữ > 20 byte UTF-8. Chúng tôi đối chiếu 3 phương pháp:"
    )
    for bullet in [
        "Vanilla GlotLID v3 / Vanilla OpenLID: Softmax chọn tối đa top-2 nhãn có xác suất p > 0.30 (Burchell et al., 2024).",
        "MaskLID (GlotLID v3 / OpenLID): Thuật toán gốc (α=3, β=15, λ=2, τ=20 byte, p_min=0.90), giới hạn GlotLID về 200 nhãn FLORES + hin_Latn, npi_Latn.",
        "MultiLID (FastText One-vs-All): Huấn luyện mô hình nhị phân độc lập loss='ova' trên tập cân bằng 203 nhãn đơn ngữ (FLORES-200 dev+devtest + LinCE train hin_Latn/npi_Latn, đã xáo trộn ngẫu nhiên), đánh giá tại ngưỡng động (max - std) và các ngưỡng cố định (0.5, 0.3, 0.15).",
    ]:
        doc.add_paragraph(bullet, style="List Bullet")

    # Section 3: Results
    doc.add_heading("3. Kết quả Thực nghiệm & Phân tích Nhân quả ('Tại sao lại khác?')", level=1)

    doc.add_heading("3.1. Trụ cột 1: Tái lập Bảng 1 (Paper vs. Reproduce)", level=2)
    p1 = pd.read_csv(TABLES_DIR / "pillar1_table1_reproduction.csv")
    p1_rows = []
    for _, r in p1.iterrows():
        om = f"{int(r['open_mask_EM'])}/{int(r['open_mask_PM'])}" if pd.notna(r["open_mask_EM"]) else "-"
        ob = f"{int(r['open_base_EM'])}/{int(r['open_base_PM'])}" if pd.notna(r["open_base_EM"]) else "-"
        p1_rows.append([
            r["dataset"],
            f"{int(r['S_paper'])} / {int(r['S_repro'])}",
            f"{int(r['glot_mask_paper_EM'])}/{int(r['glot_mask_paper_PM'])}",
            f"{int(r['glot_mask_EM'])}/{int(r['glot_mask_PM'])} ({r['glot_mask_pct_EM']:.1f}%)",
            f"{int(r['glot_base_EM'])}/{int(r['glot_base_PM'])} ({r['glot_base_pct_EM']:.1f}%)",
            om,
            ob,
        ])
    add_styled_table(
        doc,
        ["Tập dữ liệu", "#S (Paper/Repro)", "Glot+Mask (Paper)", "Glot+Mask (Repro)", "Glot Base (Repro)", "Open+Mask", "Open Base"],
        p1_rows,
    )
    add_figure(doc, "fig1_table1_reproduction.png", "Hình 1: Đối chiếu tỷ lệ nhận diện đúng (%EM) khi bật và tắt MaskLID trên 4 tập CS gốc.")

    doc.add_heading("3.2. Trụ cột 2: Giải thích sự khác biệt giữa MaskLID, Vanilla và MultiLID", level=2)
    rs = pd.read_csv(TABLES_DIR / "pillar2_rank_shift.csv")
    rs_rows = [
        [
            r["dataset"],
            str(int(r["S"])),
            f"Hạng {int(r['r1_l2_median_rank'])}",
            f"{r['r1_l2_mean_prob']*100:.2f}%",
            f"{r['r2_l2_mean_prob']*100:.2f}%",
            f"{r['r2_l2_top1_rate_pct']:.1f}%",
            r["top_crowding_langs"],
        ]
        for _, r in rs.iterrows()
    ]
    add_styled_table(
        doc,
        ["Tập CS", "#S", "Hạng TV L2 (V1)", "P(L2) V1", "P(L2) V2", "L2 Top-1 V2", "Ngôn ngữ họ hàng chèn lấn (V1)"],
        rs_rows,
    )
    add_figure(doc, "fig2_l2_rank_prob_shift.png", "Hình 2: Cơ chế giải phóng Softmax — thứ hạng và xác suất của L2 trước và sau khi che L1.")
    add_figure(doc, "fig3_method_tradeoff_multilid.png", "Hình 3: Đánh đổi %EM trên CS và %Báo động giả trên câu đơn ngữ giữa MaskLID và MultiLID OVA.")
    add_figure(doc, "fig4_l2_byte_length_strata.png", "Hình 4: Hiệu năng phân tầng theo độ dài thực của L2 (Byte) và điểm mù dưới ngưỡng τ = 20B.")

    doc.add_paragraph(
        "Phân tích định lượng chứng minh: (1) MaskLID thắng Vanilla vì phá vỡ hiện tượng Language-Family Crowding — giải phóng P(L2) tăng 10–27 lần ở Vòng 2; "
        "(2) MultiLID khi huấn luyện thuần đơn ngữ chịu tổng xác suất Sigmoid cao (0.87–2.31 trên đơn ngữ), gây báo động giả 8.6%–26.9% nhưng bị triệt tiêu điểm trên câu trộn (~0% EM); "
        "(3) Theo phân tầng độ dài L2, MaskLID đạt 2.36% ở nhóm ≤ 20B (N=1.821), 24.38% ở 21–40B (N=603) và 43.15% ở > 40B (N=197)."
    )

    doc.add_heading("3.3. Trụ cột 3: Kiểm thử 3 Tập Mở rộng (ES–EN, MSA–EA, ASCEND ZH–EN)", level=2)
    tx = pd.read_csv(TABLES_DIR / "pillar3_error_taxonomy.csv")
    tx_rows = [
        [
            r["dataset"],
            str(int(r["S"])),
            f"{r['masklid_pct_EM']:.2f}%",
            f"{r['mean_pct_words_masked_r1']:.1f}%",
            f"{r['mean_collateral_l2_masked_pct']:.1f}%" if pd.notna(r["mean_collateral_l2_masked_pct"]) else "-",
            f"{r['pct_blocked_by_tau']:.1f}%",
            f"{r['pct_same_lang_repeated']:.1f}%",
        ]
        for _, r in tx.iterrows()
    ]
    add_styled_table(
        doc,
        ["Tập CS", "#S", "MaskLID %EM", "% Từ che V1", "% L2 che nhầm", "% Dừng vì τ", "% Lặp L1 V2"],
        tx_rows,
    )
    add_figure(doc, "fig5_cross_dataset_stress_test.png", "Hình 5: So sánh hiệu năng và cơ chế thất bại trên 3 tập dữ liệu mở rộng.")

    doc.add_heading("3.4. Trụ cột 4: Ablation Study siêu tham số (τ, α) & Ca lỗi định tính", level=2)
    add_figure(doc, "fig6_ablation_tau_alpha.png", "Hình 6: Độ nhạy của MaskLID theo ngưỡng độ dài τ và ngưỡng che α.")

    cases = json.loads((TABLES_DIR / "pillar3_qualitative_cases.json").read_text(encoding="utf-8"))
    case_rows = [
        [
            c["title"],
            c["text"][:65] + ("..." if len(c["text"]) > 65 else ""),
            ", ".join(c["gold"]),
            ", ".join(c["pred_masklid"]),
            ", ".join(c["pred_multilid"]),
        ]
        for c in cases
    ]
    add_styled_table(
        doc,
        ["Kịch bản lỗi / thành công", "Câu ví dụ thực tế", "Nhãn chuẩn", "MaskLID", "MultiLID"],
        case_rows,
    )

    doc.add_heading("4. Kết luận", level=1)
    doc.add_paragraph(
        "MaskLID chứng tỏ ưu thế vượt trội trong bài toán CS-LID không cần huấn luyện lại: tăng %EM gấp 5–21 lần so với Softmax gốc "
        "và giữ 0 ca dương tính giả từ các tập đơn ngữ. Tuy nhiên, thực nghiệm mở rộng chỉ rõ 3 giới hạn cơ bản cần giải quyết ở các nghiên cứu tiếp theo: "
        "điểm mù với từ đơn lẻ dưới ngưỡng τ = 20B, che nhầm 38.55% từ L2 khi hai phương ngữ gần nhau (MSA–EA), và tách từ theo khoảng trắng "
        "gây lỗi gộp token trên các ngôn ngữ không khoảng trắng như tiếng Trung (ASCEND)."
    )

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Saved Word report -> {OUT_DOCX}")


if __name__ == "__main__":
    main()
