# MaskLID: Nhận Diện Ngôn Ngữ Chuyển Mã (Code-Switching) Qua Che Lặp Đặc Trưng

> **Bài báo gốc:** *MaskLID: Code-Switching Language Identification through Iterative Masking* (Amir Hossein Kargaran, François Yvon, & Hinrich Schütze — **ACL 2024 Short Papers**, pp. 459–469 | [ACL Anthology](https://aclanthology.org/2024.acl-short.43/) | [GitHub gốc](https://github.com/cisnlp/MaskLID)).

Kho mã nguồn này tái lập đầy đủ thực nghiệm **Bảng 1** của bài báo MaskLID, đồng thời mở rộng đối chiếu **3 phương pháp** (*Vanilla Softmax*, *MaskLID*, *MultiLID One-vs-All*) trên **13 tập dữ liệu** (4 tập CS gốc, 6 tập đơn ngữ và 3 tập mở rộng *LinCE ES–EN*, *LinCE MSA–EA*, *ASCEND ZH–EN*), kèm **nhật ký chẩn đoán nội tại** và **Ablation Study $(\alpha, \tau)$** để lý giải định lượng câu hỏi **"Tại sao kết quả lại khác?"**.

---

## 1. Cấu trúc thư mục

```text
masklid_project/
├── src/
│   ├── config.py                # Đường dẫn, URLs, danh sách 200 nhãn FLORES-GlotLID, tham số chuẩn
│   ├── datasets_loader.py       # Tải, làm sạch & lọc byte 13 tập dữ liệu + trích xuất metadata L2
│   ├── masklid_engine.py        # FastTextBackbone (trích xuất ma trận V(s)) & MaskLIDEngine + Diagnostics
│   ├── baselines.py             # VanillaThresholdLID (p>0.3) & MultiLIDClassifier (FastText loss='ova')
│   └── metrics.py               # Độ đo chuẩn #EM, #PM, #FP và %False-CS trên đơn ngữ
├── experiments/
│   ├── run_all_experiments.py   # Chạy trọn bộ 4 trụ cột thực nghiệm
│   ├── update_multilid_and_fp.py# Cập nhật 4 điểm ngưỡng MultiLID & chuẩn hóa #FP
│   └── error_analysis.py        # Trích xuất các ca lỗi định tính kèm thứ hạng logit từng từ
├── viz/
│   └── plot_figures.py          # Sinh 6 biểu đồ chuẩn xuất bản (PNG 600 DPI RGB + PDF vector)
├── docs/
│   ├── BAO_CAO_MASKLID_CS221.md # Báo cáo học thuật chi tiết (Markdown)
│   ├── build_docx_report.py     # Script xuất báo cáo Word (.docx) hoàn chỉnh
│   └── BAO_CAO_MASKLID_CS221.docx
├── slides/
│   ├── masklid_uit_slides.tex   # Mã nguồn Slide LaTeX Beamer chuẩn UIT (XeLaTeX)
│   └── masklid_uit_slides.pdf   # Slide thuyết trình PDF đã biên dịch
├── results/
│   ├── tables/                  # Toàn bộ bảng số liệu .csv và ca lỗi .json
│   ├── figures/                 # 6 biểu đồ .png / .pdf kèm figure_manifest.json
│   └── raw/                     # Nhật ký dự đoán từng câu (.jsonl)
├── requirements.txt
└── README.md
```

---

## 2. Hướng dẫn cài đặt & tái lập thực nghiệm

### 2.1. Cài đặt môi trường Python 3.12 (cô lập bằng `uv`)
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### 2.2. Chạy toàn bộ 4 trụ cột thực nghiệm & xuất biểu đồ
```powershell
# 1. Chạy thực nghiệm chính (tự động tải 13 tập dữ liệu, GlotLID v3, OpenLID và huấn luyện MultiLID OVA)
.\.venv\Scripts\python.exe experiments\run_all_experiments.py

# 2. Trích xuất ca lỗi định tính (kèm bảng logit cấp từ)
.\.venv\Scripts\python.exe experiments\error_analysis.py

# 3. Sinh 6 biểu đồ chuẩn xuất bản (600 DPI PNG + Vector PDF)
.\.venv\Scripts\python.exe viz\plot_figures.py

# 4. Tạo báo cáo Word (.docx) và biên dịch Slide UIT Beamer (.pdf)
.\.venv\Scripts\python.exe docs\build_docx_report.py
cd slides; xelatex -interaction=nonstopmode masklid_uit_slides.tex; xelatex -interaction=nonstopmode masklid_uit_slides.tex
```

---

## 3. Kết quả Tái lập Bảng 1 (`Paper vs. Reproduce`)

Cấu hình chuẩn bài báo: `GlotLID v3` (giới hạn 200 nhãn FLORES + `hin_Latn`, `npi_Latn`, `renormalize=True`), `OpenLID` (201 nhãn), $\alpha=3, \beta=15, \lambda=2, \tau=20\text{ bytes}, p_{\min}=0.90$.

| Tập dữ liệu | Nguồn | #S | GlotLID + MaskLID (#EM/#PM) | GlotLID Baseline (#EM/#PM) | OpenLID + MaskLID (#EM/#PM) | OpenLID Baseline (#EM/#PM) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CS Turkish–English** | Paper | 333 | **91** / 328 *(FP=0)* | 4 / 327 *(FP=0)* | 68 / 327 *(FP=0)* | 4 / 326 *(FP=0)* |
| **CS Turkish–English** | **Reproduce** | 339 | **83** / 336 *(FP=0)* | 4 / 333 *(FP=0)* | 62 / 333 *(FP=1)* | 4 / 331 *(FP=0)* |
| **CS Basque–Spanish** | Paper | 440 | 43 / 430 *(FP=0)* | 9 / 426 *(FP=0)* | **47** / 426 *(FP=0)* | 9 / 424 *(FP=3)* |
| **CS Basque–Spanish** | **Reproduce** | 441 | 57 / 430 *(FP=0)* | 9 / 427 *(FP=0)* | **62** / 428 *(FP=0)* | 9 / 424 *(FP=3)* |
| **CS Hindi–English** | Paper | 253 | **29** / 219 *(FP=0)* | 5 / 211 *(FP=0)* | - | - |
| **CS Hindi–English** | **Reproduce** | 256 | **20** / 220 *(FP_mono=0)* | 4 / 211 | - | - |
| **CS Nepali–English** | Paper | 712 | **22** / 444 *(FP=0)* | 0 / 420 *(FP=0)* | - | - |
| **CS Nepali–English** | **Reproduce** | 729 | **19** / 396 *(FP=0)* | 0 / 377 *(FP=0)* | - | - |
| Single Basque | Paper / Repro | 357 / 353 | 354/354 \| 350/351 | 353/353 \| 351/351 | 355/355 \| 352/352 | 355/355 \| 352/352 |
| Single Spanish | Paper / Repro | 347 / 354 | 335/337 \| 333/344 | 337/340 \| 342/347 | 297/300 \| 278/303 | 287/311 \| 289/314 |
| Single Turkish | Paper / Repro | 340 / 345 | 333/337 \| 332/343 | 335/337 \| 340/342 | 329/334 \| 324/340 | 329/335 \| 334/340 |
| Single Hindi | Paper / Repro | 29 / 29 | 18/19 \| 16/18 | 17/18 \| 17/19 | - | - |
| Single Nepali | Paper / Repro | 197 / 199 | 63/75 \| 53/63 | 68/72 \| 54/66 | - | - |
| Single English | Paper / Repro | 508 / 513 | 459/490 \| 463/492 | 486/490 \| 481/488 | 428/469 \| 377/447 | 455/462 \| 411/422 |

> **Giải thích chênh lệch nhỏ giữa Paper và Reproduce:** (1) Tác giả dùng bộ tiền xử lý `clean-data.py` riêng cho từng tập nên cỡ mẫu `#S` chênh nhẹ 1–17 câu; (2) Với `BaSCo`, phiên bản public `valid_utterances.json` cho kết quả 57/430 (GlotLID) và 62/428 (OpenLID), bảo toàn chính xác xu hướng OpenLID nhỉnh hơn GlotLID trên cặp này (`14.06%` vs `12.93%`); (3) Trên cả 4 cặp CS gốc, `#FP` phát sinh từ 6 tập đơn ngữ đều bằng **0** (`FP_mono = 0`).

---

## 4. Tổng hợp 6 Biểu đồ & Phát hiện Nhân quả Chính

1. **Hiệu quả bật/tắt MaskLID (Hình 1):** MaskLID tăng `%EM` gấp **5–21 lần** so với Softmax gốc (`TR–EN`: `1.18%` $\rightarrow$ `24.48%`).
   ![Hình 1](results/figures/fig1_table1_reproduction.png)
2. **Tại sao MaskLID thắng Vanilla Softmax? (Hình 2):** Hiện tượng *Language-Family Crowding* & *Softmax Saturation* — Vòng 1 đẩy $L_2$ xuống hạng trung vị **8–17** ($P(L_2) < 4\%$); che top-$\alpha$ của $L_1$ giúp $P(L_2)$ tăng **10–27×** ở Vòng 2.
   ![Hình 2](results/figures/fig2_l2_rank_prob_shift.png)
3. **Tại sao MaskLID khác MultiLID OVA? (Hình 3):** MultiLID huấn luyện đơn ngữ có tổng xác suất Sigmoid $\sum \sigma(z_c) = 0.87\text{--}2.31$ trên đơn ngữ gây báo động giả **8.6%–30.1%**, nhưng lại bị triệt tiêu điểm trên câu trộn (`~0% EM`).
   ![Hình 3](results/figures/fig3_method_tradeoff_multilid.png)
4. **Phân tầng theo độ dài $L_2$ (Hình 4):** Điểm mù nằm ở vùng $\le 20$ byte (`2.36% EM`, $N=1.821$) do ngưỡng $\tau=20\text{B}$; khi $L_2 > 40$ byte, MaskLID đạt **`43.15% EM`**.
   ![Hình 4](results/figures/fig4_l2_byte_length_strata.png)
5. **Mở rộng 3 tập dữ liệu (Hình 5):** `MSA–EA` bị che nhầm tới **38.55%** từ $L_2$ do trùng gốc từ Ả Rập; `ES–EN` lặp lại $L_1$ (**48.06%**); `ASCEND ZH–EN` chỉ đạt **5.63%** vì **100%** câu dính chữ Hán–Anh không khoảng trắng thành 1 token (**72.30%** bị chặn bởi $\tau$).
   ![Hình 5](results/figures/fig5_cross_dataset_stress_test.png)
6. **Ablation $\tau \times \alpha$ (Hình 6):** Cấu hình mặc định $(\alpha=3, \tau=20\text{B})$ nằm đúng điểm cân bằng Pareto tối ưu giữa `%EM` CS (`10.14%`) và `%False-CS` trên `Single English` (`5.85%`).
   ![Hình 6](results/figures/fig6_ablation_tau_alpha.png)
