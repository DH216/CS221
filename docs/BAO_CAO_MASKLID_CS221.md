# BÁO CÁO ĐỒ ÁN MÔN HỌC CS221
## Phân tích & Tái lập Thực nghiệm: *MaskLID: Code-Switching Language Identification through Iterative Masking* (ACL 2024 Short)

---

## 1. Giới thiệu bài toán & Động lực nghiên cứu

### 1.1. Thách thức của nhận diện ngôn ngữ chuyển mã (CS-LID)
*Code-Switching* (CS) là hiện tượng người dùng xen kẽ hai hay nhiều ngôn ngữ ($L_1, L_2, \dots$) trong cùng một câu hoặc đoạn hội thoại. Dù rất phổ biến trên mạng xã hội, các mô hình nhận diện ngôn ngữ (LID) cấp câu hiện đại như **OpenLID** (201 nhãn) hay **GlotLID** (~2.100 nhãn) được huấn luyện trên văn bản đơn ngữ bằng hàm mất mát *Cross-Entropy* kết hợp lớp chuẩn hóa **Softmax**:

$$P(c \mid s) = \frac{\exp\!\left(\mathbf{b}_c \cdot \frac{1}{T}\sum_{t=1}^T \mathbf{x}_t\right)}{\sum_{c'=1}^N \exp\!\left(\mathbf{b}_{c'} \cdot \frac{1}{T}\sum_{t=1}^T \mathbf{x}_t\right)}$$

Khi câu $s$ chứa chủ yếu ngôn ngữ chính $L_1$ và một phần ngôn ngữ phụ $L_2$, hai cơ chế sau khiến Softmax truyền thống thất bại:
1. **Bão hòa Softmax (*Softmax Saturation*):** Ràng buộc $\sum_{c=1}^N P(c \mid s) = 1$ khiến $L_1$ hút phần lớn khối xác suất ($>0.80\text{--}0.99$), đẩy $L_2$ xuống dưới ngưỡng cắt thông thường ($p > 0.30$).
2. **Chèn lấn theo họ ngôn ngữ (*Language-Family Crowding*):** Khi số lớp $N$ mở rộng lên 200+, các ngôn ngữ họ hàng gần với $L_1$ (như tiếng Azerbaijan `azj_Latn`, Tatar Krym `crh_Latn`, Turkmen `tuk_Latn` đối với tiếng Thổ `tur_Latn`) chia sẻ nhiều *subword n-gram* với $L_1$, chiếm hết các vị trí Top-2 đến Top-10 và đẩy $L_2$ xuống rất sâu.

### 1.2. Đóng góp của MaskLID
MaskLID (Kargaran, Yvon, & Schütze, ACL 2024) giải quyết bài toán này theo hướng **hoàn toàn không cần huấn luyện lại (*training-free*)**, **không cần tài nguyên ngoài (*resource-free*)**, và **có tính giải thích (*word-level attribution*)** bằng cách khai thác chính cấu trúc tuyến tính của FastText để che (*mask*) các từ đặc trưng cho $L_1$, buộc mô hình phân loại lại phần văn bản còn lại ở vòng lặp tiếp theo.

---

## 2. Cơ sở lý thuyết & Thuật toán MaskLID

### 2.1. Ma trận đóng góp cấp từ $\mathbf{V}(s)$
Với câu $s$ tách theo ranh giới khoảng trắng thành $W$ từ, vector biểu diễn của từ thứ $t$ là tổng các vector đặc trưng *subword n-gram* cấu thành từ đó ($\mathbf{x}_t$). Ma trận logit $\mathbf{V}(s) \in \mathbb{R}^{N \times W}$ đo mức độ đóng góp của từng từ $t$ cho từng ngôn ngữ $c$:

$$\mathbf{V}_{c,t}(s) = \mathbf{b}_c \cdot \mathbf{x}_t$$

### 2.2. Quy trình che lặp và vai trò tách biệt của $\alpha, \beta, \tau, \lambda$
Tại mỗi vòng lặp $i < \lambda$:
1. Dự đoán nhãn chiếm ưu thế hiện tại $L_u = \arg\max_c P(c \mid u)$ trên phần văn bản chưa bị che $u$.
2. Duyệt từng từ $t \in u$ theo cột $\mathbf{V}_{:,t}(s)$:
   - **Ngưỡng che mạnh ($\alpha = 3$):** Nếu $L_u$ nằm trong **top-$\alpha$** ngôn ngữ có logit cao nhất của từ $t$, từ $t$ được xem là *pseudo-anchor* của $L_u$ và bị **che (loại khỏi $u$)**.
   - **Ngưỡng gán yếu ($\beta = 15 > \alpha$):** Nếu $L_u$ nằm trong **top-$\beta$**, từ $t$ được gom vào tập kiểm chứng của $L_u$ (nhưng *không* bị che nếu ngoài top-$\alpha$).
3. **Kiểm chứng độ tin cậy (Appendix B):** Tập từ gán cho $L_u$ phải có độ dài $> \tau$ byte và đạt xác suất dự đoán $> p_{\min} = 0.90$ (nếu chưa đạt, tăng $\alpha, \beta$ và thử lại tối đa `max_retry = 3` lần).
4. **Điều kiện dừng ($\tau = 20$ byte, $\lambda = 2$):** Nếu phần còn lại của $u$ có kích thước $< \tau$ byte hoặc đã đủ $\lambda$ vòng lặp thì dừng.

*Ý nghĩa thiết kế:* Việc tách riêng $\alpha$ (hẹp, chỉ che từ cực kỳ đặc trưng để không làm tổn hại $L_2$) và $\beta$ (rộng hơn, đảm bảo tập từ gán đủ $\tau$ byte để kiểm chứng $p > 0.90$) giúp MaskLID vừa làm lộ $L_2$, vừa giữ tỷ lệ dương tính giả `#FP` cực thấp.

---

## 3. Thiết lập thực nghiệm & Độ đo

### 3.1. Bộ dữ liệu (13 tập: 4 CS gốc + 6 Đơn ngữ + 3 CS mở rộng)
Toàn bộ văn bản được làm sạch (xóa `@mention`, URL, ký hiệu `#`, emoji, chữ số) và lọc theo đúng chuẩn bài báo: câu **CS phải $> 40$ byte UTF-8**, câu **Đơn ngữ phải $> 20$ byte UTF-8**:
- **Nhóm tái lập Bảng 1:** `cs_tur_eng` ($N=339$), `cs_eus_spa` ($N=441$), `cs_hin_eng` ($N=256$), `cs_npi_eng` ($N=729$), cùng 6 tập đơn ngữ (`mono_eus` 353, `mono_spa` 354, `mono_tur` 345, `mono_hin` 29, `mono_npi` 199, `mono_eng` 513).
- **Nhóm mở rộng (Kiểm thử theo thảo luận Appendix D & Mục 5):**
  1. `cs_spa_eng` (*LinCE lid_spaeng*, $N=926$): Cùng chữ Latin, tài nguyên cao, nhiều từ đồng dạng (*cognates*).
  2. `cs_msa_ea` (*LinCE lid_msaea*, $N=158$): Tiếng Ả Rập chuẩn (`arb_Arab`) – Ả Rập Ai Cập (`arz_Arab`), phương ngữ siêu gần.
  3. `cs_zho_eng` (*ASCEND test mixed*, $N=213$): Trung – Anh khác hệ chữ viết, tiếng Trung không có khoảng trắng tách từ.

### 3.2. Ba phương pháp đối chiếu
1. **Vanilla GlotLID v3 / Vanilla OpenLID:** Softmax chọn tối đa top-2 nhãn có xác suất $p > 0.30$ (theo Burchell et al., 2024).
2. **MaskLID (GlotLID v3 / OpenLID):** Thuật toán gốc ($\alpha=3, \beta=15, \lambda=2, \tau=20\text{B}, p_{\min}=0.90$), giới hạn GlotLID về 200 nhãn FLORES + `hin_Latn`, `npi_Latn` (`renormalize=True`).
3. **MultiLID (FastText One-vs-All):** Huấn luyện mô hình nhị phân độc lập `loss='ova'` trên tập cân bằng & xáo trộn ngẫu nhiên 203 nhãn đơn ngữ (FLORES-200 `dev+devtest` + LinCE `train` `hin_Latn`, `npi_Latn`), đánh giá ở ngưỡng động của Burchell et al. ($\sigma(z_c) > \max\sigma - \text{std}\sigma$) và các ngưỡng cố định ($0.5, 0.3, 0.15$).

### 3.3. Độ đo đánh giá
- **`#EM` (*Exact Match*) & `%EM`:** Số lượng và tỷ lệ câu có tập nhãn dự đoán khớp chính xác $\hat{Y}_i = Y_i$.
- **`#PM` (*Partial Match*):** Khớp ít nhất 1 nhãn vàng với CS ($|\hat{Y}_i \cap Y_i| \ge 1$) hoặc chứa nhãn đúng với đơn ngữ ($l \in \hat{Y}_i$).
- **`#FP` & `%False-CS`:** `#FP` đếm số câu ở các tập khác bị đoán nhầm thành cặp CS $X$; `%False-CS` đo tỷ lệ câu đơn ngữ bị đoán dư thành đa nhãn ($|\hat{Y}_i| \ge 2$).

---

## 4. Kết quả Thực nghiệm & Phân tích Nhân quả ("Tại sao lại khác?")

### 4.1. Trụ cột 1: Tái lập chuẩn Bảng 1 (`Paper vs. Reproduce`)

| Tập dữ liệu | #S (Paper / Repro) | GlotLID + MaskLID (#EM/#PM) | GlotLID Base (#EM/#PM) | OpenLID + MaskLID (#EM/#PM) | OpenLID Base (#EM/#PM) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CS Turkish–English** | 333 / 339 | **91/328** \| **83/336** (`24.48%`) | 4/327 \| 4/333 (`1.18%`) | 68/327 \| 62/333 (`18.29%`) | 4/326 \| 4/331 (`1.18%`) |
| **CS Basque–Spanish** | 440 / 441 | 43/430 \| 57/430 (`12.93%`) | 9/426 \| 9/427 (`2.04%`) | **47/426** \| **62/428** (`14.06%`) | 9/424 \| 9/424 (`2.04%`) |
| **CS Hindi–English** | 253 / 256 | **29/219** \| **20/220** (`7.81%`) | 5/211 \| 4/211 (`1.56%`) | - | - |
| **CS Nepali–English** | 712 / 729 | **22/444** \| **19/396** (`2.61%`) | 0/420 \| 0/377 (`0.00%`) | - | - |
| Single Basque | 357 / 353 | 354/354 \| 350/351 | 353/353 \| 351/351 | 355/355 \| 352/352 | 355/355 \| 352/352 |
| Single Spanish | 347 / 354 | 335/337 \| 333/344 | 337/340 \| 342/347 | 297/300 \| 278/303 | 287/311 \| 289/314 |
| Single Turkish | 340 / 345 | 333/337 \| 332/343 | 335/337 \| 340/342 | 329/334 \| 324/340 | 329/335 \| 334/340 |
| Single Hindi | 29 / 29 | 18/19 \| 16/18 | 17/18 \| 17/19 | - | - |
| Single Nepali | 197 / 199 | 63/75 \| 53/63 | 68/72 \| 54/66 | - | - |
| Single English | 508 / 513 | 459/490 \| 463/492 | 486/490 \| 481/488 | 428/469 \| 377/447 | 455/462 \| 411/422 |

![Hình 1: Tái lập Bảng 1](../results/figures/fig1_table1_reproduction.png)

**Giải thích:**
- Kết quả tái lập bám sát xu hướng bài báo gốc: MaskLID tăng `%EM` gấp **5–21 lần** so với Baseline Softmax trên cả 4 cặp CS, đồng thời giữ `#FP_mono = 0` trên toàn bộ 6 tập đơn ngữ.
- Độ chênh nhỏ về `#S` (1–17 câu) xuất phát từ khác biệt chi tiết chuẩn hóa dấu câu/chữ số so với script `clean-data.py` của Burchell et al.; trên cặp `BaSCo`, OpenLID + MaskLID nhỉnh hơn GlotLID + MaskLID (`14.06%` vs `12.93%`) giống hệt phát hiện của bài báo gốc.

---

### 4.2. Trụ cột 2: So sánh Đa phương pháp — Tại sao `MaskLID` khác `Vanilla` và `MultiLID`?

#### (a) MaskLID vs. Vanilla Softmax: Bằng chứng định lượng về *Language-Family Crowding*

| Tập dữ liệu CS | #S | Thứ hạng trung vị $L_2$ (Vòng 1) | Ngôn ngữ họ hàng chèn lấn Top-5 Vòng 1 | $P(L_2)$ TB Vòng 1 | $P(L_2)$ TB Vòng 2 | Tỷ lệ $L_2$ lên Top-1 Vòng 2 |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| `cs_tur_eng` | 339 | **12** | `azj_Latn` (280), `crh_Latn` (278), `tuk_Latn` (256) | 1.15% | **30.80%** *(26.8×)* | 34.22% |
| `cs_eus_spa` | 441 | **17** | `epo_Latn` (175), `srd_Latn` (112), `pol_Latn` (98) | 2.10% | **30.93%** *(14.7×)* | 23.13% |
| `cs_hin_eng` | 256 | **13** | `ekk_Latn` (76), `wol_Latn` (75), `swh_Latn` (60) | 2.90% | **12.00%** *(4.1×)* | 14.45% |
| `cs_npi_eng` | 729 | **13** | `hin_Latn` (381), `wol_Latn` (269), `ekk_Latn` (242) | 3.69% | **7.11%** *(1.9×)* | 8.23% |
| `cs_spa_eng` | 926 | **14** | `ayr_Latn` (362), `pap_Latn` (258), `por_Latn` (232) | 2.56% | **13.22%** *(5.2×)* | 15.33% |
| `cs_msa_ea` | 158 | **3** | `ary_Arab` (119), `ars_Arab` (119), `aeb_Arab` (100) | 9.22% | **43.91%** *(4.8×)* | 50.63% |
| `cs_zho_eng` | 213 | **8** | `yue_Hani` (133), `jpn_Jpan` (117), `kor_Hang` (71) | 2.46% | **33.83%** *(13.8×)* | 9.39% |

![Hình 2: Dịch chuyển thứ hạng và xác suất L2](../results/figures/fig2_l2_rank_prob_shift.png)

*Giải thích cơ chế:* Khi `Vanilla GlotLID` gặp câu `TR–EN`, `tur_Latn` cùng các ngôn ngữ họ Turkic (`azj_Latn`, `crh_Latn`, `tuk_Latn`) chiếm hết các thứ hạng đầu, đẩy `eng_Latn` xuống **hạng trung vị 12** với xác suất trung bình chỉ **1.15%** — hoàn toàn không thể vượt ngưỡng `30%`. Khi MaskLID che các từ top-$\alpha$ của `tur_Latn`, xác suất trung bình của $L_2$ nhảy vọt **26.8 lần** lên **30.80%**.

#### (b) MaskLID vs. MultiLID (One-vs-All): Đánh đổi giữa *Độc lập Sigmoid* và *Che lặp Softmax*

![Hình 3: Đánh đổi %EM và %False-CS](../results/figures/fig3_method_tradeoff_multilid.png)

- **Tại sao MultiLID OVA dễ báo động giả trên câu đơn ngữ?** Do mỗi nhãn dùng hàm Sigmoid độc lập (không có ràng buộc $\sum P = 1$), nhiều ngôn ngữ gần nhau có thể cùng vượt ngưỡng: trên 6 tập đơn ngữ, tổng xác suất $\sum_{c=1}^{203} \sigma(z_c)$ của MultiLID lên tới **1.16** (`mono_eus`), **1.28** (`mono_spa`), **2.31** (`mono_eng`), khiến `%False-CS` đạt **8.6%** (ngưỡng động), **16.2%** ($p>0.5$) và **22.8%** ($p>0.3$). Ngược lại, `MaskLID (GlotLID)` chỉ có **4.4% False-CS** nhờ bước kiểm tra độ dài $\tau = 20$ byte và ngưỡng $p_{\min} = 0.90$.
- **Tại sao MultiLID (khi huấn luyện thuần đơn ngữ) lại đạt ~0% EM trên câu CS?** Trên câu CS chứa n-gram xung đột của 2 ngôn ngữ, tổng xác suất Sigmoid bị kéo tụt mạnh (chỉ còn **0.302** trên `cs_tur_eng`, **0.641** trên `cs_eus_spa`) khiến cả 2 nhãn đều khó đồng thời vượt ngưỡng, chứng minh MultiLID *bắt buộc* phải tốn chi phí tạo/huấn luyện thêm trên dữ liệu CS tổng hợp, trong khi MaskLID đạt **10.14%–15.90% EM gộp** hoàn toàn *zero-shot*.
- **Tốc độ xử lý CPU:** `MultiLID` (`0.36 ms/câu`) và `Vanilla` (`1.20 ms/câu`) nhanh nhất; `MaskLID` mất `12.56 ms/câu` (~80 câu/giây trên 1 luồng CPU) — vẫn cực nhẹ để khai thác dữ liệu web quy mô lớn.

#### (c) Phân tầng theo độ dài thực của $L_2$ (Byte)

![Hình 4: Hiệu năng theo độ dài L2](../results/figures/fig4_l2_byte_length_strata.png)

Trên toàn bộ 2.621 câu CS có gán nhãn từ:
- **Nhóm Ngắn ($L_2 \le 20$ Byte, $N=1.821$):** MaskLID chỉ đạt **`2.36% EM`** (`43/1821`) vì ngưỡng dừng $\tau=20\text{B}$ chủ động ngắt để tránh đoán nhầm 1 từ vay mượn đơn lẻ thành đa ngữ.
- **Nhóm Trung bình ($21\text{--}40$ Byte, $N=603$):** MaskLID tăng vọt gấp 10 lần lên **`24.38% EM`** (`147/603`).
- **Nhóm Dài ($> 40$ Byte, $N=197$):** MaskLID đạt **`43.15% EM`** (`85/197`), gấp gần **8 lần** Vanilla (`5.58%`).

---

### 4.3. Trụ cột 3: Kiểm thử Mở rộng trên 3 Tập Dữ liệu Mới — Giải thích "Tại sao khác?"

| Bộ dữ liệu | Đặc trưng ngôn ngữ | Vanilla %EM | MaskLID %EM | % Từ bị che Vòng 1 | % Từ $L_2$ bị che nhầm Vòng 1 | Nguyên nhân lỗi chi phối |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `TR–EN` (Chuẩn đối chiếu) | Latin + Dấu phụ Thổ | 1.18% | **24.48%** | 47.55% | 7.86% | Retry thấp/ngắn (42.77%) |
| `LinCE ES–EN` | Latin + Đồng dạng (*Cognates*) | 1.73% | **10.48%** | 25.30% | 3.20% | **Lặp lại $L_1$ Vòng 2 (48.06%)** |
| `LinCE MSA–EA` | Ả Rập + Phương ngữ gần | 3.80% | **27.85%** | 44.13% | **38.55%** | **Che nhầm $L_2$ + Retry (55.06%)** |
| `ASCEND ZH–EN` | Hán tự + Latin dính chữ | 0.47% | **5.63%** | **73.93%** | 3.48% | **Dừng sớm vì $\tau \le 20\text{B}$ (72.30%)** |

![Hình 5: Kiểm thử mở rộng trên 3 bộ dữ liệu mới](../results/figures/fig5_cross_dataset_stress_test.png)

1. **Tại sao `LinCE ES–EN` chỉ đạt `10.48%` dù tài nguyên rất cao?**
   Khi gặp câu trộn Anh–Tây Ban Nha, các ngôn ngữ nhóm Rôman/pha trộn như `ayr_Latn` (362 lần), `pap_Latn` (258 lần), `por_Latn` (232 lần) chen vào Top-3 của từng từ chung khiến nhiều từ của $L_1$ không lọt vào top-$\alpha=3$. Hệ quả là chỉ **25.30%** số từ bị che ở Vòng 1, làm $L_1$ tiếp tục thắng ở Vòng 2 (**48.06%** trường hợp lặp lại cùng nhãn $L_1$).
2. **Tại sao `LinCE MSA–EA` đạt `27.85%` (GlotLID) / `32.28%` (OpenLID) nhưng có tỷ lệ che nhầm $L_2$ cao kỷ lục (`38.55%`)?**
   Do tiếng Ả Rập chuẩn (`arb_Arab`) và tiếng Ai Cập (`arz_Arab`) chia sẻ chung gốc từ 3 phụ âm và phụ tố chữ Ả Rập, bước che top-$\alpha$ của $L_1$ **vô tình xóa luôn `38.55%` từ của $L_2$** (cao gấp 5 lần các cặp Latin!). Các câu vượt qua được chỉ là những câu có từ vựng Ai Cập thuần túy, còn lại **55.06%** thất bại ở bước kiểm chứng độ tin cậy $\beta$.
3. **Tại sao `ASCEND ZH–EN` khác hệ chữ nhưng lại đạt `%EM` thấp nhất (`5.63%`)?**
   Kiểm tra dữ liệu thực tế cho thấy **100% (`213/213`)** câu hỗn hợp trong `ASCEND` có ít nhất một ranh giới **Hán tự dính liền chữ Latin không có dấu cách** (ví dụ: `"或者说它have a lot of fun"` hoặc `"我是doing"`). Vì MaskLID dùng bộ tách từ theo khoảng trắng `get_line()`, cụm Hán–Anh bị gộp thành **1 token duy nhất** mang đặc trưng chữ Hán chủ đạo $\Rightarrow$ bị che sạch ở Vòng 1 (tỷ lệ che Vòng 1 vọt lên **73.93%**), đẩy **72.30%** số câu rơi vào điều kiện dừng sớm `remained_bytes < 20B`! Đây là minh chứng thực nghiệm trực tiếp cho hạn chế *whitespace-level* mà chính tác giả đã cảnh báo ở Mục 5 bài báo gốc.

---

### 4.4. Trụ cột 4: Ablation Study siêu tham số $(\tau, \alpha)$

![Hình 6: Ablation tau và alpha](../results/figures/fig6_ablation_tau_alpha.png)

Tại $\alpha=3$:
- Hạ $\tau$ từ `20` $\rightarrow$ `10` byte giúp `%EM` gộp trên 4 tập CS tăng từ `10.14%` lên `15.24%`, nhưng cái giá phải trả là `%False-CS` trên `Single English` tăng gấp đôi (**`5.85%` $\rightarrow$ `12.28%`**).
- Tăng $\tau$ lên `25` byte giúp bảo vệ `Single English` tốt hơn (`%False-CS` giảm còn `3.12%`), nhưng `%EM` CS rớt xuống còn `7.59%`.
- Tăng $\alpha$ lên `5` hoặc `10` khi $\tau=5\text{B}$ làm `%False-CS` bùng nổ lên **24.37% – 37.04%** do che quá mạnh làm sót lại vài từ tiếng Anh ngắn dễ bị nhầm sang ngôn ngữ khác. Như vậy, $(\alpha=3, \tau=20\text{B})$ thực sự là điểm cân bằng Pareto hợp lý nhất.

---

### 4.5. Phân tích Lỗi Định tính (Case Studies từ Log Nội tại)

1. **Ca thành công điển hình (`cs_tur_eng`):**
   *Câu:* `"dip not koyuyor bi de kademsizler lafın arasına but it's optional diye"`
   - *Vòng 1:* `Vanilla` & `MaskLID` Vòng 1 đoán `tur_Latn` ($P=0.9992$); `eng_Latn` bị chèn xuống **hạng 6** ($P=3.3\times 10^{-6}$) sau `crh_Latn, azj_Latn, uzn_Latn, tuk_Latn`.
   - *Che Vòng 1:* MaskLID che 4 từ Thổ đặc trưng (`koyuyor, kademsizler, lafın, arasına`), giữ lại 36 byte.
   - *Vòng 2:* `eng_Latn` vọt lên **hạng 1 ($P=0.7063$)** $\Rightarrow$ Kết luận chính xác `['eng_Latn', 'tur_Latn']`.
2. **Ca bỏ sót do ngưỡng $\tau$ (`cs_tur_eng`):**
   *Câu:* `"yarın bir status yapıp işlerin üstünden geçelim"` — phần chèn tiếng Anh chỉ gồm 1 từ ngắn (`"status"`, $\le 20$ byte) nên sau khi che các từ tiếng Thổ, phần dư bị điều kiện dừng $\tau=20\text{B}$ chặn lại, MaskLID chỉ xuất `['tur_Latn']` để tránh đoán nhầm sang ngôn ngữ nhiễu.
3. **Ca che nhầm từ đồng dạng (`cs_spa_eng`):**
   *Câu:* `"Redland Market Village de Halloween Trick-or-Treat Fin de semana de noviembre y"` — các từ chung/tên riêng bị che hoặc không tạo đủ tín hiệu tách biệt cho tiếng Anh khi câu bị nhiễu trộn, dẫn đến MaskLID chỉ giữ nhãn `['spa_Latn']`.
4. **Ca sụp đổ phương ngữ (`cs_msa_ea`):**
   *Câu:* `"كانت الفتنة نائمة فعاقب الله من أيقظها .. الطف باسكندرية وبمصر كلها يارب من الفشلة والعكاكين والمتلجلجين"` — Vòng 1 đoán `arz_Arab`, nhưng do MSA (`arb_Arab`) và Egyptian Arabic (`arz_Arab`) chia sẻ phần lớn gốc từ, bước che Vòng 1 xóa nhầm tín hiệu chuẩn và khiến Vòng 2 đoán lệch sang phương ngữ Ả Rập khác (`['ary_Arab', 'arz_Arab']`).
5. **Ca dính chữ không khoảng trắng (`cs_zho_eng` - ASCEND):**
   *Câu:* `"no我专业是那个i s m information systems management"` — cụm `"no我专业是那个i"` bị nối liền không có dấu cách, khiến bộ tách từ khoảng trắng gộp cả Hán tự và chữ Latin thành 1 token duy nhất; việc che nhầm token lai này làm sai lệch phân phối Vòng 2 (`['swe_Latn']`).
6. **Ca báo động giả của MultiLID (`mono_eus`):**
   *Câu:* `"nola dakit hau deklaratu behar dudan?"` — `MaskLID` đoán đúng đơn ngữ `['eus_Latn']`, nhưng `MultiLID` kích hoạt đồng thời 2 Sigmoid (`['eus_Latn', 'tur_Latn']`) gây lỗi False-CS trên câu đơn ngữ.

---

## 5. Kết luận

Thực nghiệm tái lập và mở rộng đã chứng minh rõ cơ chế thành công của **MaskLID**: bằng cách che các từ top-$\alpha$ của $L_1$, MaskLID phá vỡ hiện tượng *Softmax Saturation* và *Language-Family Crowding*, tăng tỷ lệ nhận diện đúng CS gấp **5–21 lần** mà không cần huấn luyện lại và giữ `#FP_mono = 0`. Đồng thời, phân tích định lượng trên `LinCE ES–EN`, `LinCE MSA–EA`, `ASCEND ZH–EN` và `MultiLID` đã chỉ rõ 3 giới hạn cốt lõi cần lưu ý khi triển khai thực tế: (1) phụ thuộc ngưỡng $\tau=20\text{B}$ đối với chuyển mã 1 từ, (2) che nhầm từ $L_2$ ở phương ngữ gần (`38.55%` trên `MSA–EA`), và (3) bộ tách từ theo khoảng trắng làm gãy câu trộn không dấu cách (`72.30%` dừng sớm trên `ASCEND`).
