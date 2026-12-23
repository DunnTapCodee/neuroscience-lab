# Phân tích Kết quả Thực nghiệm: Baseline (`MedNeXt-M K3 NoAug`) vs Full Model (`AG-MedNeXt-M K3 + OurAug`)

Tổng hợp tự động và đối chứng theo cặp trên **35 ca đánh giá** (`configs/evaluation_cases.json`), sinh trực tiếp từ dữ liệu thô chính thức trong `results/noaug_vs_ouraug/noaug/` (**Baseline**: `MedNeXt-M K3 NoAug` — `17,549,125` tham số inference / `17,552,981` tham số kèm Deep Supervision, tắt random augmentation; dùng `metrics_per_case.csv`, `metrics_summary.csv`, `timings.csv`) và `results/noaug_vs_ouraug/ouraug/` (**Full Model**: `AG-MedNeXt-M K3 + OurAug` — `17,636,889` tham số inference / `17,640,745` tham số kèm DS, bổ sung `+87,764` tham số = `+0.500%` từ 4 cổng Attention Gate `ag_0..ag_3` trên skip connections + 5 phép online augmentation; dùng `metrics_per_case.csv`, `metrics_summary.csv`, `timings_full.csv`) bằng bộ đánh giá BraTS-SSA (`evaluation/metrics_SSA.py`).

> Lưu ý: Khóa kỹ thuật trong các bảng CSV giữ nguyên là `NoAug` (Baseline: `MedNeXt-M K3 NoAug`) và `OurAug` (Full Model: `AG-MedNeXt-M K3 + OurAug`) để bảo toàn tính tương thích và kiểm tra đồng bộ 1-1 với dữ liệu thô gốc.

## 1. Bảng tổng hợp các chỉ số chính

| Vùng | Metric | `NoAug` (Mean ± SD \| Median [Q1–Q3]) | `OurAug` (Mean ± SD \| Median [Q1–Q3]) | Δ Mean [95% CI] | Δ Median | Thắng / Hòa / Thua | Sign $p$ | Wilcoxon $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **WT** | `LesionWise_Score_Dice` | 0.8550 ± 0.2144 \| 0.9530 [0.902–0.966] | 0.8581 ± 0.2234 \| 0.9488 [0.931–0.970] | +0.0031 [-0.037, +0.050] | -0.0042 | 15 / 0 / 20 | 0.4996 | 0.4035 |
| **WT** | `LesionWise_Score_NSD @ 1.0` | 0.7676 ± 0.2049 \| 0.8296 [0.744–0.917] | 0.7722 ± 0.2150 \| 0.8349 [0.780–0.911] | +0.0046 [-0.028, +0.045] | +0.0053 | 16 / 0 / 19 | 0.7359 | 0.6002 |
| **WT** | `LesionWise_Score_NSD @ 0.5` | 0.4913 ± 0.1630 \| 0.5048 [0.430–0.616] | 0.4819 ± 0.1600 \| 0.4944 [0.424–0.601] | -0.0094 [-0.031, +0.016] | -0.0104 | 11 / 0 / 24 | 0.0410 | 0.0716 |
| **WT** | `LesionWise_Score_HD95` | 32.1066 ± 70.6279 \| 3.3166 [2.000–6.451] | 35.3457 ± 84.2614 \| 3.0000 [1.866–6.606] | +3.2391 [-24.190, +31.240] | -0.3166 | 12 / 9 / 14 | 0.8450 | 0.8390 |
| **WT** | `Legacy_Dice` | 0.9139 ± 0.1391 \| 0.9545 [0.938–0.967] | 0.9184 ± 0.1637 \| 0.9488 [0.940–0.970] | +0.0045 [-0.016, +0.027] | -0.0057 | 16 / 0 / 19 | 0.7359 | 0.7807 |
| **WT** | `Legacy_HD95` | 8.6426 ± 15.5447 \| 2.8284 [2.000–5.465] | 15.5973 ± 62.6811 \| 3.0000 [1.866–5.739] | +6.9548 [-7.566, +30.176] | +0.1716 | 14 / 8 / 13 | 1.0000 | 0.6742 |
| **TC** | `LesionWise_Score_Dice` | 0.7965 ± 0.2600 \| 0.9470 [0.713–0.958] | 0.8108 ± 0.2753 \| 0.9487 [0.837–0.962] | +0.0143 [-0.028, +0.060] | +0.0017 | 17 / 1 / 17 | 1.0000 | 0.9932 |
| **TC** | `LesionWise_Score_NSD @ 1.0` | 0.7302 ± 0.2502 \| 0.8219 [0.606–0.921] | 0.7424 ± 0.2654 \| 0.8229 [0.693–0.919] | +0.0121 [-0.034, +0.057] | +0.0010 | 17 / 2 / 16 | 1.0000 | 0.7141 |
| **TC** | `LesionWise_Score_NSD @ 0.5` | 0.4742 ± 0.2042 \| 0.5348 [0.340–0.622] | 0.4783 ± 0.2025 \| 0.4920 [0.392–0.610] | +0.0041 [-0.026, +0.035] | -0.0429 | 15 / 1 / 19 | 0.6076 | 0.8175 |
| **TC** | `LesionWise_Score_HD95` | 46.7532 ± 92.8348 \| 2.8284 [1.414–10.518] | 45.3744 ± 104.5169 \| 2.8284 [1.414–8.649] | -1.3789 [-24.781, +26.089] | +0.0000 | 11 / 10 / 14 | 0.6900 | 0.7570 |
| **TC** | `Legacy_Dice` | 0.8810 ± 0.1894 \| 0.9470 [0.886–0.958] | 0.8705 ± 0.2291 \| 0.9487 [0.890–0.962] | -0.0105 [-0.036, +0.005] | +0.0017 | 18 / 1 / 16 | 0.8642 | 0.7388 |
| **TC** | `Legacy_HD95` | 10.0105 ± 18.2738 \| 2.8284 [1.414–7.176] | 17.0268 ± 63.2632 \| 2.8284 [1.414–5.098] | +7.0163 [-7.535, +30.118] | +0.0000 | 13 / 8 / 14 | 1.0000 | 0.9425 |
| **ET** | `LesionWise_Score_Dice` | 0.7961 ± 0.2477 \| 0.9152 [0.841–0.940] | 0.8107 ± 0.2609 \| 0.9120 [0.863–0.941] | +0.0146 [-0.045, +0.074] | -0.0033 | 15 / 1 / 19 | 0.6076 | 0.8441 |
| **ET** | `LesionWise_Score_NSD @ 1.0` | 0.7923 ± 0.2459 \| 0.8872 [0.754–0.952] | 0.8023 ± 0.2628 \| 0.8828 [0.840–0.957] | +0.0100 [-0.052, +0.069] | -0.0044 | 12 / 1 / 22 | 0.1214 | 0.5553 |
| **ET** | `LesionWise_Score_NSD @ 0.5` | 0.5279 ± 0.2030 \| 0.5840 [0.387–0.648] | 0.5345 ± 0.2058 \| 0.5721 [0.454–0.687] | +0.0066 [-0.030, +0.044] | -0.0119 | 15 / 1 / 19 | 0.6076 | 0.9795 |
| **ET** | `LesionWise_Score_HD95` | 45.2161 ± 93.2675 \| 2.0000 [1.000–4.039] | 42.2204 ± 101.8349 \| 2.2361 [1.000–3.239] | -2.9958 [-30.414, +26.948] | +0.2361 | 6 / 17 / 12 | 0.2379 | 0.6165 |
| **ET** | `Legacy_Dice` | 0.8787 ± 0.1706 \| 0.9198 [0.886–0.941] | 0.8644 ± 0.2194 \| 0.9137 [0.875–0.941] | -0.0143 [-0.048, +0.006] | -0.0061 | 15 / 1 / 19 | 0.6076 | 0.7648 |
| **ET** | `Legacy_HD95` | 8.2919 ± 18.3011 \| 2.0000 [1.000–3.384] | 15.2677 ± 63.4664 \| 2.2361 [1.000–3.162] | +6.9758 [-7.586, +30.210] | +0.2361 | 7 / 16 / 12 | 0.3593 | 0.6874 |
| **AVG** | `LesionWise_Score_Dice` | 0.8159 ± 0.2036 \| 0.9201 [0.775–0.947] | 0.8265 ± 0.2183 \| 0.9229 [0.802–0.952] | +0.0106 [-0.031, +0.056] | +0.0028 | 17 / 0 / 18 | 1.0000 | 0.8314 |
| **AVG** | `LesionWise_Score_NSD @ 1.0` | 0.7634 ± 0.1960 \| 0.8319 [0.650–0.918] | 0.7723 ± 0.2175 \| 0.8506 [0.751–0.902] | +0.0089 [-0.035, +0.052] | +0.0187 | 17 / 0 / 18 | 1.0000 | 0.9608 |
| **AVG** | `LesionWise_Score_NSD @ 0.5` | 0.4978 ± 0.1626 \| 0.5448 [0.421–0.621] | 0.4982 ± 0.1667 \| 0.5216 [0.426–0.613] | +0.0004 [-0.027, +0.028] | -0.0232 | 15 / 0 / 20 | 0.4996 | 0.6348 |
| **AVG** | `LesionWise_Score_HD95` | 41.3587 ± 72.8851 \| 3.4450 [1.524–63.505] | 40.9802 ± 85.7659 \| 3.0625 [1.874–19.674] | -0.3785 [-24.058, +26.811] | -0.3825 | 17 / 5 / 13 | 0.5847 | 0.5577 |
| **AVG** | `Legacy_Dice` | 0.8912 ± 0.1400 \| 0.9320 [0.896–0.949] | 0.8844 ± 0.1884 \| 0.9315 [0.902–0.953] | -0.0068 [-0.032, +0.010] | -0.0005 | 17 / 0 / 18 | 1.0000 | 0.8059 |
| **AVG** | `Legacy_HD95` | 8.9817 ± 16.1123 \| 2.7475 [1.524–6.658] | 15.9639 ± 62.8216 \| 3.0625 [1.874–5.240] | +6.9823 [-7.379, +30.238] | +0.3150 | 16 / 5 / 14 | 0.8555 | 0.7499 |

## 2. Thống kê TP / FP / FN cấp độ tổn thương (Lesion-wise)

| Vùng | `NoAug` TP / FP / FN | `NoAug` P / R / F1 | `OurAug` TP / FP / FN | `OurAug` P / R / F1 |
| :--- | :---: | :---: | :---: | :---: |
| **WT** | 35 / 4 / 2 | 0.897 / 0.946 / 0.921 | 35 / 3 / 2 | 0.921 / 0.946 / 0.933 |
| **TC** | 35 / 5 / 4 | 0.875 / 0.897 / 0.886 | 34 / 3 / 5 | 0.919 / 0.872 / 0.895 |
| **ET** | 35 / 6 / 3 | 0.854 / 0.921 / 0.886 | 34 / 3 / 4 | 0.919 / 0.895 / 0.907 |
| **TOTAL** | 105 / 15 / 9 | 0.875 / 0.921 / 0.897 | 103 / 9 / 11 | 0.920 / 0.904 / 0.912 |

- Tổng số ổ dương tính giả (`Num_FP`) trên toàn bộ 3 vùng giảm từ **15 → 9** (**-40.0%**), trong khi `Num_FN` thay đổi **9 → 11** (cũng do ca u thể tích nhỏ `BraTS-SSA-00227-000`).

## 3. Phân tích độ nhạy ngoại lai (`full` vs loại `BraTS-SSA-00227-000`)

| Tập dữ liệu | Metric (AVG) | `NoAug` Mean (Med) | `OurAug` Mean (Med) | Δ Mean | Δ Median | Wilcoxon $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `full_n35` | `LesionWise_Score_Dice` | 0.8159 (0.9201) | 0.8265 (0.9229) | +0.0106 | +0.0028 | 0.8314 |
| `full_n35` | `LesionWise_Score_NSD @ 1.0` | 0.7634 (0.8319) | 0.7723 (0.8506) | +0.0089 | +0.0187 | 0.9608 |
| `full_n35` | `LesionWise_Score_NSD @ 0.5` | 0.4978 (0.5448) | 0.4982 (0.5216) | +0.0004 | -0.0232 | 0.6348 |
| `full_n35` | `LesionWise_Score_HD95` | 41.3587 (3.4450) | 40.9802 (3.0625) | -0.3785 | -0.3825 | 0.5577 |
| `full_n35` | `Legacy_Dice` | 0.8912 (0.9320) | 0.8844 (0.9315) | -0.0068 | -0.0005 | 0.8059 |
| `full_n35` | `Legacy_HD95` | 8.9817 (2.7475) | 15.9639 (3.0625) | +6.9823 | +0.3150 | 0.7499 |
| `excl_BraTS-SSA-00227-000_n34` | `LesionWise_Score_Dice` | 0.8284 (0.9220) | 0.8509 (0.9236) | +0.0225 | +0.0017 | 0.6140 |
| `excl_BraTS-SSA-00227-000_n34` | `LesionWise_Score_NSD @ 1.0` | 0.7710 (0.8408) | 0.7950 (0.8541) | +0.0240 | +0.0133 | 0.7260 |
| `excl_BraTS-SSA-00227-000_n34` | `LesionWise_Score_NSD @ 0.5` | 0.5058 (0.5448) | 0.5129 (0.5218) | +0.0070 | -0.0230 | 0.8308 |
| `excl_BraTS-SSA-00227-000_n34` | `LesionWise_Score_HD95` | 42.3845 (3.0305) | 31.1855 (2.8457) | -11.1991 | -0.1848 | 0.3469 |
| `excl_BraTS-SSA-00227-000_n34` | `Legacy_Dice` | 0.9059 (0.9353) | 0.9104 (0.9344) | +0.0046 | -0.0009 | 0.5785 |
| `excl_BraTS-SSA-00227-000_n34` | `Legacy_HD95` | 9.0553 (2.6817) | 5.4335 (2.8457) | -3.6218 | +0.1639 | 0.5096 |

## 4. Phân tầng hiệu năng theo thể tích khối u WT (Tertiles)

| Nhóm thể tích | Số ca | Khoảng thể tích WT (voxel) | `NoAug` AVG LW Dice Mean (Med) | `OurAug` AVG LW Dice Mean (Med) | Δ Mean |
| :--- | :-: | :---: | :---: | :---: | :---: |
| **Small** | 12 | 2,664 – 117,161 | 0.7825 (0.8859) | 0.8064 (0.8831) | +0.0239 |
| **Medium** | 11 | 123,174 – 200,183 | 0.7877 (0.9398) | 0.8010 (0.9413) | +0.0133 |
| **Large** | 12 | 205,522 – 408,500 | 0.8752 (0.9220) | 0.8702 (0.9242) | -0.0050 |

## 5. Top 5 ca cải thiện mạnh nhất và suy giảm mạnh nhất (`AVG LesionWise_Score_Dice`)

### Top 5 ca cải thiện mạnh nhất

| Ca bệnh | WT Volume | `NoAug` → `OurAug` LW Dice | Δ LW Dice | LW HD95 (mm) | FP `NoAug`→`OurAug` | FN `NoAug`→`OurAug` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BraTS-SSA-00171-000` | 70,011 | 0.4199 → 0.9461 | **+0.5262** | 208.8 → 2.6 | 4 → 0 | 0 → 0 |
| `BraTS-SSA-00180-000` | 38,216 | 0.4557 → 0.7540 | **+0.2983** | 188.4 → 65.1 | 3 → 1 | 0 → 0 |
| `BraTS-SSA-00139-000` | 147,400 | 0.6725 → 0.8214 | **+0.1489** | 69.9 → 8.4 | 1 → 0 | 0 → 0 |
| `BraTS-SSA-00210-000` | 219,386 | 0.5188 → 0.6369 | **+0.1180** | 103.6 → 31.0 | 2 → 0 | 0 → 0 |
| `BraTS-SSA-00137-000` | 117,161 | 0.8222 → 0.8687 | **+0.0464** | 62.5 → 3.5 | 0 → 0 | 1 → 0 |

### Top 5 ca suy giảm mạnh nhất

| Ca bệnh | WT Volume | `NoAug` → `OurAug` LW Dice | Δ LW Dice | LW HD95 (mm) | FP `NoAug`→`OurAug` | FN `NoAug`→`OurAug` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BraTS-SSA-00227-000` | 3,942 | 0.3921 → 0.0000 | **-0.3921** | 6.5 → 374.0 | 0 → 0 | 0 → 3 |
| `BraTS-SSA-00206-000` | 312,634 | 0.7644 → 0.5646 | **-0.1998** | 66.5 → 149.2 | 0 → 2 | 1 → 1 |
| `BraTS-SSA-00157-000` | 67,157 | 0.8572 → 0.7235 | **-0.1337** | 9.1 → 70.3 | 0 → 1 | 0 → 0 |
| `BraTS-SSA-00129-000` | 2,664 | 0.9045 → 0.8596 | **-0.0449** | 1.1 → 1.9 | 0 → 0 | 0 → 0 |
| `BraTS-SSA-00155-000` | 44,707 | 0.9313 → 0.9096 | **-0.0217** | 1.5 → 2.0 | 0 → 0 | 0 → 0 |

## 6. Thời gian suy luận & Bộ nhớ GPU (`timings.csv` vs `timings_full.csv`)

| Tập | Cấu hình | $n$ | Inference Mean ± SD (s) | Inference Median (s) | Peak Alloc Max (GiB) | Peak Res Max (GiB) | Eval Mean (s) |
| :--- | :--- | :-: | :---: | :---: | :---: | :---: | :---: |
| All 35 | `NoAug` | 35 | 4.34 ± 0.71 | 4.67 | 2.128 | 2.713 | 50.30 |
| All 35 | `OurAug` | 35 | 4.69 ± 1.94 | 4.73 | 2.894 | 3.365 | 49.96 |
| Excl. warmup (`BraTS-SSA-00125-000`) | `NoAug` | 34 | 4.32 ± 0.71 | 4.67 | 2.128 | 2.713 | 50.28 |
| Excl. warmup (`BraTS-SSA-00125-000`) | `OurAug` | 34 | 4.38 ± 0.71 | 4.73 | 2.127 | 3.010 | 49.90 |

## 7. Ghi chú phương pháp luận & Hình ảnh minh họa

- **Cột `Sensitivity` trong `metrics_per_case.csv`:** Phát hiện **7** dòng có `Sensitivity = 0.0` dù `Legacy_Dice > 0` (`NoAug:BraTS-SSA-00130-000:WT`, `NoAug:BraTS-SSA-00143-000:ET`, `NoAug:BraTS-SSA-00180-000:WT`, `NoAug:BraTS-SSA-00227-000:WT`, `OurAug:BraTS-SSA-00130-000:WT`, `OurAug:BraTS-SSA-00143-000:ET`, `OurAug:BraTS-SSA-00206-000:ET`). Đây là lỗi đã biết từ hàm `get_sensitivity_and_specificity` của mã nguồn `evaluation/metrics_SSA.py` gốc (so sánh float/int), không nên dùng cột này trong báo cáo.
- **Cấu hình đối chứng:** `NoAug` là **Baseline (`MedNeXt-M K3 NoAug`)**, còn `OurAug` là **Full Model (`AG-MedNeXt-M K3 + OurAug`)** tích hợp đồng thời kiến trúc 4 cổng Attention Gate (`ag_0..ag_3` trên skip connections `32/64/128/256`, `reduction=2`, `+87,764` tham số = `+0.500%`, `+1.7175 GMACs`/patch `96³`) và bộ 5 phép online patch augmentation (`augmentation/our_augmentation.py`). Thời gian suy luận tăng nhẹ tương ứng (`+0.5%`–`+1.5%`, median `4.67 s → 4.73 s/ca` từ `timings_full.csv`), trong khi VRAM steady-state giữ tương đương (`~2.11 GiB`).
- **Ý nghĩa thống kê:** Với cỡ mẫu $n = 35$ và phương sai lớn do các ca tổn thương nhỏ/đa ổ, kiểm định Wilcoxon signed-rank và khoảng tin cậy bootstrap 95% trên `Δ Mean` đều chưa đạt mức ý nghĩa $p < 0.05$ trên các thước đo chính (bằng chứng cải thiện mang tính xu hướng thực nghiệm ở Lesion-wise Dice/NSD và giảm mạnh FP `15 → 9`).
- **Bộ 6 biểu đồ đối chứng trực quan (300 DPI):**
  1. [`fig1_metrics_overview.png`](figures/fig1_metrics_overview.png) — Tổng quan các chỉ số chính (`WT`, `TC`, `ET`, `AVG`).
  2. [`fig2_distributions_boxplot.png`](figures/fig2_distributions_boxplot.png) — Phân bố điểm số từng ca ($n = 35$).
  3. [`fig3_per_case_paired_delta.png`](figures/fig3_per_case_paired_delta.png) — Chênh lệch từng ca (`OurAug − NoAug`) và Win/Tie/Loss.
  4. [`fig4_lesion_fp_fn_and_volume.png`](figures/fig4_lesion_fp_fn_and_volume.png) — Thống kê FP/FN cấp độ tổn thương và phân tầng theo thể tích WT.
  5. [`fig5_outlier_sensitivity.png`](figures/fig5_outlier_sensitivity.png) — Phân tích độ nhạy ngoại lai ($n = 35$ vs loại `BraTS-SSA-00227-000` $n = 34$).
  6. [`fig6_runtime_and_vram.png`](figures/fig6_runtime_and_vram.png) — Thời gian suy luận và bộ nhớ VRAM GPU trên 35 ca.
