# Phân tích Kết quả Thực nghiệm: `NoAug` vs `OurAug`

Tổng hợp đối chứng theo cặp trên **35 ca đánh giá** (`configs/evaluation_cases.json`), sử dụng cùng bộ đánh giá BraTS-SSA (`evaluation/metrics_SSA.py`).

## 1. Bảng tổng hợp các chỉ số chính

| Vùng | Metric | `NoAug` (Mean ± SD \| Median) | `OurAug` (Mean ± SD \| Median) | Δ Mean | Δ Median | Thắng / Hòa / Thua | Wilcoxon $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **WT** | `LesionWise_Score_Dice` | 0.8550 ± 0.2144 \| 0.9530 | 0.8581 ± 0.2234 \| 0.9488 | +0.0031 | -0.0042 | 15 / 0 / 20 | 0.4035 |
| **WT** | `LesionWise_Score_NSD @ 1.0` | 0.7676 ± 0.2049 \| 0.8296 | 0.7722 ± 0.2150 \| 0.8349 | +0.0046 | +0.0053 | 16 / 0 / 19 | 0.6002 |
| **WT** | `LesionWise_Score_NSD @ 0.5` | 0.4913 ± 0.1630 \| 0.5048 | 0.4819 ± 0.1600 \| 0.4944 | -0.0094 | -0.0104 | 11 / 0 / 24 | 0.0716 |
| **WT** | `LesionWise_Score_HD95` | 32.1066 ± 70.6279 \| 3.3166 | 35.3457 ± 84.2614 \| 3.0000 | +3.2391 | -0.3166 | 12 / 9 / 14 | 0.8390 |
| **WT** | `Legacy_Dice` | 0.9139 ± 0.1391 \| 0.9545 | 0.9184 ± 0.1637 \| 0.9488 | +0.0045 | -0.0057 | 16 / 0 / 19 | 0.7807 |
| **WT** | `Legacy_HD95` | 8.6426 ± 15.5447 \| 2.8284 | 15.5973 ± 62.6811 \| 3.0000 | +6.9548 | +0.1716 | 14 / 8 / 13 | 0.6742 |
| **TC** | `LesionWise_Score_Dice` | 0.7965 ± 0.2600 \| 0.9470 | 0.8108 ± 0.2753 \| 0.9487 | +0.0143 | +0.0017 | 17 / 1 / 17 | 0.9932 |
| **TC** | `LesionWise_Score_NSD @ 1.0` | 0.7302 ± 0.2502 \| 0.8219 | 0.7424 ± 0.2654 \| 0.8229 | +0.0121 | +0.0010 | 17 / 2 / 16 | 0.7141 |
| **TC** | `LesionWise_Score_NSD @ 0.5` | 0.4742 ± 0.2042 \| 0.5348 | 0.4783 ± 0.2025 \| 0.4920 | +0.0041 | -0.0429 | 15 / 1 / 19 | 0.8175 |
| **TC** | `LesionWise_Score_HD95` | 46.7532 ± 92.8348 \| 2.8284 | 45.3744 ± 104.5169 \| 2.8284 | -1.3789 | +0.0000 | 11 / 10 / 14 | 0.7570 |
| **TC** | `Legacy_Dice` | 0.8810 ± 0.1894 \| 0.9470 | 0.8705 ± 0.2291 \| 0.9487 | -0.0105 | +0.0017 | 18 / 1 / 16 | 0.7388 |
| **TC** | `Legacy_HD95` | 10.0105 ± 18.2738 \| 2.8284 | 17.0268 ± 63.2632 \| 2.8284 | +7.0163 | +0.0000 | 13 / 8 / 14 | 0.9425 |
| **ET** | `LesionWise_Score_Dice` | 0.7961 ± 0.2477 \| 0.9152 | 0.8107 ± 0.2609 \| 0.9120 | +0.0146 | -0.0033 | 15 / 1 / 19 | 0.8441 |
| **ET** | `LesionWise_Score_NSD @ 1.0` | 0.7923 ± 0.2459 \| 0.8872 | 0.8023 ± 0.2628 \| 0.8828 | +0.0100 | -0.0044 | 12 / 1 / 22 | 0.5553 |
| **ET** | `LesionWise_Score_NSD @ 0.5` | 0.5279 ± 0.2030 \| 0.5840 | 0.5345 ± 0.2058 \| 0.5721 | +0.0066 | -0.0119 | 15 / 1 / 19 | 0.9795 |
| **ET** | `LesionWise_Score_HD95` | 45.2161 ± 93.2675 \| 2.0000 | 42.2204 ± 101.8349 \| 2.2361 | -2.9958 | +0.2361 | 6 / 17 / 12 | 0.6165 |
| **ET** | `Legacy_Dice` | 0.8787 ± 0.1706 \| 0.9198 | 0.8644 ± 0.2194 \| 0.9137 | -0.0143 | -0.0061 | 15 / 1 / 19 | 0.7648 |
| **ET** | `Legacy_HD95` | 8.2919 ± 18.3011 \| 2.0000 | 15.2677 ± 63.4664 \| 2.2361 | +6.9758 | +0.2361 | 7 / 16 / 12 | 0.6874 |
| **AVG** | `LesionWise_Score_Dice` | 0.8159 ± 0.2036 \| 0.9201 | 0.8265 ± 0.2183 \| 0.9229 | +0.0106 | +0.0028 | 17 / 0 / 18 | 0.8314 |
| **AVG** | `LesionWise_Score_NSD @ 1.0` | 0.7634 ± 0.1960 \| 0.8319 | 0.7723 ± 0.2175 \| 0.8506 | +0.0089 | +0.0187 | 17 / 0 / 18 | 0.9608 |
| **AVG** | `LesionWise_Score_NSD @ 0.5` | 0.4978 ± 0.1626 \| 0.5448 | 0.4982 ± 0.1667 \| 0.5216 | +0.0004 | -0.0232 | 15 / 0 / 20 | 0.6348 |
| **AVG** | `LesionWise_Score_HD95` | 41.3587 ± 72.8851 \| 3.4450 | 40.9802 ± 85.7659 \| 3.0625 | -0.3785 | -0.3825 | 17 / 5 / 13 | 0.5577 |
| **AVG** | `Legacy_Dice` | 0.8912 ± 0.1400 \| 0.9320 | 0.8844 ± 0.1884 \| 0.9315 | -0.0068 | -0.0005 | 17 / 0 / 18 | 0.8059 |
| **AVG** | `Legacy_HD95` | 8.9817 ± 16.1123 \| 2.7475 | 15.9639 ± 62.8216 \| 3.0625 | +6.9823 | +0.3150 | 16 / 5 / 14 | 0.7499 |

## 2. Thống kê TP / FP / FN cấp độ tổn thương (Lesion-wise)

| Vùng | `NoAug` TP / FP / FN | `OurAug` TP / FP / FN |
| :--- | :---: | :---: |
| **WT** | 35 / 4 / 2 | 35 / 3 / 2 |
| **TC** | 35 / 5 / 4 | 34 / 3 / 5 |
| **ET** | 35 / 6 / 3 | 34 / 3 / 4 |

## 3. Thời gian chạy & Bộ nhớ GPU (`timings`)

| Cấu hình | Số ca | Inference Mean (s) | Inference Median (s) | Peak Allocated Max (GiB) | Peak Reserved Max (GiB) | Eval Mean (s) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `NoAug` | 35 | 4.34 | 4.67 | 2.128 | 2.713 | 50.30 |
| `OurAug` | 35 | 4.67 | 4.71 | 2.894 | 3.365 | 49.96 |

## 4. Điểm nhấn phân tích từng ca

- **Triệt tiêu ổ dương tính giả (FP):** Tổng số FP giảm ở cả 3 vùng (WT: `4 → 3`, TC: `5 → 3`, ET: `6 → 3`), tạo cải thiện rõ rệt về `LesionWise_Score_Dice` và `HD95` trên các ca `BraTS-SSA-00171-000`, `BraTS-SSA-00180-000`, `BraTS-SSA-00139-000` và `BraTS-SSA-00210-000`.
- **Ca ngoại lai thể tích nhỏ (`BraTS-SSA-00227-000`):** Khối u có thể tích nhỏ (`WT=3942`, `TC=1049`, `ET=664` voxel); `NoAug` phát hiện một phần trong khi `OurAug` bỏ sót (`TP=0, FN=1`), bị phạt `HD95=374.0` mm ở cả 3 vùng và giải thích phần giảm nhẹ của `Legacy_Dice` trung bình.
- **Lưu ý cột `Sensitivity` trong `metrics_per_case`:** Giá trị `0.0` ở một số ca đa thành phần (như `BraTS-SSA-00130-000` WT) xuất phát từ đặc thù hàm `get_sensitivity_and_specificity` của mã nguồn `metrics_SSA.py` gốc, không nên dùng cột này trong báo cáo.
