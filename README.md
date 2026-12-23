# BraTS-SSA 3D Glioma Segmentation — MedNeXt-M & Smooth Label-Masked Augmentation

- **Học phần:** INT 3421 55 — Khoa học thần kinh (Mini-project / Dự án cuối kỳ)
- **Đơn vị:** Trường Đại học Công nghệ — ĐHQGHN (UET - VNU)
- **Giảng viên:** TS. Nguyễn Thế Hoàng Anh
- **Repository:** https://github.com/DunnTapCodee/neuroscience-lab

Đồ án môn **Khoa học thần kinh** về bài toán **phân đoạn u não glioma trên ảnh MRI đa chuỗi dưới dạng thể tích 3D** theo thiết lập **BraTS-SSA (Sub-Saharan Africa)**:
- **Đầu vào mô hình:** Tensor 3D 4 kênh đồng không gian giải phẫu (`t1n`, `t1c`, `t2f`, `t2w`).
- **Đầu ra mô hình:** Logits / mặt nạ phân đoạn theo từng voxel với 4 nhãn (`0`: nền, `1`: lõi hoại tử/không ngấm thuốc `NETC`, `2`: vùng phù nề `ED`, `3`: vùng u ngấm thuốc `ET`), tổng hợp thành 3 vùng đánh giá BraTS: **WT** (`{1,2,3}`), **TC** (`{1,3}`), **ET** (`{3}`).
- **Kiến trúc & cấu hình đối chứng:** Trên khung **nnU-Net v2.6.0** (`3d_fullres`, patch `96×96×96`), đối chứng giữa **Baseline (`NoAug`)** sử dụng **MedNeXt-M (`kernel_size=3`, không augmentation ngẫu nhiên)** và **Full Model (`OurAug`)** tích hợp đồng thời hai cải tiến: kiến trúc **AG-MedNeXt-M (`kernel_size=3`, bổ sung 4 Attention Gates trên skip connections, `+87,764` tham số)** và bộ **5 phép Data Augmentation trực tuyến (`OurAug`)** do nhóm thiết kế.

---

## 1. Cấu trúc thư mục dự án

```text
BraTS_MedNeXt/
├── augmentation/
│   ├── brats_transform_augmentations.py   # Bản gốc SPARK (cắt cứng torch.where; giữ nguyên hash)
│   ├── run.py                             # CLI cho augmentation gốc SPARK
│   └── our_augmentation.py                # [MỚI] 5 phép online patch augmentation của nhóm
├── trainers/
│   ├── nnUNetTrainer_MedNext.py           # Trainer gốc SPARK (giữ nguyên hash)
│   ├── nnUNetTrainer_MedNext_Study.py     # Adapter kế thừa nnU-Net v2.6.0 hỗ trợ deep supervision
│   ├── nnUNetTrainer_MedNext_NoAug.py     # [MỚI] Nhánh đối chứng NoAug (tắt mọi random aug)
│   ├── nnUNetTrainer_MedNext_OurAug.py    # [MỚI] Nhánh đề xuất OurAug (chèn OurAugPatchTransform)
│   ├── nnUNetTrainer_AGMedNext_NoAug.py   # [MỞ RỘNG] Biến thể AG-MedNeXt không aug
│   ├── nnUNetTrainer_AGMedNext_OurAug.py  # [MỞ RỘNG] Biến thể AG-MedNeXt kèm OurAug
│   └── reference/                         # Tham chiếu chuẩn nnUNetTrainer v2.6.0
├── models/nnunet_mednext/                 # Kiến trúc MedNeXtV1 (giữ nguyên hash) + AGMedNeXtV1.py, attention_gate.py
├── configs/
│   ├── dataset.json / plans.json          # Cấu hình chuẩn nnU-Net 3d_fullres
│   ├── evaluation_cases.json              # Danh sách cố định 35 ca đánh giá ngoài
│   └── experiments/cohort.json            # Phân tách cố định 60 ca train / 35 ca eval (không chồng lấn)
├── scripts/
│   ├── check_project.py                   # Kiểm tra hash nguồn gốc, cú pháp, cohort & CSV kết quả
│   ├── preprocess.py                      # Chuẩn bị Dataset2025 cho nnU-Net (chặn ID evaluation)
│   ├── train_ablation.py                  # [MỚI] Huấn luyện cặp đối chứng NoAug / OurAug
│   ├── infer_ablation.py                  # [MỚI] Inference trên 35 ca đánh giá bằng checkpoint mới
│   ├── train.py / inference.py / ensemble.py / fetch_checkpoints.py / download_data.py
├── evaluation/
│   ├── metrics_SSA.py                     # Bộ tính điểm BraTS-SSA Lesion-wise & Legacy (giữ nguyên hash)
│   ├── metrics.py                         # Wrapper CLI chạy đánh giá
│   ├── compare_experiments.py             # [MỚI] Tổng hợp đối chứng NoAug vs OurAug (không cần ML deps)
│   └── visualize.py                       # Vẽ biểu đồ so sánh từ metrics_summary_all.csv
├── notebooks/
│   ├── brats-africa.ipynb                 # [MỚI] Notebook Kaggle trực quan hóa & xuất hình 5 phép aug
│   ├── inference_v2.ipynb                 # Notebook tham chiếu đánh giá Kaggle V2
│   └── inference_v3.ipynb                 # Notebook tham chiếu đánh giá Kaggle V3
├── results/
│   ├── noaug_vs_ouraug/
│   │   ├── noaug/                         # metrics_per_case.csv, metrics_summary.csv, timings.csv
│   │   └── ouraug/                        # metrics_per_case.csv, metrics_summary.csv, timings_full.csv
│   └── combined/
│       ├── metrics_per_case_all.csv       # Gộp 210 dòng (2 cấu hình × 35 ca × 3 vùng)
│       ├── metrics_summary_all.csv        # Gộp 48 dòng tổng hợp
│       ├── timings_all.csv                # Gộp 70 dòng thời gian & VRAM (đồng bộ timings_full.csv)
│       ├── timings_summary.csv            # Tổng hợp thời gian & VRAM (n=35 và loại warmup n=34)
│       ├── comparison_summary.csv         # Bảng so sánh paired + Win/Tie/Loss + CI 95% + Wilcoxon
│       ├── per_case_diff.csv              # Chênh lệch từng ca trên cả 35 ca
│       ├── outlier_sensitivity.csv        # Độ nhạy ngoại lai (n=35 vs loại BraTS-SSA-00227-000)
│       ├── RESULTS_ANALYSIS.md            # Báo cáo phân tích số liệu chi tiết (sinh tự động)
│       └── figures/                       # Bộ 6 biểu đồ đối chứng 300 DPI (fig1..fig6)
├── docs/
│   ├── AUGMENTATION_METHOD.md             # Tài liệu học thuật cho Section III.A
│   ├── README_TRAIN_ABLATION_VI.md        # Hướng dẫn chi tiết protocol train/infer NoAug vs OurAug
│   └── figures/augmentation/              # 6 cặp hình PNG 300 DPI + PDF vector + case_info.txt
├── tests/
│   ├── test_static.py                     # Kiểm thử không cần ML deps (integrity, cohort, comparison)
│   └── test_ablation_patch.py             # Kiểm thử chuyên biệt cho patch augmentation & trainer
├── data/
│   ├── README_DATA.md                     # Nguồn dữ liệu, trích dẫn & giấy phép CC BY 4.0
│   ├── dataset_manifest.csv               # Manifest & SHA-256 của toàn bộ 475 tệp NIfTI (95 ca)
│   └── dataset_report.json                # Báo cáo tách tập 60 train / 35 eval (0 chồng lấn)
├── download_brats_data.py                 # Công cụ tải và kiểm tra CRC/SHA256 95 ca BraTS-Africa
├── HUONG_DAN_TAI_DATA.md                  # Hướng dẫn tải dữ liệu BraTS-Africa trên Windows
├── SOURCE_MANIFEST.json                   # Khóa SHA-256 14 tệp gốc từ SPARK/nnU-Net/MedNeXt
├── requirements.txt
└── requirements-augmentation.txt
```

> **Lưu ý dung lượng Git:** Repository lưu đầy đủ metadata, danh sách 95 bệnh nhân và mã kiểm tra SHA-256 cho toàn bộ 475 tệp dữ liệu trong `data/`. Các tệp ảnh MRI NIfTI thô (`~1.07 GiB`), file nén tải về (`.brats_download/`, `~1.69 GB`), checkpoint (`.pth`) và thư mục `outputs/` được loại trừ trong [`.gitignore`](.gitignore) để repo gọn nhẹ chuẩn GitHub; bạn có thể tải và xác thực tự động bằng một lệnh `python download_brats_data.py` (xem [`HUONG_DAN_TAI_DATA.md`](HUONG_DAN_TAI_DATA.md)).

---

## 2. Phương pháp Data Augmentation đề xuất (`OurAug`)

Quy trình trong [`augmentation/our_augmentation.py`](augmentation/our_augmentation.py) chạy **online** trên từng patch 3D `[4, Z, Y, X]` (chuyển tạm sang `XYZ` và chuẩn hóa vùng mô não về `[0, 1]` rồi ánh xạ ngược về thang Z-score của nnU-Net) gồm 5 phép biến đổi độc lập:

| # | Phép biến đổi | Xác suất (`p`) | Tham số chính | Mục tiêu giải quyết |
| :-: | :--- | :-: | :--- | :--- |
| 1 | `Flip + Affine nhẹ` | `0.30` | Flip LR (`p=0.5`), scale `0.92–1.08`, xoay `±10°`, dịch `±4` mm | Chống học vẹt vị trí & hướng khối u |
| 2 | `BrainOnlyScaleShiftGamma` | `0.30` | `scale=(0.88, 1.12)`, `shift=(-0.06, 0.06)`, `gamma=(0.75, 1.30)` | Chuẩn hóa độ sáng/tương phản giữa các máy MRI, giữ sạch nền `0` |
| 3 | `BiasField` | `0.20` | `tio.RandomBiasField(coefficients=0.55, order=3)` | Mô phỏng độ không đồng đều từ trường / cuộn thu |
| 4 | `Gaussian Noise` | `0.15` | `tio.RandomNoise(mean=0.0, std=0.04)` trên `[0, 1]` | Tăng bền vững với SNR thấp, hạn chế dương tính giả (FP) |
| 5 | `SmoothLabelMaskedElastic` | `0.20` | Lưới `7×7×7`, `max_displacement=12.0`, $\sigma=5.0 \rightarrow 2.0$, hệ số Z `0.30` | Đa dạng hình thái biên khối u với trọng số mượt $\alpha(x) \in [0, 1]$, loại bỏ vết đứt gãy (`boundary seam`) và bảo toàn $ET \subseteq TC \subseteq WT$ |

Minh họa cho phép biến đổi đặc trưng trên ca `BraTS-SSA-00057-000` (lát cắt `z = 99`, xem đủ 6 cặp hình tại [`docs/figures/augmentation/`](docs/figures/augmentation/) và mô tả chi tiết tại [`docs/AUGMENTATION_METHOD.md`](docs/AUGMENTATION_METHOD.md)):

![Minh họa Smooth Label-Masked Elastic trên BraTS-SSA-00057-000](docs/figures/augmentation/05_smooth_masked_elastic_300dpi.png)

---

## 3. Kết quả thực nghiệm: Baseline (`MedNeXt-M K3 NoAug`) vs Full Model (`AG-MedNeXt-M K3 + OurAug`) ($n = 35$ ca)

Cả hai mô hình được huấn luyện trên cùng dữ liệu train 60 ca (5-fold CV `48/12`, seed `12345`) tách biệt hoàn toàn với **35 ca đánh giá** ([`configs/evaluation_cases.json`](configs/evaluation_cases.json)), đánh giá bằng bộ chấm điểm BraTS-SSA ([`evaluation/metrics_SSA.py`](evaluation/metrics_SSA.py)). Trong bảng CSV gốc, khóa `NoAug` tương ứng với **Baseline (`MedNeXt-M K3 NoAug`)** và `OurAug` tương ứng với **Full Model (`AG-MedNeXt-M K3 + OurAug`)**.

### Cấu hình huấn luyện đối chứng

| Thông số | Baseline (`NoAug`) | Full Model (`OurAug`) |
| :--- | :--- | :--- |
| Kiến trúc | `MedNeXt-M K3` (`17.55M` params) | `AG-MedNeXt-M K3` (`17.64M` params, `+87,764` params / `+0.50%` từ 4 Attention Gates) |
| Khởi tạo trọng số | Ngẫu nhiên (`seed = 2026`) | Ngẫu nhiên, cùng seed (`seed = 2026`) |
| Dữ liệu & Fold | `Fold 0` (`48` train / `12` val nội bộ, split seed `12345`; `35` ca đánh giá ngoài) | Giống Baseline |
| Patch size / Batch size | `96 × 96 × 96` / `2` | `96 × 96 × 96` / `2` |
| Optimizer & Lịch học | `SGD Nesterov`, `LR = 0.01`, `PolyLR`, `momentum = 0.99`, `weight decay = 3 × 10⁻⁵` | Giống Baseline |
| Hàm mất mát & Deep supervision | `Dice + Cross Entropy`, Deep supervision: `Có` | Giống Baseline |
| Ngân sách huấn luyện | `50` epoch × `250` iterations/epoch (`50` val iter/epoch) | `50` epoch × `250` iterations/epoch (`50` val iter/epoch) |
| Data augmentation | Tắt hoàn toàn (gồm cả augmentation mặc định của nnU-Net) | 5 phép online `OurAug` (tắt augmentation mặc định của nnU-Net) |

| Vùng | Metric | `NoAug` (Mean ± SD \| Median) | `OurAug` (Mean ± SD \| Median) | Δ Mean | Δ Median | Thắng / Hòa / Thua |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **WT** | `LesionWise_Score_Dice` | `0.8550 ± 0.2144` \| `0.9530` | `0.8581 ± 0.2234` \| `0.9488` | **+0.0031** | `-0.0042` | `15 / 0 / 20` |
| **TC** | `LesionWise_Score_Dice` | `0.7965 ± 0.2600` \| `0.9470` | `0.8108 ± 0.2753` \| `0.9487` | **+0.0143** | **+0.0017** | `17 / 1 / 17` |
| **ET** | `LesionWise_Score_Dice` | `0.7961 ± 0.2477` \| `0.9152` | `0.8107 ± 0.2609` \| `0.9120` | **+0.0146** | `-0.0033` | `15 / 1 / 19` |
| **AVG** | **`LesionWise_Score_Dice`** | `0.8159 ± 0.2036` \| `0.9201` | `0.8265 ± 0.2183` \| `0.9229` | **+0.0106** | **+0.0028** | `17 / 0 / 18` |
| **AVG** | **`LesionWise_Score_NSD @ 1.0`** | `0.7634 ± 0.1960` \| `0.8319` | `0.7723 ± 0.2175` \| `0.8506` | **+0.0089** | **+0.0187** | `17 / 0 / 18` |
| **AVG** | **`LesionWise_Score_HD95`** (mm) | `41.3587 ± 72.8851` \| `3.4450` | `40.9802 ± 85.7659` \| `3.0625` | **-0.3785** | **-0.3825** | `17 / 5 / 13` |
| **AVG** | `Legacy_Dice` | `0.8912 ± 0.1400` \| `0.9320` | `0.8844 ± 0.1884` \| `0.9315` | `-0.0068` | `-0.0005` | `17 / 0 / 18` |
| **AVG** | `Legacy_HD95` (mm) | `8.9817 ± 16.1123` \| `2.7475` | `15.9639 ± 62.8216` \| `3.0625` | `+6.9823` | `+0.3150` | `16 / 5 / 14` |

### Tóm tắt phân tích chính (chi tiết đầy đủ xem tại [`results/combined/RESULTS_ANALYSIS.md`](results/combined/RESULTS_ANALYSIS.md))
1. **Cải thiện ở thước đo Lesion-wise (đặc biệt `TC` và `ET`):** `AVG LesionWise_Score_Dice` tăng `+0.0106` (TC `+0.0143`, ET `+0.0146`), `AVG NSD @ 1.0 mm` tăng `+0.0089` (median tăng `+0.0187`), và median `AVG LesionWise_Score_HD95` giảm từ `3.45` xuống `3.06 mm`.
2. **Giảm rõ rệt dự đoán dương tính giả (FP):** Tổng số `Num_FP` trên 35 ca giảm ở cả 3 vùng (**WT: 4→3, TC: 5→3, ET: 6→3**), giúp cải thiện mạnh trên các ca như `BraTS-SSA-00171-000` (WT `0.3080 → 0.9294`, TC `0.4776 → 0.9580`, ET `0.4740 → 0.9510`), `BraTS-SSA-00180-000`, `BraTS-SSA-00139-000` và `BraTS-SSA-00210-000`.
3. **Phân tích ngoại lai & kiểm định thống kê:** Độ lệch giảm nhẹ ở `Legacy_Dice` (`-0.0068`) và tăng `Legacy_HD95` chủ yếu do **1 ca u thể tích rất nhỏ (`BraTS-SSA-00227-000`: WT=3,942, TC=1,049, ET=664 voxel)** bị `OurAug` bỏ sót (`Dice=0.0`, `HD95=374.0 mm`). Bên cạnh đó, với cỡ mẫu $n = 35$, kiểm định Wilcoxon signed-rank chưa đạt ý nghĩa thống kê ($p > 0.05$) do phương sai giữa các ca còn lớn.
4. **Hiệu năng suy luận (`timings_all.csv`):** Trung vị thời gian inference gần tương đương (`4.67 s/ca` ở `NoAug`, `4.73 s/ca` ở `OurAug` từ `timings_full.csv`; mean `4.34 s` vs `4.69 s`, sau warmup `4.32 s` vs `4.38 s`), peak GPU memory khoảng `2.12 GiB` (`2.89 GiB` ở ca warmup đầu tiên).

> **Cải tiến kiến trúc tích hợp trong Full Model (`AG-MedNeXt-M K3 + OurAug`):** Bổ sung 4 cổng Attention Gate (`ag_0..ag_3` trong [`AGMedNextV1.py`](models/nnunet_mednext/network_architecture/mednextv1/AGMedNextV1.py) và [`attention_gate.py`](models/nnunet_mednext/network_architecture/mednextv1/attention_gate.py)) trên 4 skip connections `32 / 64 / 128 / 256` (`reduction=2`), tăng `+87,764` tham số (`+0.50%`, tổng `17,636,889` inference / `17,640,745` kèm DS) và `+1.72 GMACs` mỗi patch `96×96×96`. Kết hợp cùng 5 phép online augmentation (`OurAug`), thời gian suy luận tăng nhẹ từ median `4.67 s → 4.73 s/ca` (`timings_full.csv`) trong khi VRAM steady-state giữ tương đương (`~2.11 GiB`).

![Tổng quan kết quả Baseline (MedNeXt-M NoAug) vs Full Model (AG-MedNeXt-M + OurAug)](results/combined/figures/fig1_metrics_overview.png)

![Chênh lệch từng ca và Win/Tie/Loss giữa Full Model (AG-MedNeXt-M + OurAug) và Baseline (MedNeXt-M NoAug)](results/combined/figures/fig3_per_case_paired_delta.png)

---

## 4. Hướng dẫn chạy kiểm tra, tái lập & sử dụng

### Kiểm tra tính toàn vẹn dự án và phân tích kết quả (không cần GPU/PyTorch)
```bash
python -m scripts.check_project
python -m evaluation.compare_experiments
python -m unittest discover -s tests -v
```

### Cài đặt môi trường huấn luyện / đánh giá đầy đủ (Python 3.12 + CUDA PyTorch)
```bash
# Cài PyTorch CUDA phù hợp hệ thống trước, sau đó:
python -m pip install -r requirements.txt -r requirements-augmentation.txt
python -m evaluation.visualize --output outputs/metric_comparison.png
```

### Tải dữ liệu BraTS-Africa (60 train + 35 eval) & chạy ablation
Xem hướng dẫn chi tiết từng bước tại [`HUONG_DAN_TAI_DATA.md`](HUONG_DAN_TAI_DATA.md) và [`docs/README_TRAIN_ABLATION_VI.md`](docs/README_TRAIN_ABLATION_VI.md):
```bash
python download_brats_data.py
python -m scripts.preprocess --dataset-id 2025
python -m scripts.train_ablation --mode noaug --fold 0
python -m scripts.train_ablation --mode ouraug --fold 0
python -m scripts.infer_ablation --mode noaug --fold 0
python -m scripts.infer_ablation --mode ouraug --fold 0
```

---

## 5. Tài liệu tham khảo & Giấy phép

- **Dữ liệu BraTS-Africa:** Adewole et al. (2024). *Expanding the Brain Tumor Segmentation (BraTS) data to include African Populations (BraTS-Africa)* (version 1). The Cancer Imaging Archive. https://doi.org/10.7937/v8h6-8x67 (CC BY 4.0).
- **Giấy phép mã nguồn kế thừa:** Xem thư mục [`LICENSES/`](LICENSES/) (`MEDNEXT_LICENSE.txt`, `NNUNET_LICENSE.txt`, `METRICS_LICENSE.txt`) và [`SOURCE_MANIFEST.json`](SOURCE_MANIFEST.json).
