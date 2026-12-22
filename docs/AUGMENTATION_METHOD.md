# Bối cảnh & Giải thích Phương pháp Data Augmentation (BraTS-Africa)

Tài liệu này tổng hợp nội dung chuẩn học thuật cho mục **III.A — Data Augmentation Pipeline** trong báo cáo (*SPARK NeuroAshanti / BraTS-Africa*), đồng thời đối chiếu trực tiếp với phần cài đặt tại [`augmentation/our_augmentation.py`](../augmentation/our_augmentation.py) và notebook minh họa [`notebooks/brats-africa.ipynb`](../notebooks/brats-africa.ipynb).

---

## 1. Động lực và nguyên tắc lựa chọn

Trong bài toán phân đoạn u thần kinh đệm (*glioma*) trên dữ liệu **BraTS-Africa**, mô hình đối mặt đồng thời với hai thách thức thực tế:
1. **Quy mô mẫu huấn luyện nhỏ** (60 ca trong tập huấn luyện, chia 5-fold 48 train / 12 internal validation), dẫn đến nguy cơ học vẹt (*overfitting*) và phương sai cao.
2. **Sự không đồng nhất về điều kiện chụp giữa các máy MRI** (khác biệt cường độ sáng, độ tương phản, trường từ không đều và mức nhiễu hạt).

Thay vì chồng chất quá nhiều phép biến đổi phức tạp gây suy giảm kép (*over-augmentation*), quy trình đề xuất ưu tiên **5 phép augmentation cốt lõi, dễ giải thích**, mỗi phép đảm nhiệm một vai trò độc lập và không chồng chéo. Bộ phương pháp này bám sát thực tiễn triển khai của các khung phân đoạn 3D như **nnU-Net** và **NVIDIA Auto3DSeg** (đạt hạng cao tại BraTS-Africa 2023), đồng thời bổ sung phép biến dạng cục bộ có làm mượt trường dịch chuyển để nâng cao tính toàn vẹn đường biên khối u.

Khi huấn luyện thực tế ([`trainers/nnUNetTrainer_MedNext_OurAug.py`](../trainers/nnUNetTrainer_MedNext_OurAug.py)), các phép này chạy **online** trên từng patch 3D kích thước `128×160×112` trong `DataLoader` (trên CPU trước khi đưa vào deep supervision), áp dụng đồng bộ lên cả **4 chuỗi xung MRI (`t1n`, `t1c`, `t2f`, `t2w`)** nhằm bảo toàn mối tương quan không gian giữa các thành phần **WT**, **TC**, **ET**.

---

## 2. Chi tiết 5 phép Data Augmentation được lựa chọn

### 1. Flip Trái–Phải & Affine nhẹ (`01_flip_affine`, $p = 0.30$) — Bất biến hình học
* **Vấn đề giải quyết:** Ngăn mô hình ghi nhớ cứng tọa độ tuyệt đối và hướng đầu của các bệnh nhân gốc.
* **Cơ chế & tham số:** Nếu nhánh được kích hoạt ($p = 0.30$), lật gương theo trục đối xứng trái–phải (`RandomFlip`, `flip_probability=0.50`) kết hợp xoay, co giãn và dịch chuyển biên độ nhỏ (`RandomAffine`: `degrees=10`, `scales=(0.92, 1.08)`, `translation=4` mm / voxel ở spacing 1 mm). Nội suy tuyến tính cho MRI và nearest-neighbor cho mask nhãn/brain support.

### 2. Chỉnh cường độ toàn cục: Scale / Shift / Gamma (`02_scale_shift_gamma`, $p = 0.30$) — Chuẩn hóa tương phản đa máy
* **Vấn đề giải quyết:** Khác với CT có thang đo Hounsfield chuẩn, cường độ ảnh MRI không có giá trị tuyệt đối và biến thiên mạnh giữa các hãng máy cũng như giao thức chụp.
* **Cơ chế & tham số:** Ánh xạ thuận nghịch vùng mô não (`brain_mask`) về đoạn $[0, 1]$ theo từng chuỗi, áp dụng `scale_range=(0.88, 1.12)`, `shift_range=(-0.06, 0.06)`, `gamma_range=(0.75, 1.30)` chỉ bên trong vùng mô não (`brain_mask`), giữ nguyên nền ngoài não và padding `-1`, sau đó ánh xạ ngược về thang Z-score. Phép biến đổi giúp mô hình học theo cấu trúc và độ tương phản tương đối giữa các mô thay vì lệ thuộc mức sáng cố định của một dòng máy.

### 3. Trường sáng không đều (`03_bias_field`, $p = 0.20$) — Mô phỏng đặc tính vật lý từ trường
* **Vấn đề giải quyết:** Ảnh MRI trong điều kiện hạ tầng đa dạng thường xuất hiện hiện tượng sáng tối loang dần theo từng vùng do cuộn thu hoặc từ trường kém đồng đều (*intensity inhomogeneity*).
* **Cơ chế & tham số:** Nhân ảnh (trên vùng đã quy chuẩn $[0, 1]$) với trường đa thức bậc 3 mượt (`tio.RandomBiasField`, `coefficients=0.55`, `order=3`). Khác với `Scale/Shift/Gamma` thay đổi độ sáng đồng loạt toàn bộ não, `BiasField` mô phỏng sai lệch cục bộ theo vị trí không gian, giúp mô hình phân biệt chắc chắn hơn giữa vùng phù nề/tổn thương thật và vùng mô lành bị sáng loang.

### 4. Nhiễu hạt Gaussian (`04_gaussian_noise`, $p = 0.15$) — Tăng độ bền vững trước SNR thấp
* **Vấn đề giải quyết:** Các máy MRI đời cũ hoặc giao thức chụp nhanh ở vùng hạn chế nguồn lực thường cho ảnh có tỷ lệ tín hiệu trên nhiễu (SNR) thấp hơn.
* **Cơ chế & tham số:** Cộng nhiễu ngẫu nhiên biên độ nhỏ (`tio.RandomNoise`, `mean=0.0`, `std=0.04` trong không gian $[0, 1]$). Mức nhiễu nhẹ ép mô hình không quá nhạy cảm với các hạt nhiễu đơn lẻ, qua đó giảm dự đoán dương tính giả (*FP*), đặc biệt có lợi cho thước đo nhạy tổn thương nhỏ như *Lesion-wise Dice*.

### 5. Smooth Label-Masked Elastic (`05_smooth_masked_elastic`, $p = 0.20$) — Đa dạng hóa hình thái biên khối u
* **Vấn đề giải quyết:** Mở rộng sự đa dạng hình dạng và đường viền khối u mà không làm méo toàn bộ khung giải phẫu não đã căn chỉnh về không gian chuẩn (*atlas*).
* **Cơ chế & cải tiến kỹ thuật:** Thay vì cắt dán cứng từng pixel bằng mặt nạ nhị phân `torch.where` như bản gốc SPARK (`LabelMaskedElasticDeformation`, dễ tạo vết đứt gãy cường độ nhân tạo *boundary seam*), phiên bản đề xuất xây dựng **bản đồ trọng số mượt** $\alpha(x) \in [0, 1]$ từ mặt nạ WT (làm mượt Gaussian $\sigma = 5.0$, chuẩn hóa cực đại, lấy $\max(\text{WT}, \text{soft\_wt})$, làm mượt tiếp $\sigma = 2.0$ và khóa theo `brain_mask`).
  * Lưới điểm điều khiển $7 \times 7 \times 7$ sinh trường dịch chuyển ngẫu nhiên biên độ tối đa `12.0` voxel, nội suy `trilinear` toàn patch (hệ số trục Z giảm còn `0.30`).
  * Áp dụng đồng bộ trường dịch chuyển đã điều chế:
    $$\tilde{\phi}(x) = x + \alpha(x) \cdot u(x)$$
    cho cả 4 chuỗi MRI (nội suy `bilinear`) và mặt nạ nhãn/valid/brain (nội suy `nearest`), bảo toàn chặt chẽ quan hệ bao hàm **$ET \subseteq TC \subseteq WT$**.

---

## 3. Tóm tắt nhanh & Hình minh họa

| # | Phương pháp | $p$ (train online) | Nhóm tác động | Bài toán thực tế giải quyết | Hình minh họa (ca `BraTS-SSA-00057-000`, $z=99$) |
| :-: | :--- | :-: | :--- | :--- | :--- |
| 0 | Ảnh gốc (`00_original`) | — | Tham chiếu | 4 chuỗi MRI + ground-truth mask | [`00_original_300dpi.png`](figures/augmentation/00_original_300dpi.png) |
| 1 | `Flip L-R + Affine nhẹ` | `0.30` | Hình học không gian | Chống học vẹt vị trí & hướng khối u | [`01_flip_affine_300dpi.png`](figures/augmentation/01_flip_affine_300dpi.png) |
| 2 | `Scale / Shift / Gamma` | `0.30` | Cường độ toàn cục | Lệch độ sáng/tương phản giữa các máy MRI | [`02_scale_shift_gamma_300dpi.png`](figures/augmentation/02_scale_shift_gamma_300dpi.png) |
| 3 | `BiasField` | `0.20` | Vật lý MRI cục bộ | Từ trường / cuộn thu tạo ánh sáng loang không đều | [`03_bias_field_300dpi.png`](figures/augmentation/03_bias_field_300dpi.png) |
| 4 | `Gaussian Noise` | `0.15` | Suy giảm tín hiệu | Ảnh nhiễu hạt, SNR thấp trên máy đời cũ | [`04_gaussian_noise_300dpi.png`](figures/augmentation/04_gaussian_noise_300dpi.png) |
| 5 | `Smooth Label-Masked Elastic` | `0.20` | Hình thái vùng u | Đa dạng biên khối u, tránh seam & giữ $ET \subseteq TC \subseteq WT$ | [`05_smooth_masked_elastic_300dpi.png`](figures/augmentation/05_smooth_masked_elastic_300dpi.png) |
