# MedNeXt-M K3 — hai trainer NoAug và OurAug

## Mục tiêu và phạm vi

Đây là patch bổ sung cho project `BraTS_MedNeXt` đã có, không phải project độc lập, không lấy lại trọng số pretrained. So sánh hai mô hình do nhóm tự huấn luyện, khác nhau ở augmentation:
* NoAug: không có augmentation ngẫu nhiên, kể cả augmentation mặc định nnU-Net. Vẫn giữ preprocessing, lấy patch ngẫu nhiên/oversampling tiền cảnh, xử lý padding -1, deep supervision, loss, optimizer.
* OurAug: đúng năm nhóm phép của notebook nhóm, online trên patch của tập train. Không chạy augmentation của tác giả SPARK, không chồng augmentation mặc định nnU-Net. Validation và external inference không augmentation, không test-time mirroring.

Kiến trúc cả hai: MedNeXt-M kernel 3, 4 MRI theo thứ tự T1n, T1c, FLAIR, T2w. Nhãn voxel: 0 nền, 1 NETC, 2 ED, 3 ET. Không chỉnh kiến trúc. Kế thừa `nnUNetTrainer_MedNext_Study`, nnU-Net v2.6.0, SGD Nesterov LR 0.01, momentum 0.99, weight decay 0.00003, PolyLR, deep supervision. Đây là lịch Study, không tuyên bố tái lập chính xác lịch huấn luyện SPARK.

## 1. Thêm vào project

Giải nén ZIP vào ngay thư mục chứa `README.md`, `models`, `trainers`, `scripts` và `data`. Các file mới:

- `trainers/nnUNetTrainer_MedNext_NoAug.py`: control và hai lớp có budget riêng.
- `trainers/nnUNetTrainer_MedNext_OurAug.py`: kế thừa NoAug, thêm transform.
- `augmentation/our_augmentation.py`: 5 phép biến đổi của nhóm, online.
- `scripts/train_ablation.py`: đăng ký trainer, khóa dữ liệu/split/cấu hình/seed và gọi nnU-Net.
- `scripts/infer_ablation.py`: inference checkpoint mới (không dùng checkpoint SPARK).
- `configs/experiments/cohort.json`: 60 ID train và 35 ID đánh giá đã sử dụng.
- `tests/test_ablation_patch.py`: kiểm thử nguồn, split, augmentation và tích hợp transforms.

Không thay README, trainer cũ, script cũ, dataset, checkpoint, hoặc kết quả V2/V3. Giữ chúng làm mốc tham khảo. Không dùng checkpoints/fold_1, fold_3 pretrained cho hai cấu hình mới.

## 2. Chuẩn bị môi trường

Khuyến nghị dùng GPU trên Kaggle hoặc Linux CUDA, không train MedNeXt-M 3D trên CPU laptop. Python 3.12, nnU-Net 2.6.0. Dùng environment riêng để registry trainer không ảnh hưởng project khác. Cài PyTorch CUDA phù hợp máy (Kaggle thường đã có), không cài bản CPU cho huấn luyện GPU.

Từ root project, với đúng interpreter:

```bash
python -m pip install -r requirements.txt -r requirements-augmentation.txt
python -m scripts.train_ablation --register-only
python -m unittest discover -s tests -p test_ablation_patch.py -v
```

Windows có thể dùng `py -3.12 -m venv .venv312`, sau đó thay mọi `python` bằng `\.venv312\Scripts\python.exe` (cú pháp PowerShell: `.\.venv312\Scripts\python.exe`) và cài PyTorch tương ứng. Nếu CPU thì chỉ nên chạy các test synthetic.

Kaggle: tạo/upload **private** dataset chứa source project (bao gồm patch), Add Input vào notebook GPU. Sao chép project sang /kaggle/working/BraTS_MedNeXt (input mount chỉ đọc) và cd bằng %cd đến root. Bật Internet nếu cần cài/tải data. Trong notebook đặt ! trước các lệnh shell, dùng %cd để đổi thư mục. Giữ GPU và phiên bản thư viện như nhau cho hai nhánh. Một GPU mỗi lần chạy. Nếu chưa có MRI trong Kaggle, dùng script `download_brats_data.py` đã cung cấp trước đó tại root để tải cả hai tập; giữ đúng cohort. Kiểm tra điều khoản sử dụng dữ liệu trước khi đưa lên nền tảng cloud; không publish checkpoint/dataset nếu không có quyền. Xem dung lượng đĩa trước khi preprocessing vì các volume đã preprocess lớn hơn file NIfTI nén.

## 3. Preprocessing một lần

```bash
python -m scripts.preprocess --dataset-id 2025
```

Script cũ tạo raw và preprocessed từ data/training, không dùng 35 ca evaluation. Nếu raw đã tạo nhưng preprocessing chưa xong:

```bash
python -m scripts.preprocess --dataset-id 2025 --reuse-raw
```

Nếu đã preprocess thành công, bỏ qua bước này. Train wrapper yêu cầu đúng 60 patient ID, dataset.json đúng label/channel, kế hoạch voxel 1 mm, SimpleITKIO, transpose [0,1,2] và patch chia hết 16. Nếu kế hoạch khác, dừng và kiểm tra (không lờ thông báo lỗi). Batch/patch lấy từ plans mới do nnU-Net tạo, không mặc định giống checkpoint cũ. So sánh công bằng phải dùng cùng plans cho hai trainer. Nếu CUDA hết RAM, cần giảm patch/batch cho **cả hai** theo một protocol mới rồi pilot lại; không giảm riêng một nhánh.

Bộ split được cố định theo seed 12345, 5-fold trên 60 ca. Mỗi fold 48 train và 12 validation nội bộ. 35 ca evaluation tách riêng theo danh sách dự án; tuyệt đối không chọn siêu tham số theo 35 ca nếu muốn giữ tập đánh giá độc lập cho thực nghiệm mới. Đối với checkpoint pretrained SPARK không khẳng định cohort 35 là official 2025 validation hay chắc chắn chưa từng gặp trong quá khứ.

## 4. Pilot trước khi train

```bash
python -m scripts.train_ablation --mode noaug --fold 0 --pilot
python -m scripts.train_ablation --mode ouraug --fold 0 --pilot
```

Pilot = 1 epoch, 2 train iterations + 1 val iteration, rồi nnU-Net chạy full internal validation 12 ca. Kiểm tra loss hữu hạn, CUDA memory, tốc độ, log, checkpoint, hash khởi tạo A/B. Synthetic tests ép từng phép và cả năm chạy; pilot chỉ lấy vài patch ngẫu nhiên, nên không đảm bảo kích hoạt mọi phép. Pilot lưu riêng, không là kết quả báo cáo.

Nếu pilot lỗi ở dependency/shape/VRAM, dừng và xử lý trước khi chạy thật.

## 5. Huấn luyện thật

Deadline gần? Sau pilot, đo thời gian và chọn cùng một budget **trước khi** xem kết quả external:
- Quick: 5 epoch × 100 train iterations, 20 validation iterations mỗi epoch = 500 optimizer steps/mô hình. Tùy epoch cuối, chất lượng có thể thấp; chỉ là thí nghiệm ngắn.
- Default: 50 epoch × 250 train iterations, 50 validation iterations mỗi epoch = 12.500 optimizer steps/mô hình. Đây là mốc Study, có thể vượt thời gian một session Kaggle.
- Cả hai có full validation trên 12 ca nội bộ sau huấn luyện.

Quick, cùng fold 0:

```bash
python -m scripts.train_ablation --mode noaug --fold 0 --quick
python -m scripts.train_ablation --mode ouraug --fold 0 --quick
```

Hoặc default 50 epoch:

```bash
python -m scripts.train_ablation --mode noaug --fold 0
python -m scripts.train_ablation --mode ouraug --fold 0
```

Mặc định 0 data augmentation worker (single-thread loader, giảm RAM và nhiễu lịch multiprocessing; không có nghĩa NoAug không lấy patch). Có thể thử `--data-workers 2` cho cả hai nếu cần throughput và đủ RAM, nhưng không trộn với run cũ. Seed trọng số 2026 + fold. Cả hai train từ random init, có SHA256 khởi tạo để kiểm tra giống nhau; không hứa bitwise determinism trên GPU. `--resume` chỉ khi có checkpoint và config giống hệt; không đảm bảo phục hồi chính xác random stream tại điểm gián đoạn. Giữ bản sao thư mục kết quả training trước khi session hết hạn. Không dùng --resume của Quick để đổi thành 50 epoch.

Một fold là hai lần train (A và B). Nếu có thêm tài nguyên, chạy cả fold 0..4 cho từng nhánh, giữ cùng budget. Không coi 2 fold pretrained (1,3) là hai cấu hình A/B. Không cần chọn fold dựa trên kết quả external của pretrained; fold 0 được chọn cố định trước. Nếu thay fold, thay cùng ở A/B và ghép cặp.

## 6. Năm phép OurAug

Xác suất độc lập trên mỗi patch train (đề xuất thí nghiệm mới, không phải xác suất trong notebook visualization):

| Phép | p | Tham số lấy từ notebook |
|---|---:|---|
| Flip + Affine nhẹ | 0.30 | Flip LR 0.5 nếu nhóm phép được chọn; scale 0.92–1.08, xoay ±10°, tịnh tiến ±4 mm |
| Scale/Shift/Gamma | 0.30 | scale 0.88–1.12; shift −0.06–0.06; gamma 0.75–1.30 |
| BiasField | 0.20 | coefficients 0.55, order 3 |
| Gaussian Noise | 0.15 | mean=0, TorchIO std=0.04 (theo cách truyền tham số trong notebook) |
| Smooth Label-Masked Elastic | 0.20 | grid=7, max displacement=12 voxel, sigma=5, sigma cuối=2, hệ số trục Z=0.3 |

Một patch có thể không chọn phép nào, hoặc chọn nhiều phép theo thứ tự bảng. Không tạo bản MRI offline. Đây là xác suất do mình đề xuất khi nhóm chọn mức vừa phải. Không kết hợp thêm 3 combo visualization, tránh vô tình áp hai lần cùng phép.

Điều chỉnh kỹ thuật cần thiết so với notebook `brats-africa.ipynb` cell chứa hai lớp custom và single_transforms:
* Notebook minh họa full volume, ảnh [0,1]; training nhận patch ZYX đã Z-score. Chuyển ZYX→XYZ cho phép biến đổi; với intensity, map min-max theo mỗi chuỗi trong patch và đảo map sau biến đổi. Các hệ số được giữ, nhưng ý nghĩa cường độ không giống hệt min/max theo toàn ca.
* Sử dụng support từ MRI khác 0 (gồm cả giá trị âm) và foreground label, kèm mask padding -1; không lấy dấu dương của FLAIR Z-score làm mask não. Đây là xấp xỉ support của mô trong patch, không phải phân đoạn sọ mới. Đối với affine, dùng padding 0 trong không gian chuẩn hóa. Dùng cùng phép không gian/field cho MRI và segmentation; linear cho ảnh, nearest cho labels/masks.
* Smooth elastic giữ công thức alpha lấy WT, gaussian 5, chuẩn hóa, max, gaussian 2 rồi nhân support. Biến dạng 7^3 điểm điều khiển, nội suy trilinear, giảm dịch chuyển trục Z; duy trì bộ nhãn rời rạc. Do áp dụng trên patch thay vì volume, biên patch và hiệu ứng cắt có thể khác.
* Cả hai trainer lấy patch có cùng kích thước, không có vùng halo mở rộng cho affine mặc định. Biến đổi affine có thể cắt mất mô ở rìa patch; đó là giới hạn cần nêu/kiểm tra. Không khẳng định biến dạng sinh học thực tế hoặc tăng Dice trước khi có kết quả.
* Phép Smooth Masked Elastic là thiết kế đã có trong code nhóm. Flip, affine, gamma, bias field, noise là các phép quen thuộc, không nên tuyên bố phát minh mới toàn bộ năm phép. So sánh gói five-method với no augmentation chỉ trả lời lợi ích tổng; không cô lập tác động của riêng masked elastic.

## 7. Inference và đo metrics trên 35 ca

Sau khi **cả hai** hoàn tất budget, chọn checkpoint_best bằng validation nội bộ, không bằng external metrics. Checkpoint mới ghi tại:
`data/nnUNet_results/Dataset2025_BraTSMedNeXt/<TRAINER>__nnUNetPlans__3d_fullres/fold_0/` (nếu không đặt env override).

Quick:

```bash
python -m scripts.infer_ablation --mode noaug --fold 0 --quick
python -m scripts.infer_ablation --mode ouraug --fold 0 --quick
python -m evaluation.metrics --predictions outputs/ablation/noaug_fold0_quick --output results/ablation_quick/noaug --name NoAug --limit 0
python -m evaluation.metrics --predictions outputs/ablation/ouraug_fold0_quick --output results/ablation_quick/ouraug --name OurAug --limit 0
```

Nếu chọn 50 epoch, bỏ --quick, đổi `noaug_fold0_quick` thành `noaug_fold0`, `ouraug_fold0_quick` thành `ouraug_fold0`, và `ablation_quick` thành `ablation_50ep`. Không inference từ checkpoint chưa hoàn thành. Có thể thêm `--limit 1 --output outputs/test_own` để thử một ca, sau đó dùng lệnh đầy đủ không có limit.

Báo cáo WT, TC, ET theo lesion-wise Dice, NSD@1 mm, HD95, thêm mean±SD/từng ca, chênh lệch OurAug–NoAug trên cùng ca, ảnh so sánh GT. Metrics evaluator cũ là BraTS-SSA 2024 được nhóm dùng trước đây, không tuyên bố giống tuyệt đối official evaluator 2025. Tách kết quả mới ra khỏi results V2/V3/fold1_fold3. Giữ training logs, file progress.png, ablation_run_config.json, initialization.json, splits_final.json, metrics_per_case.csv và metrics_summary.csv; giữ file checkpoint riêng, không upload vào Git.

## 8. Trạng thái kiểm thử của patch

Kiểm tra cú pháp Python và 4 kiểm thử không cần thư viện đã chạy thành công trong workspace. 6 kiểm thử cần PyTorch/TorchIO/nnU-Net bị skip vì môi trường này không có dependency; chưa có forward/backward GPU, chưa train, chưa đo chất lượng. Cần chạy synthetic tests đầy đủ và pilot trong GPU runtime. Không có cam kết 5/50 epoch sẽ kịp deadline hay OurAug luôn hơn NoAug. Chỉ ghi rằng nhóm tự huấn luyện khi quá trình huấn luyện thực sự hoàn tất, với log và checkpoint mới.
