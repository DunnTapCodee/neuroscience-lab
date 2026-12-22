# BraTS-Africa: hoàn thiện thư mục data/
 
**Gói này là công cụ tải và tách dữ liệu, không chứa 95 ca MRI.** Lượt tải 1,69 GB vào môi trường ChatGPT bị timeout. 
Script tải bản ZIP nguồn giống notebook Kaggle V2/V3, rồi trích xuất đúng 95 ca glioma:

- 60 ID training công khai BraTS-SSA 2023 (đã đối chiếu trực tiếp danh sách 60 thư mục tại MedOtter).
- 35 ID đánh giá đúng với `configs/evaluation_cases.json` trong dự án BraTS_MedNeXt và notebook V2/V3.
- Mỗi ca giữ nguyên 4 MRI (t1n, t1c, t2f, t2w) + 1 segmentation mask (seg).
- 475 tệp NIfTI gzip, không trùng ID giữa hai tập.

## Windows: chỉ cần một lệnh

Giải nén các tệp trong gói này thẳng vào thư mục gốc `BraTS_MedNeXt` đã có trên máy, cạnh README.md, configs/, data/ và scripts/. Mở PowerShell tại đó:

```powershell
py -3.12 download_brats_data.py
```

Hoặc mở `download_brats_data.cmd`. Không cần pip, CUDA, GPU, IBM Aspera hoặc Kaggle. Cần Python 3.12 (máy Bảo đã cài) và curl.exe có sẵn trên Windows 10/11. Dự phòng tối thiểu khoảng 4 GB dung lượng ổ đĩa. File tải về được giữ ở `.brats_download/` để dùng lại. Nếu mạng rớt, chạy lại lệnh để cố gắng tiếp tục phần tải dở. Script sẽ thử mirror dự phòng nếu nguồn đầu tiên thất bại. Không thay đổi checkpoint hay kết quả inference.

## Nếu muốn tải ZIP bằng trình duyệt hoặc đã có file

- Nguồn notebook: https://huggingface.co/datasets/krohn/brats-africa/tree/main
- [Tải thẳng bản ZIP 1,69 GB](https://huggingface.co/datasets/krohn/brats-africa/resolve/92a31dc194ce879447cf2cd4da88b477319873fe/PKG%20-%20BraTS-Africa.zip?download=true)
- Dự phòng: https://huggingface.co/datasets/Astride1/brats-africa/tree/main

Tải file `PKG - BraTS-Africa.zip` rồi chạy (sửa đường dẫn nếu cần):

```powershell
py -3.12 download_brats_data.py --archive "$HOME\Downloads\PKG - BraTS-Africa.zip"
```

Không giải nén ZIP nguồn thủ công. Công cụ kiểm tra dung lượng chính xác 1.687.608.118 byte, tập ID và CRC của các tệp được sử dụng. Nếu lỗi, không tự thay đổi danh sách ID hoặc đổi tên mask. Khi hoàn tất, terminal in SUCCESS với 300 + 175 tệp.

## Cấu trúc sau khi hoàn tất

```text
BraTS_MedNeXt/
  data/
    training/
      BraTS-SSA-00002-000/
        BraTS-SSA-00002-000-t1n.nii.gz
        BraTS-SSA-00002-000-t1c.nii.gz
        BraTS-SSA-00002-000-t2f.nii.gz
        BraTS-SSA-00002-000-t2w.nii.gz
        BraTS-SSA-00002-000-seg.nii.gz
      ... (60 ca)
    evaluation/
      BraTS-SSA-00125-000/
        ... (5 file)
      ... (35 ca)
    dataset_manifest.csv
    dataset_report.json
    README_DATA.md
```

`brats_case_ids.csv` chứa danh sách cố định 95 ID. 
`dataset_manifest.csv` ghi SHA-256 và kích thước từng file sau khi tách. 
`dataset_report.json` ghi số ca, nguồn, cấu hình dữ liệu và kiểm tra.
Script không ghi đè file có sẵn nếu nội dung khác bản archive. Khi bị lỗi CRC, phải kiểm tra nguồn hoặc chuyển file lỗi sang thư mục khác rồi chạy lại.

## Phạm vi khoa học và nguồn

BraTS-Africa (TCIA, version 1), bộ MRI và segmentation tiền xử lý, CC BY 4.0.
Chỉ lấy thư mục 95_Glioma; không dùng MRI thô bị giới hạn truy cập hoặc 51 ca thuộc nhóm khác.
60 ID training khớp với danh sách 2023 công khai, nhưng ở đây tệp MRI được lấy từ archive TCIA; chưa so sánh từng byte với mirror MedOtter. 
35 ID evaluation trùng chính xác V2/V3 theo danh sách. **Chưa có xác nhận độc lập rằng 35 ID đó chính là validation chính thức của paper 2025 hoặc rằng checkpoint SPARK chỉ train trên đúng danh sách 60 ID này.** Không tuyên bố đây là official test hoặc cam kết không có data leakage từ checkpoint.

- TCIA: https://www.cancerimagingarchive.net/collection/brats-africa/
- Nguồn ID training: https://huggingface.co/datasets/MedOtter/brats2023-ssa/tree/main/ASNR-MICCAI-BraTS2023-SSA-Challenge-TrainingData_V2
- Giấy phép: https://creativecommons.org/licenses/by/4.0/
- Trích dẫn: Adewole et al. (2024). Expanding the Brain Tumor Segmentation (BraTS) data to include African Populations (BraTS-Africa) (version 1) [Dataset]. The Cancer Imaging Archive. https://doi.org/10.7937/v8h6-8x67

Kiểm tra nội bộ: danh sách 95 ID, không trùng; đối chiếu 35 ID V2/V3. Kiểm tra logic tách trên ZIP giả lập, không phải MRI thật. Tải dữ liệu thật chưa hoàn thành từ môi trường ChatGPT.
