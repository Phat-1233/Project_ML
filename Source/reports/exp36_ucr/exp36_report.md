# 3.6 mở rộng (điểm thưởng): chuỗi thời gian UCR, ERM vs mixup

Mỗi ô: % lỗi trên tập test ở epoch cuối. Nhóm: trung bình ± std qua các seed.

Ba bộ ECG200, ECG5000, FordA (UCR Archive 2018) không có trong bài báo nên không có cột "bài báo". Thay vào đó là lỗi của 1-NN khoảng cách Euclid (ED) và DTW do UCR công bố (DataSummary.csv), chỉ để tham chiếu.

Giao thức giữ như 3.6: MLP 2 lớp ẩn x 128 ReLU, Adam mặc định, batch 16, 10 epoch; split train/test gốc của UCR. Mỗi chuỗi dài L = 1 vector L chiều.

## Bảng chính (10 epoch, mixup α = 1)

### Tiền xử lý: raw

Dữ liệu UCR đã được z-normalize theo từng chuỗi từ nguồn; nhóm không chuẩn hóa thêm, nên không có bản standardized riêng.

| Dataset | ERM (nhóm) | mixup (nhóm) | 1-NN ED / DTW (UCR) | Δ mixup-ERM [CI 95%] | p | W/T/L | Đoán lớp đông nhất |
|---|---|---|---|---|---|---|---|
| ECG200 | 15.0 ± 1.2 | 14.6 ± 1.0 | 12.0 / 12.0 | -0.40 [-1.17, +0.37] | 0.269 | 3/6/1 | 36.0 |
| ECG5000 | 6.0 ± 0.1 | 5.9 ± 0.1 | 7.5 / 7.5 | -0.11 [-0.27, +0.06] | 0.178 | 7/0/3 | 41.6 |
| FordA | 23.8 ± 1.1 | 23.4 ± 1.5 | 33.5 / 30.9 | -0.34 [-1.67, +0.99] | 0.576 | 6/0/4 | 48.4 |

mixup tốt hơn có ý nghĩa (CI 95% < 0) trên 0/3 bộ; tệ hơn có ý nghĩa trên 0/3 bộ (ở UCI bài báo: tốt hơn trên 4/6 bộ, không bộ nào tệ hơn).

W/T/L: số seed mà mixup thắng / hòa / thua ERM (cùng seed = cùng khởi tạo và thứ tự batch).

## Điểm thưởng: quét α (raw, 10 epoch, 10 seed); cột 0 = ERM

| dataset | 0 | 0.1 | 0.2 | 0.4 | 1 | 2 |
|---|---|---|---|---|---|---|
| ECG200 | 15.00 | 14.50 | 14.60 | 14.10 | 14.60 | 15.10 |
| ECG5000 | 5.97 | 5.78 | 5.83 | 5.90 | 5.87 | 5.94 |
| FordA | 23.79 | 23.23 | 22.86 | 22.32 | 23.45 | 23.18 |

α có lỗi trung bình thấp nhất (chỉ để tham khảo: chọn trên tập test, chênh lệch thường nhỏ hơn CI): ECG200=0.4, ECG5000=0.1, FordA=0.4

Δ mixup - ERM theo α, ghép theo seed, [CI 95%] và p (t ghép cặp):

| dataset | α=0.1 | α=0.2 | α=0.4 | α=1 | α=2 |
|---|---|---|---|---|---|
| ECG200 | -0.50 [-1.34, +0.34], p=0.213 | -0.40 [-1.17, +0.37], p=0.269 | **-0.90 [-1.61, -0.19]**, p=0.019 | -0.40 [-1.17, +0.37], p=0.269 | +0.10 [-1.31, +1.51], p=0.876 |
| ECG5000 | **-0.20 [-0.29, -0.11]**, p=0.001 | -0.15 [-0.32, +0.03], p=0.093 | -0.07 [-0.22, +0.08], p=0.325 | -0.11 [-0.27, +0.06], p=0.178 | -0.04 [-0.16, +0.08], p=0.496 |
| FordA | -0.56 [-1.24, +0.12], p=0.094 | **-0.92 [-1.70, -0.15]**, p=0.024 | **-1.47 [-2.44, -0.50]**, p=0.008 | -0.34 [-1.67, +0.99], p=0.576 | -0.61 [-1.65, +0.44], p=0.221 |

In đậm: CI 95% không chứa 0 (4/15 cấu hình). Nếu hiệu chỉnh Bonferroni cho 15 phép kiểm định thì ngưỡng p là 0.0033.

## Điểm thưởng: khoảng cách tổng quát hóa theo α (raw, 10 epoch, 10 seed)

| dataset | đại lượng | 0 | 0.1 | 0.2 | 0.4 | 1 | 2 |
|---|---|---|---|---|---|---|---|
| ECG200 | lỗi train | 7.10 | 7.40 | 7.20 | 7.80 | 9.10 | 10.10 |
| ECG200 | test - train | 7.90 | 7.10 | 7.40 | 6.30 | 5.50 | 5.00 |
| ECG5000 | lỗi train | 2.58 | 2.72 | 2.84 | 2.98 | 3.10 | 3.34 |
| ECG5000 | test - train | 3.39 | 3.06 | 2.99 | 2.92 | 2.77 | 2.60 |
| FordA | lỗi train | 3.03 | 2.75 | 3.22 | 4.07 | 6.36 | 8.28 |
| FordA | test - train | 20.76 | 20.48 | 19.64 | 18.25 | 17.08 | 14.90 |

`test - train` = lỗi test - lỗi train (lớn = overfit nhiều). Cột 0 = ERM.

## Điểm thưởng: huấn luyện 100 epoch (raw, 3 seed): ERM vs mixup α=1 tại epoch 10 và epoch cuối

| dataset | epoch | erm | mixup | delta | erm_gap | mixup_gap |
|---|---|---|---|---|---|---|
| ECG200 | 10 | 14.67 | 14.67 | +0.00 | 6.00 | 4.33 |
| ECG200 | 100 | 10.33 | 11.00 | +0.67 | 10.33 | 11.00 |
| ECG5000 | 10 | 5.88 | 5.83 | -0.05 | 3.35 | 2.76 |
| ECG5000 | 100 | 7.10 | 6.42 | -0.68 | 7.10 | 5.42 |
| FordA | 10 | 23.13 | 23.86 | +0.73 | 20.23 | 17.41 |
| FordA | 100 | 21.36 | 16.79 | -4.57 | 21.36 | 16.77 |

`*_gap` = lỗi test - lỗi train (lớn = overfit nhiều). delta = mixup - erm (âm = mixup tốt hơn).

## Không có trong phần này (khác thư mục 3.6 UCI)

- Bản tiền xử lý standardized: dữ liệu UCR đã chuẩn hóa sẵn theo từng chuỗi.

## Ghi chú dữ liệu

Tải tay `ECG200.zip`, `ECG5000.zip`, `FordA.zip` từ `timeseriesclassification.com/aeon-toolkit/` bằng trình duyệt (tải bằng code bị HTTP 403), upload thành Kaggle Dataset. Kích thước train/test, độ dài và số lớp khớp DataSummary.csv của UCR. Môi trường: Kaggle CPU, Python 3.13, torch 2.11.0+cpu.
