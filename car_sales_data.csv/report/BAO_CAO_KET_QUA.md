# BÁO CÁO KẾT QUẢ: ỨNG DỤNG CÂY QUYẾT ĐỊNH TRONG DỰ ĐOÁN DOANH SỐ VÀ ĐÁNH GIÁ HIỆU SUẤT BÁN HÀNG CỦA NHÂN VIÊN TẠI ĐẠI LÝ Ô TÔ

## 1. Tổng quan dữ liệu (`car_sales_data.csv`)
- **Số bản ghi:** 2.500.000 giao dịch bán xe (9 thuộc tính, dung lượng 223,29 MB).
- **Chất lượng dữ liệu:** Không có giá trị thiếu (0 null), không có bản ghi trùng lặp (0 duplicate).
- **Khoảng thời gian:** Từ `2022-05-01` đến `2023-05-01` (gồm 12 tháng đầy đủ 05/2022–04/2023 và ngày 01/05/2023).
- **Quy mô:** 518.657 nhân viên bán hàng, 518.251 khách hàng, 5 hãng xe (Chevrolet, Ford, Honda, Nissan, Toyota), 5 dòng xe (Altima, Civic, Corolla, F-150, Silverado), đời xe 2010–2022.
- **Tổng doanh thu toàn kỳ:** \$75.030.446.855,00 (giá bán trung bình \$30.012,18/xe; tổng hoa hồng \$7.502.513.342,16).

## 2. Thiết kế bài toán & Tiền xử lý
Để tránh rò rỉ dữ liệu (data leakage) khi dự báo tương lai và đánh giá nhân viên một cách khách quan, bộ dữ liệu được tách thành 2 giai đoạn 6 tháng đầy đủ:
- **Giai đoạn H1 (`2022-05-01` – `2022-10-31`):** 1.257.680 giao dịch, trích xuất **16 đặc trưng hành vi bán hàng** của 372.619 nhân viên (số xe bán, tổng doanh số, giá bán TB/max/std, tỷ lệ hoa hồng TB, tổng hoa hồng, số tháng hoạt động, độ đa dạng hãng/dòng xe, tỷ lệ bán cuối tuần, tỷ lệ xe đời mới $\ge 2018$, tỷ lệ xe giá cao $\ge \$40.000$, doanh số 3 tháng đầu/sau và tăng trưởng nội kỳ).
- **Giai đoạn H2 (`2022-11-01` – `2023-04-30`):** 1.235.481 giao dịch, làm nhãn mục tiêu dự đoán doanh số (`h2_doanh_so`) và phân loại hiệu suất (`h2_hieu_suat_2lop`, `h2_hieu_suat_3lop`).
- Song song lấy mẫu ngẫu nhiên **100.000 giao dịch** (`random_state=42`) để kiểm chứng khả năng học quan hệ phi tuyến của Cây quyết định đối với tiền hoa hồng (`Commission Earned`).

## 3. Kết quả mô hình Cây quyết định dự đoán doanh số (`DecisionTreeRegressor`)

### 3.1. Dự đoán doanh số nhân viên giai đoạn H2 từ dữ liệu H1
(Tập huấn luyện: 298.095 nhân viên | Tập kiểm thử: 74.524 nhân viên)

| Thực nghiệm | `max_depth` | `min_samples_leaf` | Số lá | Train $R^2$ | Test $R^2$ | Test MAE (USD) | Test RMSE (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TN1** | 3 | 50 | 8 | 0.8461 | 0.8600 | \$50.790,19 | \$86.975,95 |
| **TN2 (Tốt nhất)** | 5 | 20 | 29 | 0.8911 | **0.8933** | **\$45.471,05** | **\$75.927,99** |
| **TN3** | 10 | 5 | 537 | 0.9069 | 0.8892 | \$45.966,52 | \$77.371,86 |

**Nhận xét:** Mô hình **TN2** (`max_depth=5`) đạt hiệu năng tổng quát hóa tốt nhất với $R^2 = 0.8933$ trên tập kiểm thử. Khi tăng độ sâu lên 10 (TN3, 537 lá), Train $R^2$ tăng lên 0.9069 nhưng Test $R^2$ giảm xuống 0.8892 — minh họa rõ hiện tượng quá khớp (overfitting) khi cây quá sâu. Các đặc trưng quan trọng nhất là **Số xe bán H1 (93,23%)**, **Doanh số 3 tháng sau H1 (4,55%)** và **Tổng hoa hồng H1 (1,27%)**.

### 3.2. Dự đoán hoa hồng giao dịch (`Commission Earned`) trên mẫu 100.000 giao dịch
| Thực nghiệm | `max_depth` | Số lá | Train $R^2$ | Test $R^2$ | Test MAE (USD) | Test RMSE (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TN1** | 4 | 16 | 0.9384 | 0.9378 | \$296,51 | \$368,52 |
| **TN2** | 7 | 128 | 0.9924 | 0.9921 | \$104,91 | \$131,60 |
| **TN3** | 12 | 4090 | 0.9998 | **0.9997** | **\$20,21** | **\$25,69** |

## 4. Kết quả Cây quyết định đánh giá hiệu suất nhân viên (`DecisionTreeClassifier`)
Thực hiện trên **116.120 nhân viên hoạt động thường xuyên** trong H1 (`h1_so_xe >= 3`).

### 4.1. Phân loại 2 lớp (`Hiệu suất cao` $\ge \$150.000$ vs `Bình thường`)
| Thực nghiệm | Tiêu chuẩn | `max_depth` | Số lá | Test Accuracy | Precision (Cao) | Recall (Cao) | F1-macro | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TN1 (Tốt nhất F1)** | `gini` | 3 | 8 | **79,27%** | 80,81% | 65,46% | **0,7788** | 0,8457 |
| **TN2** | `gini` | 5 | 32 | 79,26% | 80,84% | 65,42% | 0,7787 | **0,8470** |
| **TN3** | `entropy` | 8 | 144 | 79,13% | 80,96% | 64,84% | 0,7769 | 0,8437 |

### 4.2. Phân loại 3 lớp (`Thấp` / `Trung bình` / `Cao`)
- **TN1 (`gini, depth=3`):** Test Accuracy = 57,62%, F1-macro = 0,5554
- **TN2 (`gini, depth=5`):** Test Accuracy = **57,63%**, F1-macro = **0,5558**
- **TN3 (`entropy, depth=8`):** Test Accuracy = 57,28%, F1-macro = 0,5501

### 4.3. Tập luật quyết định tiêu biểu (rút trích từ TN1)
- **Nếu `Số xe bán H1 > 13.50`** $\rightarrow$ Dự đoán **Hiệu suất cao** (10.883 mẫu huấn luyện, độ tin cậy **98,82%**).
- **Nếu `10.50 < Số xe bán H1 <= 13.50`** $\rightarrow$ Dự đoán **Hiệu suất cao** (4.945 mẫu, độ tin cậy **88,88%**).
- **Nếu `8.50 < Số xe bán H1 <= 10.50`** $\rightarrow$ Dự đoán **Hiệu suất cao** (5.632 mẫu, độ tin cậy **75,41%**).
- **Nếu `Số xe bán H1 <= 3.50`** $\rightarrow$ Dự đoán **Bình thường** (27.222 mẫu, độ tin cậy **87,98%**).

## 5. Xếp hạng KPI & Khuyến nghị quản trị đại lý
Đánh giá trên **121.745 nhân viên bán $\ge 5$ xe/năm** theo điểm KPI tổng hợp (40% Tổng doanh số + 30% Tổng số xe + 20% Tổng hoa hồng + 10% Số tháng hoạt động):
- **Xuất sắc (10,00% – 12.178 NV):** Trung bình 61,25 xe/năm, \$1.842.616,18 doanh số. Dẫn đầu là **Michael Smith** (1.229 xe, \$36.806.401 doanh số, \$3.658.467,56 hoa hồng).
- **Khá (25,00% – 30.440 NV):** Trung bình 17,19 xe/năm, \$518.971,84 doanh số.
- **Trung bình (35,00% – 42.612 NV):** Trung bình 8,52 xe/năm, \$257.994,10 doanh số.
- **Cần cải thiện (29,99% – 36.515 NV):** Trung bình 5,49 xe/năm, \$157.842,08 doanh số.

**Khuyến nghị:** Đại lý có thể dùng ngưỡng **từ 7 xe/6 tháng (> 1 xe/tháng)** làm chỉ báo sớm để nhận diện nhân viên tiềm năng cao, áp dụng chính sách thưởng bậc thang từ mốc **11–14 xe/6 tháng**, và đào tạo kèm cặp nhóm nhân viên bán dưới 4 xe/6 tháng.
