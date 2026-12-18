# BÁO CÁO TÓM TẮT KẾT QUẢ KHAI PHÁ DỮ LIỆU BÁN HÀNG Ô TÔ

## 1. Tổng quan & Kiểm định chất lượng dữ liệu (`data/raw/car_sales_data.csv`)
- **Quy mô tập gốc:** `2.500.000` giao dịch bán xe (`9` thuộc tính, dung lượng `223,29 MB`), `0` giá trị khuyết thiếu, `0` dòng trùng lặp toàn cục ([`results/dataset_summary.csv`](../results/dataset_summary.csv)).
- **Làm sạch đồng nhất chu kỳ 12 tháng (`2022-05-01` – `2023-04-30`):** Loại bỏ nhất quán ngày lẻ `2023-05-01` (`6.839` giao dịch) trên toàn bộ các bảng phân tích hạ nguồn, thu được **2.493.161 giao dịch sạch** của **518.028 định danh nhân viên** (số tháng hoạt động tối đa đúng `12` tháng — [`results/preprocessing_summary.csv`](../results/preprocessing_summary.csv)).
- **Phát hiện kiểm định dữ liệu giả lập (EDA Audit):** Kiểm tra chéo `Car Make` $\times$ `Car Model` ([`results/make_model_validity_audit.csv`](../results/make_model_validity_audit.csv)) phát hiện $5 \times 5 = 25$ tổ hợp phân bố đều (`20,00%` cặp hãng–dòng khớp thực tế, `80,00%` cặp ghép chéo ngẫu nhiên) và định danh `Salesperson` sinh theo phân phối họ tên `Faker` không kèm khóa `ID`, cùng đẳng thức kế toán `Commission Earned = round(Sale Price * Commission Rate, 2)`.

## 2. Thiết kế thực nghiệm & Tích hợp Weka + Python
- **Phân chia chống rò rỉ thời gian:** Kỳ **H1** (`05/2022–10/2022`, `1.257.680` giao dịch) trích xuất **16 đặc trưng đầu vào** cho `372.619` nhân viên; kỳ **H2** (`11/2022–04/2023`, `1.235.481` giao dịch) tạo nhãn mục tiêu.
- **Chọn mô hình khách quan:** Mọi siêu tham số được chọn bằng **5-Fold Cross-Validation trên tập Train** (không rò rỉ tập Test).
- **Tệp chuẩn cho Weka Explorer:** Xuất sẵn mẫu phân tầng [`data/weka/salesperson_h1_h2_active_5k.arff`](../data/weka/salesperson_h1_h2_active_5k.arff) (`5.000` nhân viên hoạt động thường xuyên) để chạy trực tiếp `trees.J48` và `trees.REPTree`.

## 3. Kết quả Cây quyết định hồi quy (`DecisionTreeRegressor`)

### 3.1. Dự đoán doanh số nhân viên giai đoạn H2 ([`results/dt_regressor_comparison.csv`](../results/dt_regressor_comparison.csv))
| Mô hình / Thực nghiệm | Số lá | 5-Fold CV $R^2$ | Train $R^2$ | Test $R^2$ | Test MAE (USD) | Test RMSE (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline_Mean (`DummyRegressor`)** | 1 | 0,0000 | 0,0000 | -0,0001 | \$96.933,41 | \$232.428,84 |
| **Baseline_OLS (`1 biến h1_so_xe`)** | — | **0,8980** | 0,8990 | **0,9014** | **\$44.795,00** | **\$72.976,77** |
| **TN1 (`max_depth=3`)** | 8 | 0,8390 | 0,8461 | 0,8600 | \$50.790,19 | \$86.975,95 |
| **TN2 (`max_depth=5` — Cây tốt nhất)** | 29 | **0,8841** | 0,8911 | **0,8933** | **\$45.471,05** | **\$75.927,99** |
| **TN3 (`max_depth=10` — Quá khớp)** | 537 | 0,8834 | 0,9069 | 0,8892 | \$45.966,52 | \$77.371,86 |

### 3.2. Đối chứng dự báo hoa hồng giao dịch ([`results/dt_transaction_commission_comparison.csv`](../results/dt_transaction_commission_comparison.csv))
- **Kịch bản Không rò rỉ (ẩn `Commission Rate`):** `TN1_NoLeakage` (`max_depth=4`) đạt **`Test R² = 0,6083`** (khớp giới hạn phương sai lý thuyết $0{,}6076$), trong khi cây sâu `max_depth=12` bị quá khớp làm `Test R²` giảm xuống `0,5762`.
- **Kịch bản Kiểm thử xấp xỉ hàm nhân $P \times R$ (có `Commission Rate`):** `TN3_FormulaApprox` (`max_depth=12`, 4.089 lá) đạt `Test R² = 0,9997`, `MAE = $20,31` (chỉ dùng để minh họa toán học xấp xỉ bề mặt phi tuyến, không dùng cho dự báo nghiệp vụ).

## 4. Kết quả Cây quyết định phân lớp hiệu suất (`DecisionTreeClassifier`)
Thực hiện trên **116.120 nhân viên hoạt động thường xuyên** (`h1_so_xe >= 3`) với thiết kế cô lập từng siêu tham số và cắt tỉa hậu nghiệm `ccp_alpha` ([`results/dt_classifier_comparison.csv`](../results/dt_classifier_comparison.csv)):

| Thực nghiệm | Cấu hình | Số lá | 5-Fold CV F1 | Test Accuracy | Test F1-macro | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TN1** | `gini, depth=3` | 8 | 0,7761 | **79,27%** | **0,7788** | 0,8457 |
| **TN2** | `gini, depth=5` | 29 | **0,7763** | 79,25% | 0,7787 | **0,8470** |
| **TN3** | `gini, depth=8` | 138 | 0,7736 | 79,06% | 0,7767 | 0,8434 |
| **TN4** | `entropy, depth=5` | 30 | 0,7761 | 79,25% | 0,7787 | 0,8463 |
| **TN5_Pruned** | `gini, ccp_alpha=0,02` | **2** | 0,7761 | **79,27%** | **0,7788** | 0,7724 |

- **Phân loại 3 lớp (`Thấp / Trung bình / Cao` — [`results/dt_classifier_3class_comparison.csv`](../results/dt_classifier_3class_comparison.csv)):** Mô hình cắt tỉa **`TN5_Pruned` (`ccp_alpha=0,002`, 5 lá)** đạt hiệu quả cao nhất với **`CV F1-macro = 0,5670`**, **`Test F1-macro = 0,5656`** và **`F1-weighted = 0,5829`** (vượt mọi cây không cắt tỉa `TN1–TN4`).

## 5. Xếp hạng KPI 12 tháng chuẩn ([`results/performance_tier_summary.csv`](../results/performance_tier_summary.csv))
Đánh giá trên **121.435 nhân viên bán $\ge 5$ xe/năm**, sắp xếp đơn điệu nghiêm ngặt theo **Điểm KPI tổng hợp**:
- **Xuất sắc (10,0% – 12.144 NV):** TB `61,18` xe/năm, `\$1.840.436,92` doanh số, Điểm KPI TB `94,84` (Hạng #1: *Michael Smith* — `1.227` xe, `\$36,73M`, `12` tháng hoạt động, Điểm KPI `99,59`).
- **Khá (25,0% – 30.358 NV):** TB `17,18` xe/năm, `\$518.622,86` doanh số, Điểm KPI TB `77,16`.
- **Trung bình (35,0% – 42.503 NV):** TB `8,51` xe/năm, `\$257.910,19` doanh số, Điểm KPI TB `46,81`.
- **Cần cải thiện (30,0% – 36.430 NV):** TB `5,49` xe/năm, `\$157.867,64` doanh số, Điểm KPI TB `16,15`.
