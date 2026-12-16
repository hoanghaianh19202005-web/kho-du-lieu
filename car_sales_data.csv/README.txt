                 DỰ ÁN KHAI PHÁ DỮ LIỆU BÁN HÀNG Ô TÔ

1. THÔNG TIN ĐỀ TÀI

Tên đề tài:
Ứng dụng cây quyết định trong dự đoán doanh số và đánh giá hiệu suất
bán hàng của nhân viên tại đại lý ô tô.

Bộ dữ liệu: Car Sales Data (car_sales_data.csv - 2.500.000 giao dịch).

Ngôn ngữ lập trình: Python 3.14.

Phương pháp khai phá: Cây quyết định (Decision Tree Regressor & Classifier).

2. MỤC TIÊU ĐỀ TÀI

- Khảo sát và thống kê mô tả dữ liệu giao dịch bán xe ô tô.
- Thực hiện tiền xử lý, làm sạch, lấy mẫu dữ liệu và trích xuất đặc trưng
  nhân viên theo 2 giai đoạn thời gian H1 (6 tháng đầu) -> H2 (6 tháng cuối).
- Áp dụng DecisionTreeRegressor để dự đoán doanh số bán hàng giai đoạn sau
  của nhân viên và dự đoán hoa hồng giao dịch.
- Áp dụng DecisionTreeClassifier để phân loại và đánh giá hiệu suất bán hàng
  của nhân viên tại đại lý.
- So sánh kết quả qua các bộ siêu tham số thực nghiệm (TN1, TN2, TN3).
- Rút trích tập luật IF-THEN, xếp hạng KPI nhân viên và trực quan hóa kết quả.

3. MÔI TRƯỜNG VÀ THƯ VIỆN SỬ DỤNG

Ngôn ngữ lập trình:
- Python 3.14

Các thư viện:
- pandas: Đọc, tiền xử lý và tổng hợp dữ liệu theo chunk.
- numpy: Hỗ trợ tính toán số học.
- scikit-learn: Huấn luyện và đánh giá DecisionTreeRegressor, DecisionTreeClassifier.
- matplotlib: Trực quan hóa kết quả và vẽ sơ đồ cây quyết định.

4. CẤU TRÚC THƯ MỤC DỰ ÁN

CAR_SALES_DECISION_TREE/
|
|-- car_sales_data.csv       Dữ liệu giao dịch bán hàng ô tô ban đầu (223,29 MB)
|-- data/
|   |-- processed/           Dữ liệu sau tiền xử lý và tổng hợp đặc trưng
|       |-- sampled_transactions.csv
|       |-- salesperson_h1_h2_features.csv
|       |-- salesperson_kpi_summary.csv
|       |-- preprocessing_summary.csv
|
|-- code/                    Các chương trình Python
|   |-- 01_check_data.py
|   |-- 02_dataset_statistics.py
|   |-- 03_preprocess_and_feature_engineering.py
|   |-- 04_decision_tree_sales_prediction.py
|   |-- 05_decision_tree_performance_classification.py
|   |-- 06_salesperson_performance_ranking.py
|   |-- 07_visualize_results.py
|   |-- 08_final_project_check.py
|
|-- results/                 Bảng kết quả CSV, tập luật và 7 biểu đồ PNG
|
|-- report/                  Báo cáo tổng kết kết quả
|   |-- BAO_CAO_KET_QUA.md
|
|-- README.txt               Tài liệu hướng dẫn dự án

5. THÔNG TIN DỮ LIỆU

Nguồn dữ liệu: car_sales_data.csv (từ 2022-05-01 đến 2023-05-01).

Các thông số dữ liệu:
- Tổng số giao dịch gốc: 2.500.000 (0 giá trị thiếu, 0 dòng trùng lặp).
- Số thuộc tính gốc: 9 (Date, Salesperson, Customer Name, Car Make, Car Model,
  Car Year, Sale Price, Commission Rate, Commission Earned).
- Tổng số nhân viên duy nhất: 518.657.
- Tập mẫu giao dịch đại diện: 100.000 giao dịch (random_state = 42).
- Tập dữ liệu H1 -> H2: 372.619 nhân viên (trong đó 116.120 nhân viên hoạt động
  thường xuyên có từ 3 xe trở lên trong H1).
- Số nhân viên trong bảng xếp hạng KPI (>= 5 xe/năm): 121.745.

6. CẤU HÌNH THỰC NGHIỆM

A. Dự đoán doanh số H2 (DecisionTreeRegressor):
- TN1: max_depth = 3,  min_samples_leaf = 50, min_samples_split = 100
- TN2: max_depth = 5,  min_samples_leaf = 20, min_samples_split = 40
- TN3: max_depth = 10, min_samples_leaf = 5,  min_samples_split = 10

B. Đánh giá hiệu suất nhân viên (DecisionTreeClassifier - 2 lớp & 3 lớp):
- TN1: criterion = gini,    max_depth = 3, min_samples_leaf = 50
- TN2: criterion = gini,    max_depth = 5, min_samples_leaf = 30
- TN3: criterion = entropy, max_depth = 8, min_samples_leaf = 20

7. KẾT QUẢ KHAI PHÁ

A. Dự đoán doanh số H2 (Test R² / MAE / RMSE):
- TN1: R² = 0.8600 | MAE = $50,790.19 | RMSE = $86,975.95
- TN2: R² = 0.8933 | MAE = $45,471.05 | RMSE = $75,927.99 (Tốt nhất)
- TN3: R² = 0.8892 | MAE = $45,966.52 | RMSE = $77,371.86

B. Phân loại 2 lớp hiệu suất (Hiệu suất cao >= $150,000 vs Bình thường):
- TN1: Accuracy = 79.27% | F1-macro = 0.7788 | ROC-AUC = 0.8457 (Tốt nhất F1)
- TN2: Accuracy = 79.26% | F1-macro = 0.7787 | ROC-AUC = 0.8470
- TN3: Accuracy = 79.13% | F1-macro = 0.7769 | ROC-AUC = 0.8437

C. Phân loại 3 lớp hiệu suất (Thấp / Trung bình / Cao):
- TN1: Accuracy = 57.62% | F1-macro = 0.5554
- TN2: Accuracy = 57.63% | F1-macro = 0.5558 (Tốt nhất)
- TN3: Accuracy = 57.28% | F1-macro = 0.5501

8. CÁC TỆP KẾT QUẢ QUAN TRỌNG

- dataset_summary.csv, missing_values.csv, monthly_sales_summary.csv,
  make_model_summary.csv: Thống kê mô tả toàn bộ dữ liệu.
- dt_regressor_comparison.csv: So sánh 3 thực nghiệm dự đoán doanh số H2.
- dt_transaction_commission_comparison.csv: Dự đoán hoa hồng giao dịch (R² tới 0.9997).
- dt_regressor_feature_importance.csv, dt_classifier_feature_importance.csv:
  Mức độ quan trọng của 16 đặc trưng.
- dt_classifier_comparison.csv, dt_classifier_3class_comparison.csv:
  So sánh 3 thực nghiệm phân loại hiệu suất 2 lớp và 3 lớp.
- confusion_matrix_2class.csv, confusion_matrix_3class.csv,
  classification_report_2class.csv, classification_report_3class.csv.
- decision_tree_rules_vi.csv, decision_tree_rules_vi.txt:
  Tập luật IF-THEN bằng tiếng Việt rút trích từ cây quyết định.
- top20_salespersons.csv, performance_tier_summary.csv,
  salesperson_evaluation_vi.csv: Xếp hạng và đánh giá hiệu suất nhân viên.
- Bieu_do_1 .. Bieu_do_7 (.png): 7 biểu đồ trực quan hóa trong results/.

9. HƯỚNG DẪN CHẠY CHƯƠNG TRÌNH

Mở PowerShell tại thư mục gốc của dự án (f:\dowload\car_sales_data.csv).

Lần lượt thực hiện các lệnh sau để chạy lại toàn bộ quy trình:

Bước 1. Kiểm tra dữ liệu gốc:
python code\01_check_data.py

Bước 2. Thống kê mô tả dữ liệu:
python code\02_dataset_statistics.py

Bước 3. Tiền xử lý và trích xuất đặc trưng:
python code\03_preprocess_and_feature_engineering.py

Bước 4. Huấn luyện mô hình dự đoán doanh số (Regressor):
python code\04_decision_tree_sales_prediction.py

Bước 5. Huấn luyện mô hình đánh giá hiệu suất (Classifier):
python code\05_decision_tree_performance_classification.py

Bước 6. Đánh giá KPI và xếp hạng nhân viên:
python code\06_salesperson_performance_ranking.py

Bước 7. Tạo 7 biểu đồ trực quan hóa:
python code\07_visualize_results.py

Bước 8. Kiểm tra tổng thể dự án:
python code\08_final_project_check.py

10. KẾT QUẢ KIỂM TRA TỔNG THỂ

- Tổng số mục kiểm tra: 53.
- Số mục đạt: 53.
- Số lỗi: 0.
- Số cảnh báo: 0.

Kết luận:
Tất cả 53 mục kiểm tra tự động đều đạt yêu cầu.

                    KẾT THÚC README
