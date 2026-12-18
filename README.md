# Khai Phá Dữ Liệu Bán Hàng Ô Tô Bằng Cây Quyết Định (CART)

**Đề tài tiểu luận:** *Ứng dụng Cây quyết định trong dự đoán doanh số và đánh giá hiệu suất bán hàng của nhân viên trên bộ dữ liệu giao dịch ô tô quy mô lớn*  
**Học phần:** Kho dữ liệu và Khai phá dữ liệu — *Phần Khai phá dữ liệu*

---

## 1. Giới thiệu tổng quan

Dự án xây dựng quy trình **Khai phá dữ liệu (Data Mining)** hoàn chỉnh từ khâu khảo sát, thẩm định chất lượng dữ liệu, làm sạch đồng nhất theo chu kỳ thời gian 12 tháng, trích xuất đặc trưng hai giai đoạn (`H1 -> H2`), huấn luyện & đánh giá chéo mô hình **Cây quyết định (`DecisionTreeRegressor` & `DecisionTreeClassifier`)**, cắt tỉa hậu nghiệm (`Cost-Complexity Pruning`), rút trích tập luật `IF–THEN` tiếng Việt đến xếp hạng hiệu suất KPI.

### Điểm nổi bật về phương pháp luận trong nhánh chuẩn hóa
- **Làm sạch đồng nhất chu kỳ 12 tháng (`05/2022 – 04/2023`):** Loại bỏ nhất quán ngày lẻ `2023-05-01` (`6.839` giao dịch) trên mọi bảng hạ nguồn, giữ lại **2.493.161 giao dịch sạch** (`518.028` định danh nhân viên, tối đa đúng 12 tháng hoạt động).
- **Thẩm định chất lượng dữ liệu giả lập (Synthetic Benchmark Audit):** Tự động phát hiện cấu trúc tổ hợp Đề-các $5 \times 5 = 25$ cặp `Car Make – Car Model` (`20,00%` cặp hãng–dòng chuẩn thực tế, `80,00%` cặp ghép chéo ngẫu nhiên) và hiện tượng gộp trùng họ tên phổ biến khi thiếu `Salesperson_ID`.
- **Đánh giá khách quan không rò rỉ tập kiểm thử:** Chọn siêu tham số bằng **5-Fold Cross-Validation** trên tập `Train`, đối sánh trực tiếp với mô hình cơ sở (**Baseline OLS 1 biến** & **DummyRegressor**).
- **Đối chứng chống rò rỉ công thức (Anti-Target-Leakage):** Tách bạch kịch bản **Dự báo không rò rỉ** (ẩn `Commission Rate`, đạt ngưỡng lý thuyết $R^2 = 0{,}6083$) với kịch bản **Kiểm thử xấp xỉ hàm nhân $P \times R$** ($R^2 = 0{,}9997$).
- **Cô lập biến thực nghiệm & Cắt tỉa cây (`ccp_alpha`):** Thiết kế 5 thực nghiệm phân lớp cô lập từng siêu tham số (`max_depth`, `criterion`) và chứng minh cắt tỉa hậu nghiệm rút gọn cây 8 lá về cây tối giản **2 lá** mà giữ nguyên độ chính xác **79,27%**.
- **Hỗ trợ song song Weka & Python:** Tích hợp sẵn tệp chuẩn [`data/weka/salesperson_h1_h2_active_5k.arff`](data/weka/salesperson_h1_h2_active_5k.arff) (`5.000` mẫu phân tầng) để nạp trực tiếp vào **Weka Explorer** (`J48` / `REPTree`).

---

## 2. Cấu trúc thư mục chuẩn hóa

```text
kho-du-lieu/
├── README.md                          # Tài liệu hướng dẫn tổng quan dự án
├── requirements.txt                   # Danh sách thư viện Python cần thiết
├── .gitignore                         # Bỏ qua tệp trung gian dung lượng lớn (bảo vệ quota Git LFS)
├── .gitattributes                     # Chỉ dùng Git LFS cho dữ liệu thô data/raw/*.csv
├── data/
│   ├── raw/
│   │   └── car_sales_data.csv         # Bộ dữ liệu gốc từ Kaggle (2.500.000 dòng, 223,29 MB - Git LFS)
│   ├── processed/                     # Dữ liệu trung gian sinh tự động bởi bước 03 (.gitignore)
│   └── weka/
│       └── salesperson_h1_h2_active_5k.arff  # Tệp ARFF chuẩn chạy trực tiếp trên phần mềm Weka
├── code/
│   ├── 01_check_data.py               # Kiểm tra tệp dữ liệu gốc và cấu trúc cột
│   ├── 02_dataset_statistics.py       # Thống kê mô tả theo chunk & kiểm định chất lượng dữ liệu
│   ├── 03_preprocess_and_feature_engineering.py # Làm sạch 12 tháng, trích xuất 16 đặc trưng H1->H2 & xuất ARFF
│   ├── 04_decision_tree_sales_prediction.py     # Hồi quy doanh số H2 (Baseline + 5-fold CV) & đối chứng hoa hồng
│   ├── 05_decision_tree_performance_classification.py # Phân lớp hiệu suất 2 lớp & 3 lớp (cô lập tham số & ccp_alpha)
│   ├── 06_salesperson_performance_ranking.py    # Chuẩn hóa phân vị và xếp hạng Điểm KPI tổng hợp
│   ├── 07_visualize_results.py        # Xuất 7 biểu đồ trực quan hóa PNG (300 DPI)
│   └── 08_final_project_check.py      # Kiểm thử tự động cấu trúc, số liệu và tính toàn vẹn phương pháp
├── results/                           # Toàn bộ bảng kết quả CSV (plain-text), tập luật và 7 biểu đồ PNG
└── report/
    ├── TIEU_LUAN_KHAI_PHA_DU_LIEU.md  # Báo cáo tiểu luận hoàn chỉnh theo 5 mục đề cương
    └── BAO_CAO_KET_QUA.md             # Báo cáo tóm tắt kết quả thực nghiệm
```

---

## 3. Hướng dẫn cài đặt và chạy chương trình

### Yêu cầu môi trường
- **Python:** `>= 3.10` (đã kiểm thử tương thích tới Python `3.14`)
- **Git LFS:** Dùng để tải tệp dữ liệu gốc `data/raw/car_sales_data.csv` khi clone.

```bash
pip install -r requirements.txt
```

### Thực thi toàn bộ quy trình 8 bước
Chạy lần lượt từ thư mục gốc của dự án:

```bash
python code/01_check_data.py
python code/02_dataset_statistics.py
python code/03_preprocess_and_feature_engineering.py
python code/04_decision_tree_sales_prediction.py
python code/05_decision_tree_performance_classification.py
python code/06_salesperson_performance_ranking.py
python code/07_visualize_results.py
python code/08_final_project_check.py
```

---

## 4. Tóm tắt kết quả thực nghiệm chính

| Bài toán thực nghiệm | Mô hình tiêu biểu | Kết quả trên tập kiểm thử (Test) | Ghi chú phương pháp luận |
| :--- | :--- | :--- | :--- |
| **Dự báo doanh số H2** *(Cây hồi quy 16 biến)* | `TN2` (`max_depth=5`, chọn qua 5-Fold CV) | `Test R² = 0,8933` \| `MAE = $45.471,05` | Tốt nhất trong các cây CART; `TN3` (`depth=10`) bị quá khớp (`Test R² = 0,8892`). |
| **Baseline tham chiếu H2** *(Hồi quy tuyến tính 1 biến)* | `Baseline_OLS` (`h1_so_xe`) | `Test R² = 0,9014` \| `MAE = $44.795,00` | Minh chứng quan hệ tuyến tính của kỳ vọng tổng Poisson trên đuôi phân phối dài. |
| **Dự báo hoa hồng giao dịch** *(Không rò rỉ công thức)* | `TN1_NoLeakage` (`max_depth=4`, ẩn `% Rate`) | `Test R² = 0,6083` \| `MAE = $745,52` | Đạt sát ngưỡng phương sai lý thuyết ($0{,}6076$); `depth=12` quá khớp còn `0,5762`. |
| **Phân loại hiệu suất 2 lớp** *(Cao $\ge \$150\text{k}$ vs Bình thường)* | `TN1` (8 lá) & `TN5_Pruned` (`ccp_alpha=0.02`, **2 lá**) | `Accuracy = 79,27%` \| `F1-macro = 0,7788` | Cây 2 lá giữ nguyên 100% độ chính xác phân lớp; cây 8 lá nâng `ROC-AUC` lên `0,8457`. |
| **Phân loại hiệu suất 3 lớp** *(Thấp / Trung bình / Cao)* | `TN5_Pruned` (`ccp_alpha=0.002`, **5 lá**) | `F1-macro = 0,5656` \| `F1-weighted = 0,5829` | Cắt tỉa hậu nghiệm cải thiện `F1-macro` vượt tất cả các cây không cắt tỉa (`TN1–TN4`). |

Xem chi tiết toàn văn bài tiểu luận tại [`report/TIEU_LUAN_KHAI_PHA_DU_LIEU.md`](report/TIEU_LUAN_KHAI_PHA_DU_LIEU.md) và bản tóm tắt tại [`report/BAO_CAO_KET_QUA.md`](report/BAO_CAO_KET_QUA.md).
