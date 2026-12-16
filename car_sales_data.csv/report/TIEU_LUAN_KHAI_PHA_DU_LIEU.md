# TIỂU LUẬN MÔN HỌC: KHO DỮ LIỆU VÀ KHAI PHÁ DỮ LIỆU

**Đề tài:** Ứng dụng cây quyết định trong dự đoán doanh số và đánh giá hiệu suất bán hàng của nhân viên tại đại lý ô tô  
**Ngôn ngữ & Công cụ thực nghiệm:** Python 3.14 (`pandas`, `numpy`, `scikit-learn`, `matplotlib`)

---

## 1. Giới thiệu bộ cơ sở dữ liệu (CSDL)

### 1.1. Nguồn gốc và quy mô bộ dữ liệu
Bộ dữ liệu được sử dụng trong đề tài là **Car Sales Data** (`car_sales_data.csv`), thu thập từ nền tảng **Kaggle**. Đây là bộ dữ liệu giao dịch bán lẻ ô tô quy mô lớn, phản ánh hoạt động bán hàng theo từng hóa đơn tại đại lý ô tô trong khoảng thời gian từ **01/05/2022 đến 01/05/2023**.

Các thông số tổng quan của bộ CSDL sau khi khảo sát bằng chương trình [02_dataset_statistics.py](file:///f:/dowload/car_sales_data.csv/code/02_dataset_statistics.py):
- **Số mẫu (bản ghi giao dịch):** **2.500.000** giao dịch.
- **Số thuộc tính:** **9** thuộc tính.
- **Dung lượng tệp:** **223,29 MB** (định dạng CSV).
- **Số lượng thực thể duy nhất:** **518.657** nhân viên bán hàng, **518.251** khách hàng.
- **Tổng doanh thu toàn kỳ:** **\$75.030.446.855,00** (giá bán trung bình **\$30.012,18/xe**).
- **Tổng hoa hồng toàn kỳ:** **\$7.502.513.342,16**.

### 1.2. Mô tả chi tiết các thuộc tính của bộ dữ liệu
Bảng dưới đây mô tả ý nghĩa, kiểu dữ liệu và miền giá trị thực tế của 9 thuộc tính trong `car_sales_data.csv`:

| STT | Tên thuộc tính | Kiểu dữ liệu | Miền giá trị thực tế | Mô tả ý nghĩa |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `Date` | Chuỗi (`str`) | `2022-05-01` – `2023-05-01` | Ngày phát sinh giao dịch bán xe tại đại lý. |
| 2 | `Salesperson` | Chuỗi (`str`) | 518.657 nhân viên duy nhất | Họ tên nhân viên bán hàng thực hiện giao dịch (ví dụ: *Michael Smith*, *Roberto Rose*). |
| 3 | `Customer Name` | Chuỗi (`str`) | 518.251 khách hàng duy nhất | Họ tên khách hàng mua xe. |
| 4 | `Car Make` | Chuỗi (`str`) | 5 hãng: `Chevrolet`, `Ford`, `Honda`, `Nissan`, `Toyota` | Hãng sản xuất của chiếc xe được bán (~500.000 xe/hãng). |
| 5 | `Car Model` | Chuỗi (`str`) | 5 dòng: `Altima`, `Civic`, `Corolla`, `F-150`, `Silverado` | Mẫu xe cụ thể được bán (~500.000 xe/mẫu). |
| 6 | `Car Year` | Số nguyên (`int64`) | `2010` – `2022` (13 đời xe) | Năm sản xuất của xe (trung bình ~`2016`). |
| 7 | `Sale Price` | Số nguyên (`int64`) | `10.000` – `50.000` USD | Giá bán xe thực tế của giao dịch (trung bình `30.012,18` USD). |
| 8 | `Commission Rate` | Số thực (`float64`) | `0,0500` – `0,1500` (5% – 15%) | Tỷ lệ phần trăm hoa hồng áp dụng cho giao dịch (trung bình `0,099988`, tức ~10%). |
| 9 | `Commission Earned` | Số thực (`float64`) | `501,34` – `7.494,53` USD | Tiền hoa hồng thực nhận của nhân viên (`Sale Price * Commission Rate`, TB `3.001,01` USD). |

Thống kê theo thời gian ([monthly_sales_summary.csv](file:///f:/dowload/car_sales_data.csv/results/monthly_sales_summary.csv)) cho thấy trong 12 tháng đầy đủ (`2022-05` đến `2023-04`), doanh số mỗi tháng dao động ổn định từ **\$5,75 tỷ** (tháng 02/2023 có 28 ngày) đến **\$6,39 tỷ** (tháng 12/2022), tương ứng khoảng **191.524 – 212.586 xe/tháng** (xem thêm [Bieu_do_1_Doanh_so_theo_thang.png](file:///f:/dowload/car_sales_data.csv/results/Bieu_do_1_Doanh_so_theo_thang.png)). Riêng ngày `2023-05-01` chỉ ghi nhận 1 ngày (`6.839` giao dịch).

---

## 2. Tiền xử lý dữ liệu

Toàn bộ bước tiền xử lý được cài đặt trong [03_preprocess_and_feature_engineering.py](file:///f:/dowload/car_sales_data.csv/code/03_preprocess_and_feature_engineering.py).

### 2.1. Chọn kỹ thuật lấy mẫu dữ liệu
Do dữ liệu gốc có tới **2.500.000 giao dịch** và bài toán đặt ra hai mục tiêu là **dự đoán doanh số** và **đánh giá hiệu suất nhân viên**, đề tài kết hợp hai kỹ thuật lấy mẫu và phân chia dữ liệu sau:

1. **Lấy mẫu ngẫu nhiên đơn giản (Simple Random Sampling):**
   - Áp dụng cho bài toán dự đoán tiền hoa hồng ở cấp độ giao dịch đơn lẻ (`Commission Earned`).
   - Sử dụng `df.sample(n=100_000, random_state=42)` để rút ra tập mẫu đại diện gồm **100.000 giao dịch** (lưu tại [sampled_transactions.csv](file:///f:/dowload/car_sales_data.csv/data/processed/sampled_transactions.csv)), vừa giữ nguyên phân phối tổng thể, vừa đảm bảo tốc độ huấn luyện và khả năng tái lập kết quả.
2. **Lấy mẫu theo giai đoạn thời gian (Temporal Split) kết hợp chia tập phân tầng (Stratified Holdout 80/20):**
   - Đối với bài toán dự đoán doanh số và đánh giá hiệu suất nhân viên, toàn bộ giao dịch trong 12 tháng đầy đủ được chia thành 2 giai đoạn kế tiếp nhau nhằm **tránh rò rỉ dữ liệu (data leakage)**:
     - **Giai đoạn H1 (`2022-05-01` – `2022-10-31`, 6 tháng đầu):** 1.257.680 giao dịch $\rightarrow$ dùng để tạo biến đầu vào (`X`).
     - **Giai đoạn H2 (`2022-11-01` – `2023-04-30`, 6 tháng cuối):** 1.235.481 giao dịch $\rightarrow$ dùng làm nhãn mục tiêu (`y`).
   - Tập dữ liệu H1 $\rightarrow$ H2 gồm **372.619 nhân viên** ([salesperson_h1_h2_features.csv](file:///f:/dowload/car_sales_data.csv/data/processed/salesperson_h1_h2_features.csv)). Khi đánh giá và phân loại hiệu suất nhân viên, đề tài lọc lấy nhóm **nhân viên hoạt động thường xuyên (`h1_so_xe >= 3`)** gồm **116.120 nhân viên**, sau đó chia `80%` huấn luyện / `20%` kiểm thử (`random_state=42`, có `stratify=y` cho bài toán phân loại để bảo toàn tỷ lệ các lớp hiệu suất).

### 2.2. Làm sạch dữ liệu
Quy trình làm sạch dữ liệu thực hiện đầy đủ 4 nhóm công việc:

1. **Xử lý dữ liệu bị mất, sai kiểu:**
   - Kiểm tra dữ liệu gốc theo từng lô `500.000` dòng: toàn bộ 9 thuộc tính gốc có **0 giá trị thiếu** (`missing_count = 0`) và **0 dòng trùng lặp**.
   - Thực thi `df.dropna().drop_duplicates()` để đảm bảo loại bỏ triệt để dòng trống hoặc trùng lặp nếu có biến động dữ liệu đầu vào.
   - Chuyển đổi cột `Date` từ kiểu chuỗi sang kiểu thời gian chuẩn `datetime` (`pd.to_datetime`) để trích xuất chính xác các thành phần ngày/tháng.
   - Sau khi gom nhóm theo nhân viên (`groupby`) và ghép bảng H1–H2 (`join`), các giá trị `NaN` phát sinh (ví dụ: độ lệch chuẩn giá bán `h1_gia_ban_std` của nhân viên chỉ bán 1 xe, hoặc doanh số H2 của nhân viên chỉ bán trong H1) được điền về `0.0` bằng `.fillna(0.0)`.

2. **Xử lý dữ liệu nhiễu:**
   - Lọc loại bỏ các giao dịch sai logic nghiệp vụ với điều kiện `Sale Price > 0`, `Commission Rate > 0` và `Commission Earned > 0` (kết quả giữ lại **2.500.000 / 2.500.000** bản ghi sạch).
   - Loại bỏ ngày lẻ `2023-05-01` (`6.839` giao dịch) khỏi hai kỳ H1 và H2 để đảm bảo thời lượng so sánh giữa hai giai đoạn cân bằng đúng 6 tháng.
   - Trong bài toán phân loại hiệu suất, loại bỏ nhóm nhân viên xuất hiện ngẫu nhiên dưới 3 giao dịch trong 6 tháng (`h1_so_xe < 3`) để tránh nhiễu mô hình; trong bảng xếp hạng KPI toàn kỳ, áp dụng ngưỡng `tong_so_xe >= 5` (**121.745 nhân viên**).

3. **Chuẩn hóa dữ liệu:**
   - Bản chất thuật toán Cây quyết định dựa trên ngưỡng so sánh đơn biến ($x_j \le s$) nên bất biến với phép co giãn đơn điệu; vì vậy các đặc trưng đầu vào được giữ ở đơn vị gốc (USD, số xe, tỷ lệ) giúp tập luật IF–THEN có ý nghĩa nghiệp vụ trực tiếp với nhà quản lý.
   - Riêng khi xây dựng **điểm KPI tổng hợp xếp hạng nhân viên** ([06_salesperson_performance_ranking.py](file:///f:/dowload/car_sales_data.csv/code/06_salesperson_performance_ranking.py)), dữ liệu được **chuẩn hóa theo thứ hạng phần vị (Percentile Rank Normalization, thang `0–100`)** nhằm loại bỏ ảnh hưởng lệch thang đo và ngoại lai:
     $$\text{Điểm KPI} = 0{,}40 \times P_{\text{Doanh số}} + 0{,}30 \times P_{\text{Số xe}} + 0{,}20 \times P_{\text{Hoa hồng}} + 0{,}10 \times P_{\text{Số tháng hoạt động}}$$

4. **Chuyển đổi giá trị (Trích xuất đặc trưng & Mã hóa):**
   - Tạo các thuộc tính thời gian và ngữ cảnh giao dịch: `Month`, `YearMonth`, `DayOfWeek`, `IsWeekend` (cuối tuần), `IsNewModelYear` (`Car Year >= 2018`), `IsHighTicket` (`Sale Price >= 40.000`).
   - Tổng hợp dữ liệu H1 theo từng nhân viên thành **16 đặc trưng đầu vào**: `h1_so_xe`, `h1_doanh_so`, `h1_gia_ban_tb`, `h1_gia_ban_max`, `h1_gia_ban_std`, `h1_ty_le_hh_tb`, `h1_tong_hoa_hong`, `h1_so_thang_hoat_dong`, `h1_so_hang_xe`, `h1_so_dong_xe`, `h1_ty_le_cuoi_tuan`, `h1_ty_le_xe_doi_moi`, `h1_ty_le_xe_gia_cao`, `h1_doanh_so_nua_dau` (3 tháng đầu H1), `h1_doanh_so_nua_sau` (3 tháng sau H1), và `h1_tang_truong_noi_ky` (chênh lệch nửa sau trừ nửa đầu H1).
   - Mã hóa **One-Hot Encoding** (`pd.get_dummies`) cho biến phân loại `Car Make` và `Car Model` trong bài toán dự đoán hoa hồng giao dịch.
   - Rời rạc hóa biến doanh số H2 (`h2_doanh_so`) thành nhãn mục tiêu phục vụ phân lớp:
     - **2 lớp:** `Hiệu suất cao` (`>= 150.000` USD) và `Bình thường` (`< 150.000` USD).
     - **3 lớp:** `Thấp` (`< 60.000` USD), `Trung bình` (`60.000 – < 150.000` USD), `Cao` (`>= 150.000` USD).

---

## 3. Chọn kỹ thuật khai phá dữ liệu

### 3.1. Tổng quan về kỹ thuật khai phá dữ liệu được chọn
Trong lĩnh vực Khai phá dữ liệu (Data Mining), các kỹ thuật phổ biến gồm 3 nhóm chính:
- **Khai phá luật kết hợp (Association Rule Mining):** Tìm mối liên hệ đồng xuất hiện giữa các hạng mục trong giao dịch (ví dụ thuật toán Apriori).
- **Phân cụm (Clustering):** Gom các đối tượng tương đồng vào cùng cụm khi chưa có nhãn mục tiêu (ví dụ K-Means).
- **Phân lớp và Dự báo (Classification & Prediction):** Học có giám sát (Supervised Learning) từ dữ liệu lịch sử đã có nhãn để xây dựng mô hình dự đoán nhãn lớp rời rạc (Phân lớp) hoặc giá trị số liên tục (Hồi quy/Dự báo) cho dữ liệu mới.

Với mục tiêu **dự đoán doanh số bán hàng** và **đánh giá, phân loại hiệu suất nhân viên**, đề tài lựa chọn kỹ thuật **Phân lớp và Dự báo** sử dụng thuật toán **Cây quyết định (Decision Tree)**. Lý do lựa chọn là mô hình có khả năng xử lý tốt dữ liệu phi tuyến, tốc độ huấn luyện nhanh trên tập dữ liệu lớn, không yêu cầu chuẩn hóa thang đo phức tạp, và đặc biệt là có thể **diễn giải trực quan bằng sơ đồ cây cùng các luật IF–THEN** phục vụ trực tiếp cho công tác quản trị đại lý.

### 3.2. Thuật toán Cây quyết định (CART)

#### a) Ý tưởng thuật toán
Thuật toán **CART (Classification and Regression Trees)** xây dựng một cây quyết định nhị phân bằng cách chia đệ quy tập dữ liệu gốc thành các tập con thuần nhất hơn tại mỗi nút trong (internal node) theo điều kiện kiểm tra một thuộc tính $x_j \le s$ (nhánh trái) và $x_j > s$ (nhánh phải). Quá trình chia nhánh dừng lại khi đạt điều kiện dừng (như độ sâu tối đa `max_depth` hoặc số mẫu tối thiểu ở nút lá `min_samples_leaf`).

#### b) Đầu vào (Input) và Đầu ra (Output)
- **Input:**
  - Tập dữ liệu huấn luyện $D = \{(\mathbf{x}_1, y_1), (\mathbf{x}_2, y_2), \dots, (\mathbf{x}_n, y_n)\}$, với $\mathbf{x}_i \in \mathbb{R}^d$ là vector 16 đặc trưng H1 (hoặc 14 đặc trưng giao dịch đã mã hóa) và $y_i$ là giá trị doanh số H2 / hoa hồng (Hồi quy) hoặc nhãn nhóm hiệu suất (Phân lớp).
  - Các siêu tham số kiểm soát độ phức tạp cây: `criterion` (`gini` / `entropy` / `squared_error`), `max_depth`, `min_samples_leaf`, `min_samples_split`.
- **Output:**
  - Cấu trúc cây quyết định đã huấn luyện.
  - Giá trị dự đoán $\hat{y}$ cho dữ liệu mới, chỉ số tầm quan trọng của từng thuộc tính (`feature_importances_`), và tập luật **IF–THEN** rút trích từ gốc tới từng nút lá.

#### c) Các bước thực hiện và công thức toán học
- **Bước 1:** Khởi tạo nút gốc chứa toàn bộ tập mẫu huấn luyện $D$.
- **Bước 2:** Kiểm tra điều kiện dừng (tất cả mẫu cùng một nhãn/giá trị, hoặc độ sâu hiện tại đạt `max_depth`, hoặc số mẫu nhỏ hơn ngưỡng cho phép). Nếu thỏa điều kiện dừng thì tạo nút lá (gán nhãn lớp chiếm đa số với Phân lớp, hoặc giá trị trung bình $\bar{y}$ với Hồi quy).
- **Bước 3:** Với mỗi đặc trưng $j$ và ngưỡng cắt $s$, chia tập tại nút $t$ thành hai nhánh $t_L$ ($x_j \le s$) và $t_R$ ($x_j > s$), tính mức giảm độ hỗn loạn/sai số:
  $$\Delta I(t, j, s) = I(t) - \left(\frac{N_{t_L}}{N_t} I(t_L) + \frac{N_{t_R}}{N_t} I(t_R)\right)$$
  Trong đó hàm đo độ hỗn loạn $I(t)$ được chọn theo từng bài toán:
  - **Cây hồi quy (`DecisionTreeRegressor` — MSE):**
    $$I(t) = \text{MSE}(t) = \frac{1}{N_t}\sum_{i \in t}(y_i - \bar{y}_t)^2$$
  - **Cây phân loại (`DecisionTreeClassifier` — Gini và Entropy):**
    $$\text{Gini}(t) = 1 - \sum_{k=1}^{C} p_k^2, \qquad \text{Entropy}(t) = -\sum_{k=1}^{C} p_k \log_2(p_k)$$
    *(với $C$ là số lớp hiệu suất, $p_k$ là tỷ lệ mẫu thuộc lớp $k$ tại nút $t$)*.
- **Bước 4:** Chọn cặp $(j^*, s^*)$ làm $\Delta I(t, j, s)$ đạt giá trị lớn nhất để phân chia nút $t$.
- **Bước 5:** Lặp lại đệ quy các bước 2–4 cho hai nút con $t_L, t_R$ cho đến khi toàn bộ cây hoàn tất và rút trích tập luật từ đường đi gốc $\rightarrow$ lá.

---

## 4. Công cụ khai phá dữ liệu

### 4.1. Tổng quan về phần mềm Weka và lý do lựa chọn Python
**Weka (Waikato Environment for Knowledge Analysis)** là bộ phần mềm khai phá dữ liệu mã nguồn mở viết bằng Java, phát triển bởi Đại học Waikato (New Zealand). Weka cung cấp giao diện đồ họa thân thiện (`Explorer`, `Experimenter`, `KnowledgeFlow`) cùng nhiều thuật toán cài đặt sẵn như `J48` (phiên bản Java của C4.5), `SimpleCart`, `REPTree`, hỗ trợ đọc trực tiếp định dạng `.arff` và `.csv`.

**Quy trình khai phá tham chiếu nếu sử dụng Weka Explorer (trên tệp dữ liệu tổng hợp đã rút gọn):**
1. Mở **Weka GUI Chooser** $\rightarrow$ chọn **Explorer**.
2. Ở thẻ **Preprocess**, nhấn **Open file...** nạp tệp dữ liệu CSV/ARFF đã tiền xử lý (ví dụ bảng đặc trưng nhân viên), kiểm tra phân bố thuộc tính và dùng bộ lọc `NumericToNominal` nếu cần chuyển nhãn lớp sang kiểu danh mục.
3. Chuyển sang thẻ **Classify**, nhấn **Choose** $\rightarrow$ `trees` $\rightarrow$ chọn **J48** (hoặc **REPTree** cho hồi quy).
4. Trong mục **Test options**, chọn **Percentage split (80%)** hoặc **Cross-validation (10-fold)**, chọn thuộc tính đích (`Class`) và nhấn **Start**.
5. Quan sát kết quả Accuracy, Confusion Matrix, Precision/Recall/F1 và nhấp chuột phải vào dòng kết quả chọn **Visualize tree** để xem cây quyết định.

**Lý do thực nghiệm chính của đề tài được triển khai bằng Python:**  
Do tệp gốc `car_sales_data.csv` có dung lượng **223,29 MB (2.500.000 dòng)** và số lượng nhân viên duy nhất lên tới **518.657 người**, việc nạp trực tiếp toàn bộ dữ liệu vào giao diện đồ họa Weka dễ gặp giới hạn bộ nhớ JVM (Java Heap Space) và khó tự động hóa khâu chia kỳ H1 $\rightarrow$ H2. Do đó, theo định hướng khuyến khích của đề tài, toàn bộ quy trình ETL, huấn luyện, so sánh thực nghiệm và trực quan hóa được lập trình hoàn chỉnh trên **Python 3.14**.

### 4.2. Các bước khai phá dữ liệu trên Python
Quy trình thực hiện tự động qua 8 chương trình trong thư mục `code/`:
1. [01_check_data.py](file:///f:/dowload/car_sales_data.csv/code/01_check_data.py): Kiểm tra sự tồn tại, dung lượng và cấu trúc cột của dữ liệu gốc.
2. [02_dataset_statistics.py](file:///f:/dowload/car_sales_data.csv/code/02_dataset_statistics.py): Thống kê mô tả toàn bộ 2.500.000 dòng theo chunk, xuất thống kê theo tháng và hãng/dòng xe.
3. [03_preprocess_and_feature_engineering.py](file:///f:/dowload/car_sales_data.csv/code/03_preprocess_and_feature_engineering.py): Làm sạch, lấy mẫu 100.000 giao dịch, tách H1 $\rightarrow$ H2 và tạo 16 đặc trưng nhân viên.
4. [04_decision_tree_sales_prediction.py](file:///f:/dowload/car_sales_data.csv/code/04_decision_tree_sales_prediction.py): Chạy 3 thực nghiệm `TN1`, `TN2`, `TN3` bằng `DecisionTreeRegressor` để dự đoán doanh số H2 và hoa hồng giao dịch.
5. [05_decision_tree_performance_classification.py](file:///f:/dowload/car_sales_data.csv/code/05_decision_tree_performance_classification.py): Chạy 3 thực nghiệm `TN1`, `TN2`, `TN3` bằng `DecisionTreeClassifier` (phân loại 2 lớp và 3 lớp), xuất Confusion Matrix và luật IF–THEN tiếng Việt.
6. [06_salesperson_performance_ranking.py](file:///f:/dowload/car_sales_data.csv/code/06_salesperson_performance_ranking.py): Tính điểm KPI tổng hợp và xếp hạng 4 nhóm hiệu suất nhân viên.
7. [07_visualize_results.py](file:///f:/dowload/car_sales_data.csv/code/07_visualize_results.py): Tạo 7 biểu đồ PNG độ phân giải 300 DPI trong `results/`.
8. [08_final_project_check.py](file:///f:/dowload/car_sales_data.csv/code/08_final_project_check.py): Kiểm tra tự động toàn bộ thư mục, dữ liệu, bảng kết quả, biểu đồ và mã nguồn.

### 4.3. Kết quả và phân tích kết quả đạt được

#### A. Kết quả dự đoán doanh số (`DecisionTreeRegressor`)
1. **Dự đoán doanh số H2 của nhân viên từ đặc trưng H1** (298.095 mẫu train / 74.524 mẫu test — [dt_regressor_comparison.csv](file:///f:/dowload/car_sales_data.csv/results/dt_regressor_comparison.csv)):

| Thực nghiệm | `max_depth` | `min_samples_leaf` | Số lá | Train $R^2$ | Test $R^2$ | Test MAE (USD) | Test RMSE (USD) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TN1** | 3 | 50 | 8 | 0,8461 | 0,8600 | \$50.790,19 | \$86.975,95 |
| **TN2 (Tốt nhất)** | 5 | 20 | 29 | 0,8911 | **0,8933** | **\$45.471,05** | **\$75.927,99** |
| **TN3** | 10 | 5 | 537 | 0,9069 | 0,8892 | \$45.966,52 | \$77.371,86 |

* **Phân tích:** Mô hình **TN2** (`max_depth=5`) đạt hiệu năng tốt nhất trên tập kiểm thử ($R^2 = 0{,}8933$, giải thích được 89,33% biến thiên doanh số H2). Khi tăng độ sâu lên 10 ở **TN3** (537 lá), $R^2$ trên tập huấn luyện tăng lên `0,9069` nhưng $R^2$ trên tập kiểm thử lại giảm xuống `0,8892` — minh họa rõ hiện tượng **quá khớp (overfitting)** khi cây quá phức tạp.
* **Mức độ quan trọng đặc trưng** ([dt_regressor_feature_importance.csv](file:///f:/dowload/car_sales_data.csv/results/dt_regressor_feature_importance.csv)): Ba yếu tố đóng góp lớn nhất là **Số xe bán H1 (93,23%)**, **Doanh số 3 tháng sau H1 (4,55%)** và **Tổng hoa hồng H1 (1,27%)**.

2. **Dự đoán hoa hồng giao dịch (`Commission Earned`) trên mẫu 100.000 giao dịch** ([dt_transaction_commission_comparison.csv](file:///f:/dowload/car_sales_data.csv/results/dt_transaction_commission_comparison.csv)):
   - **TN1 (`max_depth=4`):** Test $R^2 = 0{,}9378$, MAE = \$296,51.
   - **TN2 (`max_depth=7`):** Test $R^2 = 0{,}9921$, MAE = \$104,91.
   - **TN3 (`max_depth=12`):** Test **$R^2 = 0{,}9997$**, MAE = **\$20,21**, RMSE = **\$25,69** (khẳng định khả năng xấp xỉ rất chính xác quan hệ nhân phi tuyến $Sale\ Price \times Commission\ Rate$ khi độ sâu đủ lớn; xem [Bieu_do_2_So_sanh_DecisionTree_Regressor.png](file:///f:/dowload/car_sales_data.csv/results/Bieu_do_2_So_sanh_DecisionTree_Regressor.png)).

#### B. Kết quả đánh giá hiệu suất nhân viên (`DecisionTreeClassifier`)
Thực hiện trên **116.120 nhân viên hoạt động thường xuyên** trong H1 (`h1_so_xe >= 3`):

1. **Phân loại 2 lớp (`Hiệu suất cao` $\ge \$150.000$ vs `Bình thường`)** ([dt_classifier_comparison.csv](file:///f:/dowload/car_sales_data.csv/results/dt_classifier_comparison.csv)):

| Thực nghiệm | Tiêu chuẩn | `max_depth` | Số lá | Test Accuracy | Precision (Cao) | Recall (Cao) | F1-macro | ROC-AUC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TN1 (Tốt nhất F1)** | `gini` | 3 | 8 | **79,27%** | 80,81% | 65,46% | **0,7788** | 0,8457 |
| **TN2** | `gini` | 5 | 32 | 79,26% | 80,84% | 65,42% | 0,7787 | **0,8470** |
| **TN3** | `entropy` | 8 | 144 | 79,13% | 80,96% | 64,84% | 0,7769 | 0,8437 |

2. **Phân loại 3 lớp (`Thấp` / `Trung bình` / `Cao`)** ([dt_classifier_3class_comparison.csv](file:///f:/dowload/car_sales_data.csv/results/dt_classifier_3class_comparison.csv)):
   - `TN1` (`gini, depth=3`): Test Accuracy = `57,62%`, F1-macro = `0,5554`.
   - `TN2` (`gini, depth=5`): Test Accuracy = **`57,63%`**, F1-macro = **`0,5558`**.
   - `TN3` (`entropy, depth=8`): Test Accuracy = `57,28%`, F1-macro = `0,5501`.

* **Phân tích:** Bài toán phân loại 2 lớp đạt hiệu quả cao (**79,27% Accuracy**, **0,8470 ROC-AUC**), trong đó cây nông `TN1` (`max_depth=3`) đạt `F1-macro` tốt nhất (`0,7788`) và tạo ra cấu trúc cây gọn gàng nhất (xem [Bieu_do_6_Cay_quyet_dinh_truc_quan.png](file:///f:/dowload/car_sales_data.csv/results/Bieu_do_6_Cay_quyet_dinh_truc_quan.png)). Với bài toán 3 lớp, độ chính xác giảm xuống `57,63%` do giá bán từng xe dao động ngẫu nhiên trong khoảng \$10.000–\$50.000 làm ranh giới giữa hai mức doanh thu liền kề (`Thấp` và `Trung bình`) bị chồng lấn.

#### C. Tập luật quyết định rút trích và Xếp hạng KPI nhân viên
Từ mô hình `TN1`, hệ thống rút trích 8 luật IF–THEN ([decision_tree_rules_vi.csv](file:///f:/dowload/car_sales_data.csv/results/decision_tree_rules_vi.csv)), nổi bật gồm:
- **Luật 1:** `NẾU Số xe bán H1 > 13,50` $\rightarrow$ **Hiệu suất cao** (`10.883` mẫu, độ tin cậy **98,82%**).
- **Luật 2:** `NẾU 10,50 < Số xe bán H1 <= 13,50` $\rightarrow$ **Hiệu suất cao** (`4.945` mẫu, độ tin cậy **88,88%**).
- **Luật 3:** `NẾU Số xe bán H1 <= 3,50` $\rightarrow$ **Bình thường** (`27.222` mẫu, độ tin cậy **87,98%**).

Kết hợp bảng xếp hạng KPI trên **121.745 nhân viên** bán $\ge 5$ xe/năm ([performance_tier_summary.csv](file:///f:/dowload/car_sales_data.csv/results/performance_tier_summary.csv)):
- **Xuất sắc (10,00% – 12.178 NV):** TB `61,25` xe, `\$1.842.616,18` doanh số (dẫn đầu là *Michael Smith*: `1.229` xe, `\$36.806.401`).
- **Khá (25,00% – 30.440 NV):** TB `17,19` xe, `\$518.971,84` doanh số.
- **Trung bình (35,00% – 42.612 NV):** TB `8,52` xe, `\$257.994,10` doanh số.
- **Cần cải thiện (29,99% – 36.515 NV):** TB `5,49` xe, `\$157.842,08` doanh số.

Chạy kiểm tra tự động toàn dự án qua [08_final_project_check.py](file:///f:/dowload/car_sales_data.csv/code/08_final_project_check.py) đạt **53/53 mục kiểm tra**, **0 lỗi**, **0 cảnh báo**.

---

## 5. Tài liệu tham khảo

1. Jiawei Han, Micheline Kamber, Jian Pei (2011). *Data Mining: Concepts and Techniques* (3rd Edition). Morgan Kaufmann Publishers.
2. Ian H. Witten, Eibe Frank, Mark A. Hall, Christopher J. Pal (2016). *Data Mining: Practical Machine Learning Tools and Techniques* (4th Edition). Morgan Kaufmann (Tài liệu chính thức phần mềm Weka).
3. Leo Breiman, Jerome Friedman, Richard A. Olshen, Charles J. Stone (1984). *Classification and Regression Trees (CART)*. Wadsworth International Group.
4. Scikit-learn Developers. *Decision Trees (`DecisionTreeClassifier`, `DecisionTreeRegressor`) Documentation*. https://scikit-learn.org/stable/modules/tree.html
5. Pandas Development Team. *Pandas User Guide*. https://pandas.pydata.org/docs/
6. Kaggle Dataset. *Car Sales Data (`car_sales_data.csv`)*. https://www.kaggle.com/
