# TIỂU LUẬN MÔN HỌC: KHO DỮ LIỆU VÀ KHAI PHÁ DỮ LIỆU (PHẦN KHAI PHÁ DỮ LIỆU)

**Đề tài:** Ứng dụng cây quyết định trong dự đoán doanh số và đánh giá hiệu suất bán hàng của nhân viên trên bộ dữ liệu giao dịch ô tô quy mô lớn  
**Ngôn ngữ & Công cụ thực nghiệm:** Weka (`J48` / `REPTree` trên tệp ARFF chuẩn) kết hợp Python (`pandas`, `numpy`, `scikit-learn`, `matplotlib`)

---

## 1. Giới thiệu bộ cơ sở dữ liệu (CSDL)

### 1.1. Nguồn gốc và quy mô bộ dữ liệu
Bộ dữ liệu sử dụng trong đề tài là **Car Sales Data** (`data/raw/car_sales_data.csv`), thu thập từ nền tảng **Kaggle** (*Suraj Jha — Car Sales Data*). Đây là bộ dữ liệu giao dịch bán lẻ ô tô quy mô lớn gồm **2.500.000 bản ghi** trong khoảng thời gian từ **01/05/2022 đến 01/05/2023**, phù hợp để kiểm thử các quy trình tiền xử lý dữ liệu lớn và thuật toán khai phá Cây quyết định.

Các thông số tổng quan của bộ CSDL gốc sau khi khảo sát bằng chương trình [`code/02_dataset_statistics.py`](../code/02_dataset_statistics.py) (xem bảng [`results/dataset_summary.csv`](../results/dataset_summary.csv)):
- **Số mẫu (bản ghi giao dịch gốc):** **2.500.000** giao dịch.
- **Số thuộc tính:** **9** thuộc tính.
- **Dung lượng tệp:** **223,29 MB** (định dạng CSV).
- **Kiểm tra khuyết thiếu và trùng lặp toàn cục:** **0** giá trị thiếu (`missing_count = 0`), **0** bản ghi trùng lặp xuyên toàn bộ 2,5 triệu dòng (`global_duplicate_rows = 0`).
- **Số lượng chuỗi định danh duy nhất (toàn tập gốc):** **518.657** tên nhân viên bán hàng, **518.251** tên khách hàng.
- **Tổng doanh thu tập gốc:** **\$75.030.446.855,00** (giá bán trung bình **\$30.012,18/xe**; tổng hoa hồng **\$7.502.513.342,16**).

### 1.2. Mô tả chi tiết các thuộc tính của bộ dữ liệu
Bảng dưới đây mô tả ý nghĩa, kiểu dữ liệu và miền giá trị thực tế của 9 thuộc tính trong `car_sales_data.csv` ([`results/missing_values.csv`](../results/missing_values.csv)):

| STT | Tên thuộc tính | Kiểu dữ liệu | Miền giá trị thực tế | Mô tả ý nghĩa |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `Date` | Chuỗi (`str`) | `2022-05-01` – `2023-05-01` | Ngày phát sinh giao dịch bán xe. |
| 2 | `Salesperson` | Chuỗi (`str`) | 518.657 chuỗi họ tên duy nhất | Họ tên nhân viên thực hiện giao dịch (ví dụ: *Michael Smith*, *Roberto Rose*). |
| 3 | `Customer Name` | Chuỗi (`str`) | 518.251 chuỗi họ tên duy nhất | Họ tên khách hàng mua xe. |
| 4 | `Car Make` | Chuỗi (`str`) | 5 hãng: `Chevrolet`, `Ford`, `Honda`, `Nissan`, `Toyota` | Hãng sản xuất của xe (~500.000 xe/hãng). |
| 5 | `Car Model` | Chuỗi (`str`) | 5 dòng: `Altima`, `Civic`, `Corolla`, `F-150`, `Silverado` | Mẫu xe được ghi nhận trên hóa đơn (~500.000 xe/mẫu). |
| 6 | `Car Year` | Số nguyên (`int64`) | `2010` – `2022` (13 đời xe) | Năm sản xuất của xe (trung bình ~`2016`). |
| 7 | `Sale Price` | Số nguyên (`int64`) | `10.000` – `50.000` USD | Giá bán xe của giao dịch (phân phối đều, trung bình `30.012,18` USD). |
| 8 | `Commission Rate` | Số thực (`float64`) | `0,0500` – `0,1500` (5% – 15%) | Tỷ lệ hoa hồng của giao dịch (phân phối đều, trung bình `~10%`). |
| 9 | `Commission Earned` | Số thực (`float64`) | `501,34` – `7.494,53` USD | Tiền hoa hồng thực nhận (`round(Sale Price * Commission Rate, 2)`, TB `3.001,01` USD). |

Thống kê theo thời gian ([`results/monthly_sales_summary.csv`](../results/monthly_sales_summary.csv)) cho thấy trong 12 tháng đầy đủ (`2022-05` đến `2023-04`), doanh số mỗi tháng dao động ổn định từ **\$5,75 tỷ** (tháng 02/2023 có 28 ngày) đến **\$6,39 tỷ** (tháng 12/2022), tương ứng **191.524 – 212.586 xe/tháng** (xem [`results/Bieu_do_1_Doanh_so_theo_thang.png`](../results/Bieu_do_1_Doanh_so_theo_thang.png)). Riêng ngày `2023-05-01` chỉ có 1 ngày lẻ đầu tháng mới (`6.839` giao dịch).

### 1.3. Phát hiện từ khám phá dữ liệu (EDA) về bản chất dữ liệu giả lập (Synthetic Benchmark)
Quá trình kiểm định miền giá trị chéo trong [`code/02_dataset_statistics.py`](../code/02_dataset_statistics.py) ([`results/make_model_validity_audit.csv`](../results/make_model_validity_audit.csv) và [`results/make_model_summary.csv`](../results/make_model_summary.csv)) chỉ ra 3 đặc trưng quan trọng về cấu trúc sinh dữ liệu của bộ CSDL Kaggle này:
1. **Tính độc lập Đề-các giữa `Car Make` và `Car Model`:** 5 hãng xe và 5 dòng xe được sinh độc lập tạo thành đúng $5 \times 5 = 25$ tổ hợp (~100.000 giao dịch/tổ hợp), trong đó có **500.117 giao dịch (20,00%)** khớp cặp hãng–dòng thực tế (`Toyota Corolla`, `Honda Civic`, `Ford F-150`, `Chevrolet Silverado`, `Nissan Altima`) và **1.999.883 giao dịch (80,00%)** là tổ hợp ghép chéo giả lập (`Honda Silverado`, `Toyota F-150`...).
2. **Hiện tượng gộp trùng họ tên phổ biến khi thiếu khóa định danh (`Salesperson_ID`):** Cột `Salesperson` và `Customer Name` lưu chuỗi họ tên tiếng Anh sinh theo tần suất thống kê dân số Mỹ (thư viện `Faker`), không có mã nhân viên duy nhất. Do đó, các họ tên phổ biến như *Michael Smith* hay *Michael Johnson* xuất hiện với tần suất ổn định qua cả hai nửa năm (tạo nên quy luật tần suất Poisson nhất quán giữa hai kỳ H1 và H2).
3. **Quan hệ kế toán tất định ở thuộc tính hoa hồng:** Kiểm tra toàn bộ 2,5 triệu dòng cho thấy $\max |\text{Sale Price} \times \text{Commission Rate} - \text{Commission Earned}| = 0{,}005\text{ USD}$, khẳng định `Commission Earned` được tính chính xác bằng công thức làm tròn 2 chữ số thập phân từ tích giá bán và tỷ lệ hoa hồng.

Việc nhận diện rõ bản chất dữ liệu giả lập ngay từ bước khảo sát giúp đề tài thiết kế thực nghiệm chặt chẽ, chống rò rỉ công thức (target leakage) và giải thích đúng bản chất thống kê của mô hình.

---

## 2. Tiền xử lý dữ liệu

Toàn bộ quy trình tiền xử lý được cài đặt tại [`code/03_preprocess_and_feature_engineering.py`](../code/03_preprocess_and_feature_engineering.py) và tổng kết tại [`results/preprocessing_summary.csv`](../results/preprocessing_summary.csv).

### 2.1. Chọn kỹ thuật lấy mẫu dữ liệu
Do dữ liệu sạch 12 tháng có quy mô lớn (**2.493.161 giao dịch**), đề tài kết hợp 3 kỹ thuật lấy mẫu và phân chia dữ liệu phù hợp với từng mục tiêu:

1. **Lấy mẫu ngẫu nhiên đơn giản (Simple Random Sampling):**
   - Rút ngẫu nhiên **100.000 giao dịch** (`random_state=42`) từ tập giao dịch sạch 12 tháng để thực nghiệm bài toán mức giao dịch đơn lẻ, đảm bảo giữ nguyên phân phối tổng thể và khả năng tái lập.
2. **Lấy mẫu phân tầng xuất chuẩn `.arff` cho Weka (Stratified Sampling):**
   - Trích xuất mẫu phân tầng **5.000 nhân viên hoạt động thường xuyên** lưu thành [`data/weka/salesperson_h1_h2_active_5k.arff`](../data/weka/salesperson_h1_h2_active_5k.arff), giữ nguyên tỷ lệ hai lớp hiệu suất để chạy đối chứng trực tiếp trên giao diện đồ họa **Weka Explorer** mà không gặp giới hạn bộ nhớ JVM.
3. **Chia tập theo giai đoạn thời gian (Temporal Split H1 $\rightarrow$ H2) kết hợp Holdout phân tầng (80/20) và 5-Fold Cross-Validation:**
   - Chia 12 tháng đầy đủ thành hai giai đoạn 6 tháng kế tiếp nhau nhằm **ngăn chặn triệt để rò rỉ dữ liệu tương lai vào quá khứ**:
     - **Giai đoạn H1 (`2022-05-01` – `2022-10-31`, 6 tháng đầu):** **1.257.680 giao dịch** $\rightarrow$ tổng hợp thành 16 đặc trưng đầu vào (`X`) của **372.619 nhân viên**.
     - **Giai đoạn H2 (`2022-11-01` – `2023-04-30`, 6 tháng cuối):** **1.235.481 giao dịch** $\rightarrow$ tổng hợp thành nhãn mục tiêu (`y`: doanh số H2 và nhóm hiệu suất H2).
   - Ở bài toán phân loại hiệu suất, lọc nhóm **nhân viên hoạt động thường xuyên (`h1_so_xe >= 3`)** gồm **116.120 nhân viên**, chia `80%` huấn luyện / `20%` kiểm thử (`stratify=y`, `random_state=42`). Mọi quyết định chọn siêu tham số tối ưu đều thực hiện bằng **đánh giá chéo 5-Fold Cross-Validation trên tập Train**, chỉ dùng tập Test một lần cuối để báo cáo khách quan.

### 2.2. Làm sạch dữ liệu
Quy trình làm sạch thực hiện đồng nhất 4 nhóm công việc:

1. **Xử lý dữ liệu bị mất, sai kiểu:**
   - Xác nhận toàn bộ 9 cột gốc có `0` giá trị khuyết thiếu và `0` bản ghi trùng lặp; vẫn áp dụng chốt chặn `df.dropna().drop_duplicates()` để đảm bảo tính an toàn của pipeline.
   - Chuyển cột `Date` từ kiểu chuỗi sang `datetime64` chuẩn (`pd.to_datetime`).
   - Sau bước gom nhóm `groupby("Salesperson")` và phép nối trái `g1.join(g2, how="left")`, các giá trị `NaN` phát sinh (như độ lệch chuẩn giá bán `h1_gia_ban_std` khi nhân viên chỉ có 1 giao dịch, hoặc doanh số H2 bằng 0 khi nhân viên không phát sinh giao dịch ở kỳ sau) được điền chuẩn xác về `0.0`.
2. **Xử lý dữ liệu nhiễu và đồng nhất biên thời gian:**
   - Kiểm tra điều kiện hợp lệ dương `Sale Price > 0`, `Commission Rate > 0`, `Commission Earned > 0`.
   - **Đồng nhất biên thời gian 12 tháng tròn (`2022-05-01` – `2023-04-30`):** Loại bỏ nhất quán ngày lẻ `2023-05-01` (**6.839 giao dịch**) ngay tại bước làm sạch đầu tiên cho **tất cả** các bảng hạ nguồn (mẫu giao dịch, bảng H1–H2 và bảng KPI toàn kỳ), giữ lại **2.493.161 giao dịch sạch** của **518.028 nhân viên** (đảm bảo số tháng hoạt động tối đa đúng bằng `12` tháng, không phát sinh nhiễu tháng thứ 13).
   - Lọc nhiễu tần suất thấp: áp dụng ngưỡng `h1_so_xe >= 3` (**116.120 nhân viên**) khi phân loại hiệu suất và `tong_so_xe >= 5` (**121.435 nhân viên**) khi xếp hạng KPI năm. Đối với các tổ hợp `Car Make – Car Model` ghép chéo giả lập, dữ liệu vẫn được giữ trong tập benchmark để bảo toàn quy mô mẫu thống kê của thực thể, đồng thời kiểm soát chặt ở tầng giải thích mô hình.
3. **Chuẩn hóa dữ liệu:**
   - Cây quyết định CART phân hoạch không gian theo bất đẳng thức đơn biến ($x_j \le s$), bất biến với mọi phép biến đổi đơn điệu tăng; do đó giữ nguyên đơn vị vật lý gốc (USD, số lượng xe, tỷ lệ) giúp tập luật `IF–THEN` đọc hiểu trực tiếp không cần giải mã ngược.
   - Riêng khi xây dựng **Điểm KPI tổng hợp** ([`code/06_salesperson_performance_ranking.py`](../code/06_salesperson_performance_ranking.py)), áp dụng **Chuẩn hóa thứ hạng phần vị (Percentile Rank Normalization, thang `0–100`)** để khử lệch thang đo và triệt tiêu ảnh hưởng của các điểm ngoại lai cực lớn ở đuôi phải phân phối:
     $$\text{Điểm KPI} = 0{,}40 \times P_{\text{Doanh số}} + 0{,}30 \times P_{\text{Số xe}} + 0{,}20 \times P_{\text{Hoa hồng}} + 0{,}10 \times P_{\text{Số tháng hoạt động}}$$
4. **Chuyển đổi giá trị (Trích xuất đặc trưng & Mã hóa):**
   - Tạo biến dẫn xuất ngữ cảnh giao dịch: `Month`, `YearMonth`, `DayOfWeek`, `IsWeekend`, `IsNewModelYear` (`Car Year >= 2018`), `IsHighTicket` (`Sale Price >= 40.000`).
   - Tổng hợp hành vi H1 thành **16 đặc trưng số**: `h1_so_xe`, `h1_doanh_so`, `h1_gia_ban_tb`, `h1_gia_ban_max`, `h1_gia_ban_std`, `h1_ty_le_hh_tb`, `h1_tong_hoa_hong`, `h1_so_thang_hoat_dong`, `h1_so_hang_xe`, `h1_so_dong_xe`, `h1_ty_le_cuoi_tuan`, `h1_ty_le_xe_doi_moi`, `h1_ty_le_xe_gia_cao`, `h1_doanh_so_nua_dau`, `h1_doanh_so_nua_sau`, `h1_tang_truong_noi_ky`.
   - Mã hóa **One-Hot Encoding** (`pd.get_dummies`) cho `Car Make`, `Car Model` ở thực nghiệm mức giao dịch.
   - Rời rạc hóa `h2_doanh_so` thành nhãn phân lớp:
     - **2 lớp:** `Hiệu suất cao` ($\ge \$150.000$) và `Bình thường` ($< \$150.000$).
     - **3 lớp:** `Thấp` ($< \$60.000$), `Trung bình` ($\$60.000 - < \$150.000$), `Cao` ($\ge \$150.000$).

---

## 3. Chọn kỹ thuật khai phá dữ liệu

### 3.1. Tổng quan về kỹ thuật khai phá dữ liệu được chọn
Ba nhóm kỹ thuật cốt lõi trong Khai phá dữ liệu gồm:
- **Khai phá luật kết hợp (Association Rule Mining):** Khám phá mối quan hệ đồng xuất hiện giữa các tập mục (ví dụ Apriori, FP-Growth).
- **Phân cụm (Clustering):** Học không giám sát, gom nhóm các đối tượng tương đồng khi chưa có nhãn (ví dụ K-Means, DBSCAN).
- **Phân lớp và Dự báo số (Classification & Regression):** Học có giám sát từ dữ liệu lịch sử có nhãn để phân loại đối tượng vào lớp rời rạc hoặc dự báo giá trị liên tục trong tương lai.

Đề tài lựa chọn kỹ thuật **Phân lớp và Dự báo** với thuật toán **Cây quyết định (Decision Tree)** vì khả năng mô hình hóa ngưỡng phi tuyến, tốc độ huấn luyện nhanh trên hàng trăm nghìn mẫu, không nhạy cảm với khác biệt thang đo, và đặc biệt là khả năng **trích xuất tường minh thành sơ đồ cây và tập luật `IF–THEN`**.

### 3.2. Thuật toán Cây quyết định CART và Cắt tỉa độ phức tạp chi phí

#### a) Ý tưởng thuật toán
Thuật toán **CART (Classification and Regression Trees)** phân hoạch đệ quy không gian đặc trưng thành các miền chữ nhật rời nhau thông qua phép chia nhị phân $x_j \le s$ (nhánh trái) và $x_j > s$ (nhánh phải) sao cho độ hỗn loạn (impurity) hoặc sai số bình phương tại hai nút con giảm mạnh nhất, sau đó áp dụng cắt tỉa hậu nghiệm (**Minimal Cost-Complexity Pruning**) để loại bỏ các nhánh dư thừa không cải thiện năng lực tổng quát hóa.

#### b) Đầu vào (Input) và Đầu ra (Output)
- **Input:** Tập huấn luyện $D = \{(\mathbf{x}_i, y_i)\}_{i=1}^{n}$, tiêu chuẩn phân nhánh (`gini`, `entropy`, `squared_error`), các siêu tham số dừng sớm (`max_depth`, `min_samples_leaf`) và hệ số phạt cắt tỉa `ccp_alpha` ($\alpha \ge 0$).
- **Output:** Cây quyết định tối ưu $T_\alpha$, dự đoán $\hat{y}$, tầm quan trọng đặc trưng (`feature_importances_`) và tập luật `IF–THEN`.

#### c) Các bước thực hiện và công thức toán học
- **Bước 1:** Đặt toàn bộ tập huấn luyện $D$ tại nút gốc.
- **Bước 2:** Kiểm tra điều kiện dừng (nút thuần nhất, đạt `max_depth`, hoặc số mẫu không đủ chia nhánh). Nếu dừng, gán nhãn chiếm đa số (Phân lớp) hoặc trung bình mẫu $\bar{y}_t$ (Hồi quy).
- **Bước 3:** Duyệt tìm thuộc tính $j^*$ và điểm cắt $s^*$ cực đại hóa mức giảm độ hỗn loạn tại nút $t$:
  $$\Delta I(t, j, s) = I(t) - \left(\frac{N_{t_L}}{N_t} I(t_L) + \frac{N_{t_R}}{N_t} I(t_R)\right)$$
  Với độ đo $I(t)$ tương ứng:
  - **Cây hồi quy (MSE):** $I(t) = \frac{1}{N_t}\sum_{i \in t}(y_i - \bar{y}_t)^2$
  - **Cây phân lớp (Gini / Entropy):** $\text{Gini}(t) = 1 - \sum_{k=1}^{C} p_k^2, \quad \text{Entropy}(t) = -\sum_{k=1}^{C} p_k \log_2(p_k)$
- **Bước 4:** Đệ quy Bước 2–3 cho hai nút con $t_L, t_R$ để thu được cây đầy đủ $T_0$.
- **Bước 5 (Cắt tỉa độ phức tạp chi phí — Cost-Complexity Pruning):** Cực tiểu hóa hàm mục tiêu phạt số lượng nút lá $|T|$:
  $$R_\alpha(T) = R(T) + \alpha |T|$$
  Khi hai nút lá anh em cùng dự đoán một nhãn lớp và mức giảm bất thuần không vượt ngưỡng $\alpha$ (`ccp_alpha`), chúng được thu gọn về nút cha nhằm tuân thủ nguyên lý tối giản Occam.

---

## 4. Công cụ khai phá dữ liệu và Kết quả thực nghiệm

### 4.1. Khai phá trên phần mềm Weka và kết hợp mở rộng trên Python

#### a) Tổng quan phần mềm Weka và các bước thực hiện trên tệp `.arff` của dự án
**Weka (Waikato Environment for Knowledge Analysis)** là bộ công cụ khai phá dữ liệu mã nguồn mở bằng Java do Đại học Waikato (New Zealand) phát triển, tích hợp sẵn giao diện `Explorer` trực quan cùng các thuật toán cây quyết định kinh điển như `J48` (C4.5 có cắt tỉa hậu nghiệm) và `REPTree`.

Để thuận tiện kiểm chứng trực tiếp trên Weka mà không gặp giới hạn bộ nhớ JVM khi nạp tệp thô 223 MB, bước tiền xử lý đã xuất sẵn tệp chuẩn [`data/weka/salesperson_h1_h2_active_5k.arff`](../data/weka/salesperson_h1_h2_active_5k.arff) (`5.000` mẫu phân tầng, 16 thuộc tính số H1 và thuộc tính đích danh mục `h2_hieu_suat_2lop {Binh_thuong,Hieu_suat_cao}`):
1. Mở **Weka GUI Chooser** $\rightarrow$ chọn **Explorer**.
2. Tại thẻ **Preprocess**, nhấn **Open file...** $\rightarrow$ chọn `data/weka/salesperson_h1_h2_active_5k.arff` (các kiểu `numeric` và `nominal` đã được định nghĩa chuẩn trong header ARFF nên không cần lọc thủ công).
3. Chuyển sang thẻ **Classify** $\rightarrow$ nhấn **Choose** $\rightarrow$ `trees` $\rightarrow$ chọn **J48** (mặc định `confidenceFactor = 0.25`, `minNumObj = 2`, có bật cắt tỉa *Subtree Raising*).
4. Tại mục **Test options**, chọn **Cross-validation (Folds = 10)** hoặc **Percentage split (80%)**, chọn biến đích `(Nom) h2_hieu_suat_2lop` $\rightarrow$ nhấn **Start**.
5. Quan sát `Summary` (Accuracy ~`79%`), `Confusion Matrix`, và nhấp chuột phải vào mục kết quả chọn **Visualize tree**: thuật toán `J48` của Weka tự động cắt tỉa các nhánh con cùng nhãn và hội tụ về đúng ngưỡng chia cốt lõi `h1_so_xe <= 6` vs `> 6` — hoàn toàn thống nhất với mô hình cắt tỉa `TN5_Pruned` trên Python dưới đây.

#### b) Mở rộng quy mô thực nghiệm toàn cục bằng Python
Trên toàn bộ **2.493.161 giao dịch sạch** (`372.619` nhân viên H1), quy trình tự động hóa 8 chương trình Python trong thư mục `code/` ([`01_check_data.py`](../code/01_check_data.py) $\rightarrow$ [`08_final_project_check.py`](../code/08_final_project_check.py)) xử lý trọn vẹn dữ liệu lớn, thực hiện 5-Fold Cross-Validation, đối sánh Baseline và xuất 7 biểu đồ độ phân giải cao.

---

### 4.2. Kết quả dự đoán doanh số (`DecisionTreeRegressor`) và Đối chứng chống rò rỉ

#### A. Dự đoán doanh số H2 của nhân viên từ 16 đặc trưng H1
Thực nghiệm trên `298.095` mẫu huấn luyện và `74.524` mẫu kiểm thử ([`results/dt_regressor_comparison.csv`](../results/dt_regressor_comparison.csv), biểu đồ trái trong [`results/Bieu_do_2_So_sanh_DecisionTree_Regressor.png`](../results/Bieu_do_2_So_sanh_DecisionTree_Regressor.png)):

| Thực nghiệm / Mô hình | Cấu hình chính | Số lá | 5-Fold CV $R^2$ (Train) | Train $R^2$ | Test $R^2$ | Test MAE (USD) | Test RMSE (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline_Mean** | `DummyRegressor` (Trung bình) | 1 | 0,0000 | 0,0000 | -0,0001 | \$96.933,41 | \$232.428,84 |
| **Baseline_OLS** | `LinearRegression` (1 biến `h1_so_xe`) | — | **0,8980** | 0,8990 | **0,9014** | **\$44.795,00** | **\$72.976,77** |
| **TN1** | CART (`max_depth=3, leaf=50`) | 8 | 0,8390 | 0,8461 | 0,8600 | \$50.790,19 | \$86.975,95 |
| **TN2 (Cây tốt nhất)** | CART (`max_depth=5, leaf=20`) | 29 | **0,8841** | 0,8911 | **0,8933** | **\$45.471,05** | **\$75.927,99** |
| **TN3** | CART (`max_depth=10, leaf=5`) | 537 | 0,8834 | 0,9069 | 0,8892 | \$45.966,52 | \$77.371,86 |

* **Phân tích khoa học:**
  1. **Chọn mô hình qua 5-Fold CV & Hiện tượng quá khớp (Overfitting):** Trong các mô hình Cây quyết định, `TN2` (`max_depth=5`, 29 lá) đạt điểm đánh giá chéo 5-Fold CV cao nhất trên tập Train (`0,8841`) và đạt `Test R² = 0,8933`. Khi tăng độ sâu lên 10 ở `TN3` (537 lá), `Train R²` tăng lên `0,9069` nhưng cả `CV R²` (`0,8834`) lẫn `Test R²` (`0,8892`) đều suy giảm do cây học thuộc nhiễu cục bộ.
  2. **So sánh phản biện với Baseline OLS 1 biến:** Mô hình hồi quy tuyến tính chỉ dùng 1 biến `h1_so_xe` đạt `Test R² = 0,9014`, nhỉnh hơn nhẹ so với `TN2` (`0,8933`). Nguyên nhân toán học là kỳ vọng doanh số kỳ sau $\mathbb{E}[\text{Doanh số H2} \mid \text{Số xe H1}]$ mang bản chất tuyến tính liên tục với đuôi phân phối rất dài (tới >\$18 triệu/kỳ), trong khi Cây hồi quy xấp xỉ bằng hàm bậc thang 29 mức không ngoại suy vượt quá trung bình nút lá cao nhất. Đổi lại, Cây quyết định cung cấp trực tiếp các ngưỡng phân khúc quản trị tường minh ([`results/dt_regressor_rules.txt`](../results/dt_regressor_rules.txt)).
  3. **Mức độ quan trọng đặc trưng** ([`results/dt_regressor_feature_importance.csv`](../results/dt_regressor_feature_importance.csv)): Biến **Số xe bán H1** chiếm **93,23%**, tiếp theo là **Doanh số 3 tháng sau H1 (4,55%)** và **Tổng hoa hồng H1 (1,27%)**.

#### B. Phân tích hoa hồng giao dịch (`Commission Earned`): Đối chứng Không rò rỉ vs Xấp xỉ công thức
Thực nghiệm trên tập mẫu `100.000` giao dịch sạch 12 tháng ([`results/dt_transaction_commission_comparison.csv`](../results/dt_transaction_commission_comparison.csv), biểu đồ phải trong [`results/Bieu_do_2_So_sanh_DecisionTree_Regressor.png`](../results/Bieu_do_2_So_sanh_DecisionTree_Regressor.png)):

| Kịch bản thực nghiệm | Mã TN | `max_depth` | Số lá | 5-Fold CV $R^2$ | Train $R^2$ | Test $R^2$ | Test MAE (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. Dự báo thực tế không rò rỉ** *(ẩn `Commission Rate`)* | `TN1_NoLeakage` | 4 | 16 | **0,6051** | 0,6064 | **0,6083** | \$745,52 |
| **A. Dự báo thực tế không rò rỉ** *(ẩn `Commission Rate`)* | `TN2_NoLeakage` | 7 | 124 | 0,6033 | 0,6106 | 0,6077 | \$744,92 |
| **A. Dự báo thực tế không rò rỉ** *(ẩn `Commission Rate`)* | `TN3_NoLeakage` | 12 | 1.797 | 0,5665 | 0,6406 | 0,5762 | \$765,67 |
| **B. Kiểm thử xấp xỉ hàm $P \times R$** *(có `Commission Rate`)* | `TN1_FormulaApprox` | 4 | 16 | 0,9370 | 0,9381 | 0,9374 | \$295,54 |
| **B. Kiểm thử xấp xỉ hàm $P \times R$** *(có `Commission Rate`)* | `TN2_FormulaApprox` | 7 | 128 | 0,9918 | 0,9921 | 0,9918 | \$105,77 |
| **B. Kiểm thử xấp xỉ hàm $P \times R$** *(có `Commission Rate`)* | `TN3_FormulaApprox` | 12 | 4.089 | **0,9997** | 0,9998 | **0,9997** | **\$20,31** |

* **Phân tích phản biện:**
  - Nếu đưa cả `Sale Price` ($P$) và `Commission Rate` ($R$) vào biến đầu vào (Kịch bản B), mô hình đạt $R^2 = 0{,}9997$ ở độ sâu 12. Tuy nhiên, đây chỉ là bài toán **kiểm thử khả năng xấp xỉ bề mặt tích số phi tuyến $Z = P \times R$** của cây bậc thang (trong thực tế kế toán không dùng ML cho kịch bản này vì công thức nhân trực tiếp chính xác 100%, đưa vào bài toán dự báo sẽ gây lỗi *rò rỉ công thức / target leakage*).
  - Khi **loại bỏ `Commission Rate`** để dự báo kỳ vọng hoa hồng trước khi đàm phán tỷ lệ hoa hồng (Kịch bản A — không rò rỉ), cây nông `max_depth=4` đạt chính xác **giới hạn phương sai lý thuyết** ($R^2_{\text{lý thuyết}} = \frac{\text{Var}(0{,}1P)}{\text{Var}(PR)} \approx 0{,}6076$, thực nghiệm đạt **`0,6083`**), trong khi cây sâu `max_depth=12` bị quá khớp nghiêm trọng vào nhiễu hãng/dòng xe làm `Test R²` tụt xuống `0,5762`!

---

### 4.3. Kết quả đánh giá hiệu suất nhân viên (`DecisionTreeClassifier`) & Cắt tỉa cây

Thực hiện trên **116.120 nhân viên hoạt động thường xuyên** (`h1_so_xe >= 3`) với thiết kế **5 thực nghiệm cô lập từng siêu tham số (*ceteris paribus*) và cắt tỉa `ccp_alpha`** ([`code/05_decision_tree_performance_classification.py`](../code/05_decision_tree_performance_classification.py), biểu đồ [`results/Bieu_do_3_So_sanh_DecisionTree_Classifier.png`](../results/Bieu_do_3_So_sanh_DecisionTree_Classifier.png)):

#### 1. Phân loại 2 lớp (`Hiệu suất cao` $\ge \$150.000$ vs `Bình thường`) ([`results/dt_classifier_comparison.csv`](../results/dt_classifier_comparison.csv))

| Thực nghiệm | Tiêu chuẩn | `max_depth` | `ccp_alpha` | Độ sâu thực | Số lá | 5-Fold CV F1 | Test Accuracy | Test F1-macro | ROC-AUC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TN1** | `gini` | 3 | 0,00 | 3 | 8 | 0,7761 | **79,27%** | **0,7788** | 0,8457 |
| **TN2** | `gini` | 5 | 0,00 | 5 | 29 | **0,7763** | 79,25% | 0,7787 | **0,8470** |
| **TN3** | `gini` | 8 | 0,00 | 8 | 138 | 0,7736 | 79,06% | 0,7767 | 0,8434 |
| **TN4** | `entropy` | 5 | 0,00 | 5 | 30 | 0,7761 | 79,25% | 0,7787 | 0,8463 |
| **TN5_Pruned** | `gini` | 5 | **0,02** | **1** | **2** | 0,7761 | **79,27%** | **0,7788** | 0,7724 |

#### 2. Phân loại 3 lớp (`Thấp` / `Trung bình` / `Cao`) ([`results/dt_classifier_3class_comparison.csv`](../results/dt_classifier_3class_comparison.csv))
- `TN1` (`gini, depth=3`, 8 lá): `CV F1-macro = 0,5568` | `Test Accuracy = 57,62%` | `Test F1-macro = 0,5554`.
- `TN2` (`gini, depth=5`, 32 lá): `CV F1-macro = 0,5548` | `Test Accuracy = 57,60%` | `Test F1-macro = 0,5550`.
- `TN3` (`gini, depth=8`, 164 lá): `CV F1-macro = 0,5501` | `Test Accuracy = 56,76%` | `Test F1-macro = 0,5373` (quá khớp rõ rệt).
- `TN4` (`entropy, depth=5`, 32 lá): `CV F1-macro = 0,5556` | `Test Accuracy = 57,57%` | `Test F1-macro = 0,5535`.
- **`TN5_Pruned` (`gini, depth=5, ccp_alpha=0,002`, 5 lá — Tốt nhất):** **`CV F1-macro = 0,5670`** | `Test Accuracy = 57,31%` | **`Test F1-macro = 0,5656`** | **`F1-weighted = 0,5829`**.

* **Phân tích chuyên sâu về Cô lập tham số & Cắt tỉa cây (xem [`results/Bieu_do_6_Cay_quyet_dinh_truc_quan.png`](../results/Bieu_do_6_Cay_quyet_dinh_truc_quan.png)):**
  - **Cô lập độ sâu (`TN1` $\rightarrow$ `TN2` $\rightarrow$ `TN3`):** Khi giữ cố định `gini` và `min_samples_leaf=50`, việc tăng độ sâu từ 3 lên 8 làm cây phình lên 138–164 lá nhưng `Test F1-macro` giảm ở cả bài toán 2 lớp lẫn 3 lớp.
  - **Cô lập hàm đo độ hỗn loạn (`TN2` vs `TN4`):** Tại cùng độ sâu 5 và `min_samples_leaf=50`, `gini` và `entropy` cho kết quả tương đương sát nhau (`79,25%` Accuracy, `0,7787` F1-macro), khẳng định việc lựa chọn hàm đo không làm thay đổi ranh giới quyết định chính.
  - **Vai trò của Cắt tỉa hậu nghiệm (`TN1` 8 lá vs `TN5_Pruned` 2 lá):** Trên cây `TN1` chưa cắt tỉa (`max_depth=3`), biến `Số xe bán H1` chiếm **100,00%** độ quan trọng ([`results/Bieu_do_4_Muc_do_quan_trong_dac_trung.png`](../results/Bieu_do_4_Muc_do_quan_trong_dac_trung.png)); toàn bộ 4 nút lá bên trái (`Số xe H1 <= 6,50`) đều dự đoán `Bình thường` và 4 nút lá bên phải (`Số xe H1 > 6,50`) đều dự đoán `Hiệu suất cao`. Khi áp dụng cắt tỉa `ccp_alpha=0,02` (`TN5_Pruned`), cây rút gọn về đúng **1 nút chia tối giản (2 lá)** ([`results/decision_tree_pruned_rules_vi.txt`](../results/decision_tree_pruned_rules_vi.txt)) mà **giữ nguyên 100% `Test Accuracy = 79,27%` và `F1-macro = 0,7788`**! Tuy nhiên, cây 3 tầng `TN1` vẫn có giá trị bổ trợ khi cần xếp hạng xác suất rủi ro/tiềm năng (chia thành 8 mức độ tin cậy từ `56,45%` đến `98,82%`, giúp `ROC-AUC` đạt `0,8457` so với `0,7724` của cây 2 lá). Ở bài toán 3 lớp, cắt tỉa `ccp_alpha=0,002` giúp nâng `F1-macro` từ `0,5554` lên **`0,5656`**.

---

### 4.4. Tập luật quyết định rút trích và Xếp hạng KPI nhân viên 12 tháng

- **Luật quyết định tối giản sau cắt tỉa (`TN5_Pruned` — 2 lá):**
  - `NẾU Số xe bán H1 <= 6,50` $\rightarrow$ **Bình thường** (tương đương $\le 6$ xe/6 tháng).
  - `NẾU Số xe bán H1 > 6,50` $\rightarrow$ **Hiệu suất cao** (tương đương $\ge 7$ xe/6 tháng).
- **Phân tầng độ tin cậy chi tiết trên cây `TN1` ([`results/decision_tree_rules_vi.csv`](../results/decision_tree_rules_vi.csv)):**
  - `Số xe bán H1 > 13,50` $\rightarrow$ **Hiệu suất cao** (`10.883` mẫu train, độ tin cậy **98,82%**).
  - `10,50 < Số xe bán H1 <= 13,50` $\rightarrow$ **Hiệu suất cao** (`4.945` mẫu, độ tin cậy **88,88%**).
  - `6,50 < Số xe bán H1 <= 8,50` $\rightarrow$ **Hiệu suất cao** (`9.510` mẫu, độ tin cậy **58,65%** — vùng chuyển tiếp cần theo dõi sát).
  - `Số xe bán H1 <= 3,50` $\rightarrow$ **Bình thường** (`27.222` mẫu, độ tin cậy **87,98%**).

- **Xếp hạng Điểm KPI tổng hợp chuẩn 12 tháng** trên **121.435 thực thể nhân viên** có $\ge 5$ giao dịch/năm ([`results/performance_tier_summary.csv`](../results/performance_tier_summary.csv) & [`results/top20_salespersons.csv`](../results/top20_salespersons.csv), sắp xếp đơn điệu nghiêm ngặt theo `diem_kpi_tong_hop`):
  - **Xuất sắc (10,00% – 12.144 NV):** TB `61,18` xe, `\$1.840.436,92` doanh số, Điểm KPI TB `94,84` (đứng đầu là định danh *Michael Smith*: `1.227` xe trong 12 tháng chuẩn, `\$36.732.173` doanh số, Điểm KPI `99,59`).
  - **Khá (25,00% – 30.358 NV):** TB `17,18` xe, `\$518.622,86` doanh số, Điểm KPI TB `77,16`.
  - **Trung bình (35,00% – 42.503 NV):** TB `8,51` xe, `\$257.910,19` doanh số, Điểm KPI TB `46,81`.
  - **Cần cải thiện (30,00% – 36.430 NV):** TB `5,49` xe, `\$157.867,64` doanh số, Điểm KPI TB `16,15`.

Chạy kiểm định tự động toàn dự án qua [`code/08_final_project_check.py`](../code/08_final_project_check.py) đạt tuyệt đối **100% toàn bộ các mục kiểm tra cấu trúc, số liệu, tính đơn điệu KPI và phương pháp luận**.

---

## 5. Tài liệu tham khảo

1. Jiawei Han, Micheline Kamber, Jian Pei (2011). *Data Mining: Concepts and Techniques* (3rd Edition). Morgan Kaufmann Publishers.
2. Ian H. Witten, Eibe Frank, Mark A. Hall, Christopher J. Pal (2016). *Data Mining: Practical Machine Learning Tools and Techniques* (4th Edition). Morgan Kaufmann (Tài liệu chính thức phần mềm Weka).
3. Leo Breiman, Jerome Friedman, Richard A. Olshen, Charles J. Stone (1984). *Classification and Regression Trees (CART)*. Wadsworth International Group.
4. Scikit-learn Developers. *Decision Trees & Minimal Cost-Complexity Pruning Documentation*. https://scikit-learn.org/stable/modules/tree.html
5. Pandas Development Team. *Pandas User Guide*. https://pandas.pydata.org/docs/
6. Suraj Jha (2023). *Car Sales Data (2.5M Transactions Synthetic Retail Benchmark Dataset)*. Kaggle Datasets. https://www.kaggle.com/datasets/surajjha101/car-sales-data
