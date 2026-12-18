from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CANDIDATES = [
    BASE_DIR / "data" / "raw" / "car_sales_data.csv",
    BASE_DIR / "car_sales_data.csv",
]
DATA_PATH = next((p for p in DATA_CANDIDATES if p.exists()), DATA_CANDIDATES[0])

PROCESSED_DIR = BASE_DIR / "data" / "processed"
WEKA_DIR = BASE_DIR / "data" / "weka"
RESULT_DIR = BASE_DIR / "results"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
WEKA_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 100_000
WEKA_SAMPLE_SIZE = 5_000
RANDOM_STATE = 42
FULL_YEAR_START, FULL_YEAR_END = "2022-05-01", "2023-04-30"
H1_START, H1_END = "2022-05-01", "2022-10-31"
H2_START, H2_END = "2022-11-01", "2023-04-30"

FEATURE_COLS = [
    "h1_so_xe",
    "h1_doanh_so",
    "h1_gia_ban_tb",
    "h1_gia_ban_max",
    "h1_gia_ban_std",
    "h1_ty_le_hh_tb",
    "h1_tong_hoa_hong",
    "h1_so_thang_hoat_dong",
    "h1_so_hang_xe",
    "h1_so_dong_xe",
    "h1_ty_le_cuoi_tuan",
    "h1_ty_le_xe_doi_moi",
    "h1_ty_le_xe_gia_cao",
    "h1_doanh_so_nua_dau",
    "h1_doanh_so_nua_sau",
    "h1_tang_truong_noi_ky",
]


def export_weka_arff(df_active, output_path, sample_size=WEKA_SAMPLE_SIZE, random_state=RANDOM_STATE):
    """Xuất tệp định dạng chuẩn .arff (lấy mẫu phân tầng) để chạy trực tiếp J48/REPTree trên Weka."""
    if len(df_active) > sample_size:
        weka_df, _ = train_test_split(
            df_active,
            train_size=sample_size,
            random_state=random_state,
            stratify=df_active["h2_hieu_suat_2lop"],
        )
    else:
        weka_df = df_active.copy()

    lines = [
        "% Bo du lieu dac trung nhan vien H1 -> H2 (Mau phan tang 5.000 nhan vien thuong xuyen)",
        "% Su dung truc tiep trong Weka Explorer -> Classify -> trees -> J48",
        "@relation car_sales_salesperson_performance_h1_h2",
        "",
    ]
    for col in FEATURE_COLS:
        lines.append(f"@attribute {col} numeric")
    lines.append("@attribute h2_hieu_suat_2lop {Binh_thuong,Hieu_suat_cao}")
    lines.append("")
    lines.append("@data")

    label_map = {"Bình thường": "Binh_thuong", "Hiệu suất cao": "Hieu_suat_cao"}
    for _, row in weka_df.iterrows():
        vals = [f"{float(row[c]):.4f}" if isinstance(row[c], float) else str(row[c]) for c in FEATURE_COLS]
        vals.append(label_map[row["h2_hieu_suat_2lop"]])
        lines.append(",".join(vals))

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


print("=" * 72)
print("TIEN XU LY VA TAO DAC TRUNG DU LIEU BAN HANG O TO (CHUAN HOA 12 THANG)")
print("=" * 72)

print("\nBuoc 1: Doc va lam sach dong nhat du lieu goc...")
df = pd.read_csv(DATA_PATH)
rows_raw = len(df)

df = df.dropna().drop_duplicates()
df = df[(df["Sale Price"] > 0) & (df["Commission Rate"] > 0) & (df["Commission Earned"] > 0)].copy()
rows_valid_positive = len(df)

# Chuyển đổi thời gian và loại bỏ đồng nhất ngày lẻ 2023-05-01 trên TOÀN BỘ các bảng hạ nguồn
# để đảm bảo kỳ quan sát tròn đúng 12 tháng (01/05/2022 - 30/04/2023), không phát sinh tháng thứ 13.
df["Date"] = pd.to_datetime(df["Date"])
df = df[(df["Date"] >= FULL_YEAR_START) & (df["Date"] <= FULL_YEAR_END)].copy()
rows_clean_12m = len(df)
rows_removed_partial_day = rows_valid_positive - rows_clean_12m

print(f"So ban ghi goc ban dau: {rows_raw:,}")
print(f"So ban ghi hop le duong: {rows_valid_positive:,}")
print(f"Da loai ngay le ngoai chu ky 12 thang (2023-05-01): {rows_removed_partial_day:,} dong")
print(f"So ban ghi sach tron 12 thang (05/2022 - 04/2023): {rows_clean_12m:,}")

# Trích xuất đặc trưng thời gian và giao dịch
df["Month"] = df["Date"].dt.month
df["YearMonth"] = df["Date"].dt.to_period("M").astype(str)
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)
df["IsNewModelYear"] = (df["Car Year"] >= 2018).astype(int)
df["IsHighTicket"] = (df["Sale Price"] >= 40_000).astype(int)

# 1. Lấy mẫu ngẫu nhiên 100.000 giao dịch từ tập dữ liệu sạch 12 tháng
print(f"\nBuoc 2: Lay mau ngau nhien {SAMPLE_SIZE:,} giao dich (random_state={RANDOM_STATE})...")
sampled_tx = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE).copy()
sampled_tx["Date"] = sampled_tx["Date"].dt.strftime("%Y-%m-%d")
sampled_tx.to_csv(PROCESSED_DIR / "sampled_transactions.csv", index=False, encoding="utf-8-sig")

# 2. Tách 2 giai đoạn H1 (6 tháng đầu) và H2 (6 tháng cuối)
print("\nBuoc 3: Tong hop dac trung nhan vien theo 2 giai doan H1 -> H2...")
h1 = df[(df["Date"] >= H1_START) & (df["Date"] <= H1_END)].copy()
h2 = df[(df["Date"] >= H2_START) & (df["Date"] <= H2_END)].copy()

h1["is_h1_late"] = (h1["Month"] >= 8).astype(int)
h1_early_rev = h1[h1["is_h1_late"] == 0].groupby("Salesperson")["Sale Price"].sum()
h1_late_rev = h1[h1["is_h1_late"] == 1].groupby("Salesperson")["Sale Price"].sum()

g1 = h1.groupby("Salesperson").agg(
    h1_so_xe=("Sale Price", "count"),
    h1_doanh_so=("Sale Price", "sum"),
    h1_gia_ban_tb=("Sale Price", "mean"),
    h1_gia_ban_max=("Sale Price", "max"),
    h1_gia_ban_std=("Sale Price", "std"),
    h1_ty_le_hh_tb=("Commission Rate", "mean"),
    h1_tong_hoa_hong=("Commission Earned", "sum"),
    h1_so_thang_hoat_dong=("YearMonth", "nunique"),
    h1_so_hang_xe=("Car Make", "nunique"),
    h1_so_dong_xe=("Car Model", "nunique"),
    h1_ty_le_cuoi_tuan=("IsWeekend", "mean"),
    h1_ty_le_xe_doi_moi=("IsNewModelYear", "mean"),
    h1_ty_le_xe_gia_cao=("IsHighTicket", "mean"),
).fillna(0.0)

g1["h1_doanh_so_nua_dau"] = g1.index.map(h1_early_rev).fillna(0.0)
g1["h1_doanh_so_nua_sau"] = g1.index.map(h1_late_rev).fillna(0.0)
g1["h1_tang_truong_noi_ky"] = g1["h1_doanh_so_nua_sau"] - g1["h1_doanh_so_nua_dau"]

g2 = h2.groupby("Salesperson").agg(
    h2_so_xe=("Sale Price", "count"),
    h2_doanh_so=("Sale Price", "sum"),
    h2_tong_hoa_hong=("Commission Earned", "sum"),
)

sp_h1_h2 = g1.join(g2, how="left").fillna(0.0).reset_index()
sp_h1_h2["h2_so_xe"] = sp_h1_h2["h2_so_xe"].astype(int)
sp_h1_h2["la_nhan_vien_thuong_xuyen"] = (sp_h1_h2["h1_so_xe"] >= 3).astype(int)

sp_h1_h2["h2_hieu_suat_2lop"] = np.where(
    sp_h1_h2["h2_doanh_so"] >= 150_000, "Hiệu suất cao", "Bình thường"
)
sp_h1_h2["h2_hieu_suat_3lop"] = pd.cut(
    sp_h1_h2["h2_doanh_so"],
    bins=[-1, 60_000, 150_000, 1e12],
    labels=["Thấp", "Trung bình", "Cao"],
)

sp_h1_h2.to_csv(PROCESSED_DIR / "salesperson_h1_h2_features.csv", index=False, encoding="utf-8-sig")

# Xuất tệp .arff phục vụ thực nghiệm đối chứng trên phần mềm Weka Explorer
active_h1_df = sp_h1_h2[sp_h1_h2["la_nhan_vien_thuong_xuyen"] == 1].copy()
weka_arff_path = WEKA_DIR / "salesperson_h1_h2_active_5k.arff"
export_weka_arff(active_h1_df, weka_arff_path)
print(f"Da xuat tep Weka ARFF ({WEKA_SAMPLE_SIZE:,} mau phan tang): {weka_arff_path}")

# 3. Tổng hợp KPI toàn kỳ đúng 12 tháng đầy đủ (05/2022 - 04/2023), tối đa 12 tháng hoạt động
print("\nBuoc 4: Tong hop bang KPI toan bo nhan vien trong 12 thang chuan...")
sp_kpi = df.groupby("Salesperson").agg(
    tong_so_xe=("Sale Price", "count"),
    tong_doanh_so=("Sale Price", "sum"),
    gia_ban_tb=("Sale Price", "mean"),
    gia_ban_max=("Sale Price", "max"),
    ty_le_hh_tb=("Commission Rate", "mean"),
    tong_hoa_hong=("Commission Earned", "sum"),
    so_thang_hoat_dong=("YearMonth", "nunique"),
    so_hang_xe=("Car Make", "nunique"),
    so_dong_xe=("Car Model", "nunique"),
    ty_le_cuoi_tuan=("IsWeekend", "mean"),
    ty_le_xe_doi_moi=("IsNewModelYear", "mean"),
    ty_le_xe_gia_cao=("IsHighTicket", "mean"),
).reset_index()

assert int(sp_kpi["so_thang_hoat_dong"].max()) <= 12, "Loi logic: so_thang_hoat_dong vuot qua 12 thang!"
sp_kpi["doanh_so_tb_thang"] = sp_kpi["tong_doanh_so"] / sp_kpi["so_thang_hoat_dong"]
sp_kpi.to_csv(PROCESSED_DIR / "salesperson_kpi_summary.csv", index=False, encoding="utf-8-sig")

# 4. Lưu tóm tắt tiền xử lý vào cả data/processed/ và results/ (để theo dõi trên Git)
active_count = int(len(active_h1_df))
prep_summary = pd.DataFrame([{
    "raw_rows": rows_raw,
    "valid_positive_rows": rows_valid_positive,
    "removed_partial_day_2023_05_01_rows": rows_removed_partial_day,
    "clean_12m_rows": rows_clean_12m,
    "sampled_transactions": len(sampled_tx),
    "weka_arff_samples": WEKA_SAMPLE_SIZE,
    "h1_transactions": len(h1),
    "h2_transactions": len(h2),
    "salespersons_12m_total": len(sp_kpi),
    "salespersons_h1": len(sp_h1_h2),
    "salespersons_active_h1_ge3": active_count,
    "max_active_months_12m": int(sp_kpi["so_thang_hoat_dong"].max()),
    "random_state": RANDOM_STATE,
}])
prep_summary.to_csv(PROCESSED_DIR / "preprocessing_summary.csv", index=False, encoding="utf-8-sig")
prep_summary.to_csv(RESULT_DIR / "preprocessing_summary.csv", index=False, encoding="utf-8-sig")

print("\n" + "=" * 72)
print("HOAN THANH TIEN XU LY DU LIEU")
print("=" * 72)
print(prep_summary.T.to_string(header=False))
