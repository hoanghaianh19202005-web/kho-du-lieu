from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CANDIDATES = [
    BASE_DIR / "data" / "raw" / "car_sales_data.csv",
    BASE_DIR / "car_sales_data.csv",
]
DATA_PATH = next((p for p in DATA_CANDIDATES if p.exists()), DATA_CANDIDATES[0])

PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 100_000
RANDOM_STATE = 42
H1_START, H1_END = "2022-05-01", "2022-10-31"
H2_START, H2_END = "2022-11-01", "2023-04-30"

print("=" * 70)
print("TIEN XU LY VA TAO DAC TRUNG DU LIEU BAN HANG O TO")
print("=" * 70)

print("\nBuoc 1: Doc va lam sach du lieu goc...")
df = pd.read_csv(DATA_PATH)
rows_raw = len(df)

df = df.dropna().drop_duplicates()
df = df[(df["Sale Price"] > 0) & (df["Commission Rate"] > 0) & (df["Commission Earned"] > 0)]
rows_clean = len(df)

print(f"So ban ghi ban dau: {rows_raw:,}")
print(f"So ban ghi sau lam sach: {rows_clean:,} (da loai {rows_raw - rows_clean:,})")

# Trich xuat dac trung thoi gian va giao dich
df["Date"] = pd.to_datetime(df["Date"])
df["Month"] = df["Date"].dt.month
df["YearMonth"] = df["Date"].dt.to_period("M").astype(str)
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)
df["IsNewModelYear"] = (df["Car Year"] >= 2018).astype(int)
df["IsHighTicket"] = (df["Sale Price"] >= 40_000).astype(int)

# 1. Lay mau 100.000 giao dich dai dien de huan luyen mo hinh muc giao dich
print(f"\nBuoc 2: Lay mau ngau nhien {SAMPLE_SIZE:,} giao dich (random_state={RANDOM_STATE})...")
sampled_tx = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE).copy()
sampled_tx["Date"] = sampled_tx["Date"].dt.strftime("%Y-%m-%d")
sampled_tx.to_csv(PROCESSED_DIR / "sampled_transactions.csv", index=False, encoding="utf-8-sig")

# 2. Tach 2 giai doan H1 (6 thang dau) va H2 (6 thang cuoi) de du bao doanh so nhan vien
print("\nBuoc 3: Tong hop dac trung nhan vien theo 2 giai doan H1 -> H2...")
h1 = df[(df["Date"] >= H1_START) & (df["Date"] <= H1_END)].copy()
h2 = df[(df["Date"] >= H2_START) & (df["Date"] <= H2_END)].copy()

# Tinh tang truong giua nua sau H1 (thang 8-10) va nua dau H1 (thang 5-7)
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

# Giu lai nhan vien da co giao dich trong H1 de du bao sang H2 (tranh leakage)
sp_h1_h2 = g1.join(g2, how="left").fillna(0.0).reset_index()
sp_h1_h2["h2_so_xe"] = sp_h1_h2["h2_so_xe"].astype(int)
sp_h1_h2["la_nhan_vien_thuong_xuyen"] = (sp_h1_h2["h1_so_xe"] >= 3).astype(int)

# Gan nhan hieu suat H2 (2 lop va 3 lop)
sp_h1_h2["h2_hieu_suat_2lop"] = np.where(
    sp_h1_h2["h2_doanh_so"] >= 150_000, "Hiệu suất cao", "Bình thường"
)
sp_h1_h2["h2_hieu_suat_3lop"] = pd.cut(
    sp_h1_h2["h2_doanh_so"],
    bins=[-1, 60_000, 150_000, 1e12],
    labels=["Thấp", "Trung bình", "Cao"],
)

sp_h1_h2.to_csv(PROCESSED_DIR / "salesperson_h1_h2_features.csv", index=False, encoding="utf-8-sig")

# 3. Tong hop KPI toan ky (12 thang day du + ngay 2023-05-01) cho bang danh gia nhan vien
print("\nBuoc 4: Tong hop bang KPI toan bo nhan vien...")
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

sp_kpi["doanh_so_tb_thang"] = sp_kpi["tong_doanh_so"] / sp_kpi["so_thang_hoat_dong"]
sp_kpi.to_csv(PROCESSED_DIR / "salesperson_kpi_summary.csv", index=False, encoding="utf-8-sig")

# 4. Luu tom tat tien xu ly
active_count = int((sp_h1_h2["la_nhan_vien_thuong_xuyen"] == 1).sum())
prep_summary = pd.DataFrame([{
    "raw_rows": rows_raw,
    "clean_rows": rows_clean,
    "sampled_transactions": len(sampled_tx),
    "h1_transactions": len(h1),
    "h2_transactions": len(h2),
    "salespersons_total": len(sp_kpi),
    "salespersons_h1": len(sp_h1_h2),
    "salespersons_active_h1_ge3": active_count,
    "random_state": RANDOM_STATE,
}])
prep_summary.to_csv(PROCESSED_DIR / "preprocessing_summary.csv", index=False, encoding="utf-8-sig")

print("\n" + "=" * 70)
print("HOAN THANH TIEN XU LY DU LIEU")
print("=" * 70)
print(prep_summary.T.to_string(header=False))
print("\nCac tep da luu trong data/processed/:")
print("- sampled_transactions.csv")
print("- salesperson_h1_h2_features.csv")
print("- salesperson_kpi_summary.csv")
print("- preprocessing_summary.csv")
