from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("DANH GIA VA XEP HANG HIEU SUAT BAN HANG NHAN VIEN")
print("=" * 70)

kpi_df = pd.read_csv(PROCESSED_DIR / "salesperson_kpi_summary.csv", encoding="utf-8-sig")
active_kpi = kpi_df[kpi_df["tong_so_xe"] >= 5].copy()
print(f"Tong nhan vien trong du lieu: {len(kpi_df):,}")
print(f"So nhan vien hoat dong thuong xuyen (>= 5 xe/nam): {len(active_kpi):,}")

# Chuan hoa theo phan vi (percentile 0..100) de tinh diem KPI tong hop khong bi lech boi outlier
rev_score = active_kpi["tong_doanh_so"].rank(pct=True) * 100
vol_score = active_kpi["tong_so_xe"].rank(pct=True) * 100
comm_score = active_kpi["tong_hoa_hong"].rank(pct=True) * 100
cons_score = active_kpi["so_thang_hoat_dong"].rank(pct=True) * 100

active_kpi["diem_kpi_tong_hop"] = (
    0.40 * rev_score + 0.30 * vol_score + 0.20 * comm_score + 0.10 * cons_score
).round(2)

# Phan hang 4 muc theo phan vi diem KPI
q30 = active_kpi["diem_kpi_tong_hop"].quantile(0.30)
q65 = active_kpi["diem_kpi_tong_hop"].quantile(0.65)
q90 = active_kpi["diem_kpi_tong_hop"].quantile(0.90)


def assign_rank(score):
    if score >= q90:
        return "Xuất sắc"
    if score >= q65:
        return "Khá"
    if score >= q30:
        return "Trung bình"
    return "Cần cải thiện"


active_kpi["xep_loai_hieu_suat"] = active_kpi["diem_kpi_tong_hop"].apply(assign_rank)
active_kpi = active_kpi.sort_values(
    ["tong_doanh_so", "tong_so_xe"], ascending=[False, False]
).reset_index(drop=True)
active_kpi["thu_hang"] = active_kpi.index + 1

# Top 20 nhan vien xuat sac nhat
top20 = active_kpi.head(20)[
    [
        "thu_hang",
        "Salesperson",
        "tong_so_xe",
        "tong_doanh_so",
        "gia_ban_tb",
        "tong_hoa_hong",
        "so_thang_hoat_dong",
        "diem_kpi_tong_hop",
        "xep_loai_hieu_suat",
    ]
].copy()
top20.to_csv(RESULT_DIR / "top20_salespersons.csv", index=False, encoding="utf-8-sig")

# Thong ke theo nhom xep loai hieu suat
tier_order = ["Xuất sắc", "Khá", "Trung bình", "Cần cải thiện"]
tier_summary = (
    active_kpi.groupby("xep_loai_hieu_suat", as_index=False)
    .agg(
        so_nhan_vien=("Salesperson", "count"),
        so_xe_tb=("tong_so_xe", "mean"),
        doanh_so_tb=("tong_doanh_so", "mean"),
        hoa_hong_tb=("tong_hoa_hong", "mean"),
        diem_kpi_tb=("diem_kpi_tong_hop", "mean"),
    )
)
tier_summary["ty_le_phan_tram"] = (
    tier_summary["so_nhan_vien"] / len(active_kpi) * 100
).round(2)
tier_summary["xep_loai_hieu_suat"] = pd.Categorical(
    tier_summary["xep_loai_hieu_suat"], categories=tier_order, ordered=True
)
tier_summary = tier_summary.sort_values("xep_loai_hieu_suat")
for col in ["so_xe_tb", "doanh_so_tb", "hoa_hong_tb", "diem_kpi_tb"]:
    tier_summary[col] = tier_summary[col].round(2)

tier_summary.to_csv(RESULT_DIR / "performance_tier_summary.csv", index=False, encoding="utf-8-sig")

# Xuat bang danh gia chi tiet tieng Viet cho 500 nhan vien dung dau
eval_vi = active_kpi.head(500)[
    [
        "thu_hang",
        "Salesperson",
        "tong_so_xe",
        "tong_doanh_so",
        "gia_ban_tb",
        "ty_le_hh_tb",
        "tong_hoa_hong",
        "so_thang_hoat_dong",
        "so_hang_xe",
        "so_dong_xe",
        "diem_kpi_tong_hop",
        "xep_loai_hieu_suat",
    ]
].rename(columns={
    "thu_hang": "Thứ hạng",
    "Salesperson": "Nhân viên bán hàng",
    "tong_so_xe": "Tổng số xe bán",
    "tong_doanh_so": "Tổng doanh số (USD)",
    "gia_ban_tb": "Giá bán TB (USD)",
    "ty_le_hh_tb": "Tỷ lệ hoa hồng TB",
    "tong_hoa_hong": "Tổng hoa hồng (USD)",
    "so_thang_hoat_dong": "Số tháng hoạt động",
    "so_hang_xe": "Số hãng xe đã bán",
    "so_dong_xe": "Số dòng xe đã bán",
    "diem_kpi_tong_hop": "Điểm KPI tổng hợp",
    "xep_loai_hieu_suat": "Xếp loại hiệu suất",
})
eval_vi.to_csv(RESULT_DIR / "salesperson_evaluation_vi.csv", index=False, encoding="utf-8-sig")

print("\nTOP 10 NHAN VIEN XUAT SAC NHAT:")
print(top20.head(10).to_string(index=False))

print("\nTHONG KE THEO NHOM XEP LOAI HIEU SUAT:")
print(tier_summary.to_string(index=False))

print("\nDa luu:")
print("- results/top20_salespersons.csv")
print("- results/performance_tier_summary.csv")
print("- results/salesperson_evaluation_vi.csv")
