from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300


def save_chart(filename):
    path = RESULT_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Da tao: {path.name}")


print("=" * 68)
print("TAO BIEU DO TRUC QUAN HOA KET QUA")
print("=" * 68)

# =====================================================================
# BIEU DO 1: DOANH SO VA SO XE BAN THEO THANG (12 THANG DAY DU)
# =====================================================================
monthly_df = pd.read_csv(RESULT_DIR / "monthly_sales_summary.csv", encoding="utf-8-sig")
monthly_full = monthly_df[monthly_df["Month"] != "2023-05"].copy()

fig, ax1 = plt.subplots(figsize=(12, 6))
x = np.arange(len(monthly_full))
rev_bil = monthly_full["tong_doanh_so"] / 1e9

bars = ax1.bar(x, rev_bil, width=0.58, color="#2E86AB", alpha=0.85, label="Tổng doanh số (tỷ USD)")
ax1.set_title("DOANH SỐ VÀ SỐ LƯỢNG XE BÁN THEO THÁNG (05/2022 - 04/2023)", fontsize=13, fontweight="bold")
ax1.set_xlabel("Tháng")
ax1.set_ylabel("Tổng doanh số (Tỷ USD)", color="#2E86AB")
ax1.set_xticks(x)
ax1.set_xticklabels(monthly_full["Month"], rotation=30, ha="right")
ax1.set_ylim(0, rev_bil.max() * 1.18)
ax1.grid(axis="y", linestyle="--", alpha=0.3)

for bar, val in zip(bars, rev_bil):
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        val + 0.08,
        f"{val:.2f}",
        ha="center",
        fontsize=8,
        color="#1B4F72",
    )

ax2 = ax1.twinx()
tx_k = monthly_full["so_giao_dich"] / 1e3
ax2.plot(x, tx_k, color="#E67E22", marker="o", linewidth=2.2, label="Số xe bán (nghìn xe)")
ax2.set_ylabel("Số xe bán (Nghìn xe)", color="#E67E22")
ax2.set_ylim(0, tx_k.max() * 1.18)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right")

save_chart("Bieu_do_1_Doanh_so_theo_thang.png")

# =====================================================================
# BIEU DO 2: BASELINE VS DECISION TREE REGRESSOR & DOI CHUNG LEAKAGE HOA HONG
# =====================================================================
reg_df = pd.read_csv(RESULT_DIR / "dt_regressor_comparison.csv", encoding="utf-8-sig")
reg_plot = reg_df[reg_df["experiment"] != "Baseline_Mean"].copy()
tx_reg_df = pd.read_csv(RESULT_DIR / "dt_transaction_commission_comparison.csv", encoding="utf-8-sig")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8))

x1 = np.arange(len(reg_plot))
w = 0.34
b1 = ax1.bar(x1 - w / 2, reg_plot["cv5_r2"], w, label="5-Fold CV R² (Train)", color="#5DADE2")
b2 = ax1.bar(x1 + w / 2, reg_plot["test_r2"], w, label="Test R²", color="#1B4F72")
ax1.set_title("DỰ BÁO DOANH SỐ H2: BASELINE OLS VS CÂY HỒI QUY", fontsize=11.5, fontweight="bold")
ax1.set_xticks(x1)
labels_x1 = [
    "OLS 1 biến\n(Baseline)" if r["experiment"] == "Baseline_OLS" else f"{r['experiment']}\n(depth={r['max_depth']})"
    for _, r in reg_plot.iterrows()
]
ax1.set_xticklabels(labels_x1, fontsize=9)
ax1.set_ylabel("Hệ số xác định R²")
ax1.set_ylim(0, 1.08)
ax1.legend()
ax1.grid(axis="y", linestyle="--", alpha=0.3)
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.4f}", ha="center", fontsize=8)

no_leak = tx_reg_df[tx_reg_df["regime"] == "NoLeakage"].reset_index(drop=True)
approx = tx_reg_df[tx_reg_df["regime"] == "FormulaApprox"].reset_index(drop=True)
x2 = np.arange(len(no_leak))
b3 = ax2.bar(x2 - w / 2, no_leak["test_r2"], w, label="Không rò rỉ (ẩn Commission Rate)", color="#E67E22")
b4 = ax2.bar(x2 + w / 2, approx["test_r2"], w, label="Xấp xỉ hàm P×R (có Commission Rate)", color="#1E8449")
ax2.set_title("HOA HỒNG GIAO DỊCH: KHÔNG RÒ RỈ VS XẤP XỈ CÔNG THỨC", fontsize=11.5, fontweight="bold")
ax2.set_xticks(x2)
ax2.set_xticklabels([f"TN{i+1}\n(depth={r['max_depth']})" for i, (_, r) in enumerate(no_leak.iterrows())], fontsize=9)
ax2.set_ylabel("Test R²")
ax2.set_ylim(0, 1.12)
ax2.legend(fontsize=8.5)
ax2.grid(axis="y", linestyle="--", alpha=0.3)
for bars in (b3, b4):
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.4f}", ha="center", fontsize=8)

save_chart("Bieu_do_2_So_sanh_DecisionTree_Regressor.png")

# =====================================================================
# BIEU DO 3: SO SANH 5 THUC NGHIEM DECISION TREE CLASSIFIER (CO LAP & CAT TIA)
# =====================================================================
cls2_df = pd.read_csv(RESULT_DIR / "dt_classifier_comparison.csv", encoding="utf-8-sig")
cls3_df = pd.read_csv(RESULT_DIR / "dt_classifier_3class_comparison.csv", encoding="utf-8-sig")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))
x = np.arange(len(cls2_df))
w = 0.34

def fmt_cls_label(r):
    if r["experiment"] == "TN5_Pruned":
        return f"TN5_Pruned\n(ccp, {int(r['n_leaves'])} lá)"
    return f"{r['experiment']}\n({r['criterion']}, d={r['max_depth']})"

b1 = ax1.bar(x - w / 2, cls2_df["test_accuracy"] * 100, w, label="Test Accuracy (%)", color="#AF7AC5")
b2 = ax1.bar(x + w / 2, cls2_df["f1_macro"] * 100, w, label="Test F1-macro (%)", color="#6C3483")
ax1.set_title("PHÂN LOẠI 2 LỚP HIỆU SUẤT (CÔ LẬP THAM SỐ & CẮT TỈA)", fontsize=11.5, fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels([fmt_cls_label(r) for _, r in cls2_df.iterrows()], fontsize=8.5)
ax1.set_ylabel("Phần trăm (%)")
ax1.set_ylim(0, 100)
ax1.legend()
ax1.grid(axis="y", linestyle="--", alpha=0.3)
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.2f}%", ha="center", fontsize=7.8)

b3 = ax2.bar(x - w / 2, cls3_df["test_accuracy"] * 100, w, label="Test Accuracy (%)", color="#F5B041")
b4 = ax2.bar(x + w / 2, cls3_df["f1_macro"] * 100, w, label="Test F1-macro (%)", color="#B9770E")
ax2.set_title("PHÂN LOẠI 3 LỚP HIỆU SUẤT (THẤP / TB / CAO)", fontsize=11.5, fontweight="bold")
ax2.set_xticks(x)
ax2.set_xticklabels([fmt_cls_label(r) for _, r in cls3_df.iterrows()], fontsize=8.5)
ax2.set_ylabel("Phần trăm (%)")
ax2.set_ylim(0, 100)
ax2.legend()
ax2.grid(axis="y", linestyle="--", alpha=0.3)
for bars in (b3, b4):
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.2f}%", ha="center", fontsize=7.8)

save_chart("Bieu_do_3_So_sanh_DecisionTree_Classifier.png")

# =====================================================================
# BIEU DO 4: MUC DO QUAN TRONG DAC TRUNG (FEATURE IMPORTANCE)
# =====================================================================
fi_reg = pd.read_csv(RESULT_DIR / "dt_regressor_feature_importance.csv", encoding="utf-8-sig").head(8)
fi_cls = pd.read_csv(RESULT_DIR / "dt_classifier_feature_importance.csv", encoding="utf-8-sig").head(8)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

y1 = np.arange(len(fi_reg))
bars1 = ax1.barh(y1, fi_reg["importance_percent"], color="#2E86AB")
ax1.set_yticks(y1)
ax1.set_yticklabels(fi_reg["feature_vi"], fontsize=9)
ax1.invert_yaxis()
ax1.set_title("TOP 8 ĐẶC TRƯNG - DỰ ĐOÁN DOANH SỐ (TN2)", fontsize=12, fontweight="bold")
ax1.set_xlabel("Mức độ quan trọng (%)")
ax1.set_xlim(0, max(fi_reg["importance_percent"].max() * 1.18, 10))
ax1.grid(axis="x", linestyle="--", alpha=0.3)
for bar, val in zip(bars1, fi_reg["importance_percent"]):
    ax1.text(val + 0.8, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.5)

y2 = np.arange(len(fi_cls))
bars2 = ax2.barh(y2, fi_cls["importance_percent"], color="#8E44AD")
ax2.set_yticks(y2)
ax2.set_yticklabels(fi_cls["feature_vi"], fontsize=9)
ax2.invert_yaxis()
ax2.set_title("TOP 8 ĐẶC TRƯNG - PHÂN LOẠI HIỆU SUẤT", fontsize=12, fontweight="bold")
ax2.set_xlabel("Mức độ quan trọng (%)")
ax2.set_xlim(0, max(fi_cls["importance_percent"].max() * 1.18, 10))
ax2.grid(axis="x", linestyle="--", alpha=0.3)
for bar, val in zip(bars2, fi_cls["importance_percent"]):
    ax2.text(val + 0.8, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.5)

save_chart("Bieu_do_4_Muc_do_quan_trong_dac_trung.png")

# =====================================================================
# BIEU DO 5: MA TRAN NHAM LAN & PHAN BO XEP LOAI HIEU SUAT
# =====================================================================
cm2 = pd.read_csv(RESULT_DIR / "confusion_matrix_2class.csv", index_col=0, encoding="utf-8-sig")
tier_df = pd.read_csv(RESULT_DIR / "performance_tier_summary.csv", encoding="utf-8-sig")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

ax1.imshow(cm2.values, cmap="Blues")
ax1.set_title("MA TRẬN NHẦM LẪN (PHÂN LOẠI 2 LỚP)", fontsize=12, fontweight="bold")
ax1.set_xticks(np.arange(len(cm2.columns)))
ax1.set_yticks(np.arange(len(cm2.index)))
ax1.set_xticklabels(cm2.columns, fontsize=9)
ax1.set_yticklabels(cm2.index, fontsize=9)
thresh = cm2.values.max() / 2.0
for i in range(cm2.shape[0]):
    for j in range(cm2.shape[1]):
        val = cm2.values[i, j]
        color = "white" if val > thresh else "black"
        ax1.text(j, i, f"{val:,}", ha="center", va="center", color=color, fontsize=11, fontweight="bold")

colors_tier = ["#27AE60", "#2980B9", "#F39C12", "#C0392B"]
bars_t = ax2.bar(tier_df["xep_loai_hieu_suat"], tier_df["so_nhan_vien"], color=colors_tier)
ax2.set_title("PHÂN BỐ XẾP LOẠI HIỆU SUẤT NHÂN VIÊN (>= 5 XE/12 THÁNG)", fontsize=11.5, fontweight="bold")
ax2.set_ylabel("Số lượng nhân viên")
ax2.set_ylim(0, tier_df["so_nhan_vien"].max() * 1.18)
ax2.grid(axis="y", linestyle="--", alpha=0.3)
for bar, (_, row) in zip(bars_t, tier_df.iterrows()):
    h = bar.get_height()
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        h + tier_df["so_nhan_vien"].max() * 0.02,
        f"{int(h):,}\n({row['ty_le_phan_tram']:.1f}%)",
        ha="center",
        fontsize=9,
    )

save_chart("Bieu_do_5_Ma_tran_nham_lan_va_phan_bo_hieu_suat.png")

# =====================================================================
# BIEU DO 6: SO SANH CAY TRUOC CAT TIA (TN1 - 8 LA) VA SAU CAT TIA (TN5 - 2 LA)
# =====================================================================
sp_df = pd.read_csv(PROCESSED_DIR / "salesperson_h1_h2_features.csv", encoding="utf-8-sig")
active_df = sp_df[sp_df["la_nhan_vien_thuong_xuyen"] == 1].copy()

feature_map_vi = {
    "h1_so_xe": "Số xe H1",
    "h1_doanh_so": "Doanh số H1",
    "h1_gia_ban_tb": "Giá bán TB H1",
    "h1_gia_ban_max": "Giá max H1",
    "h1_gia_ban_std": "Độ lệch giá H1",
    "h1_ty_le_hh_tb": "Tỷ lệ HH TB H1",
    "h1_tong_hoa_hong": "Tổng HH H1",
    "h1_so_thang_hoat_dong": "Số tháng H1",
    "h1_so_hang_xe": "Số hãng xe H1",
    "h1_so_dong_xe": "Số dòng xe H1",
    "h1_ty_le_cuoi_tuan": "Tỷ lệ cuối tuần",
    "h1_ty_le_xe_doi_moi": "Tỷ lệ xe mới",
    "h1_ty_le_xe_gia_cao": "Tỷ lệ xe >=40k",
    "h1_doanh_so_nua_dau": "DS 3T đầu H1",
    "h1_doanh_so_nua_sau": "DS 3T sau H1",
    "h1_tang_truong_noi_ky": "Tăng trưởng H1",
}
feats = list(feature_map_vi.keys())
X_tr, X_te, y_tr, y_te = train_test_split(
    active_df[feats], active_df["h2_hieu_suat_2lop"],
    test_size=0.2, random_state=42, stratify=active_df["h2_hieu_suat_2lop"]
)
clf_unpruned = DecisionTreeClassifier(criterion="gini", max_depth=3, min_samples_leaf=50, random_state=42).fit(X_tr, y_tr)
clf_pruned = DecisionTreeClassifier(criterion="gini", max_depth=5, min_samples_leaf=50, ccp_alpha=0.02, random_state=42).fit(X_tr, y_tr)

fig, (ax_l, ax_r) = plt.subplots(
    1, 2, figsize=(22, 9), gridspec_kw={"width_ratios": [2.6, 1.0]}
)
plot_tree(
    clf_unpruned,
    feature_names=[feature_map_vi[c] for c in feats],
    class_names=list(clf_unpruned.classes_),
    filled=True,
    rounded=True,
    fontsize=9,
    proportion=True,
    ax=ax_l,
)
ax_l.set_title("TRƯỚC CẮT TỈA (TN1: DEPTH=3, 8 LÁ - PHÂN TẦNG ĐỘ TIN CẬY)", fontsize=12.5, fontweight="bold")

plot_tree(
    clf_pruned,
    feature_names=[feature_map_vi[c] for c in feats],
    class_names=list(clf_pruned.classes_),
    filled=True,
    rounded=True,
    fontsize=10,
    proportion=True,
    ax=ax_r,
)
ax_r.set_title("SAU CẮT TỈA CCP_ALPHA (TN5: 2 LÁ - CÙNG ACCURACY 79,27%)", fontsize=12.5, fontweight="bold")

save_chart("Bieu_do_6_Cay_quyet_dinh_truc_quan.png")

# =====================================================================
# BIEU DO 7: TOP 10 NHAN VIEN DUNG DAU THEO DIEM KPI TONG HOP (12 THANG)
# =====================================================================
top10 = pd.read_csv(RESULT_DIR / "top20_salespersons.csv", encoding="utf-8-sig").head(10)

plt.figure(figsize=(12.5, 6.5))
y = np.arange(len(top10))
rev_m = top10["tong_doanh_so"] / 1e6
bars = plt.barh(y, rev_m, color="#1F618D")
plt.yticks(
    y,
    [f"#{int(r['thu_hang'])} {r['Salesperson']} (KPI: {r['diem_kpi_tong_hop']:.2f} | {int(r['tong_so_xe'])} xe)" for _, r in top10.iterrows()],
    fontsize=9.5,
)
plt.gca().invert_yaxis()
plt.title("TOP 10 THỰC THỂ NHÂN VIÊN ĐỨNG ĐẦU BẢNG XẾP HẠNG KPI (12 THÁNG CHUẨN)", fontsize=12.5, fontweight="bold")
plt.xlabel("Tổng doanh số 12 tháng (Triệu USD)")
plt.xlim(0, rev_m.max() * 1.18)
plt.grid(axis="x", linestyle="--", alpha=0.3)

for bar, val in zip(bars, rev_m):
    plt.text(val + 0.4, bar.get_y() + bar.get_height() / 2, f"${val:.2f}M", va="center", fontsize=9)

save_chart("Bieu_do_7_Top10_nhan_vien_xuat_sac.png")

print("\n" + "=" * 68)
print("DA HOAN THANH TAO 7 BIEU DO TRUC QUAN HOA")
print("=" * 68)
