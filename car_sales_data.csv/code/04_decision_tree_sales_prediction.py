from pathlib import Path
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, export_text

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

FEATURE_LABELS_VI = {
    "h1_so_xe": "Số xe bán H1",
    "h1_doanh_so": "Tổng doanh số H1 (USD)",
    "h1_gia_ban_tb": "Giá bán trung bình H1 (USD)",
    "h1_gia_ban_max": "Giá bán cao nhất H1 (USD)",
    "h1_gia_ban_std": "Độ lệch chuẩn giá bán H1",
    "h1_ty_le_hh_tb": "Tỷ lệ hoa hồng TB H1",
    "h1_tong_hoa_hong": "Tổng hoa hồng H1 (USD)",
    "h1_so_thang_hoat_dong": "Số tháng hoạt động H1",
    "h1_so_hang_xe": "Số hãng xe đã bán H1",
    "h1_so_dong_xe": "Số dòng xe đã bán H1",
    "h1_ty_le_cuoi_tuan": "Tỷ lệ bán cuối tuần H1",
    "h1_ty_le_xe_doi_moi": "Tỷ lệ xe đời mới (>=2018) H1",
    "h1_ty_le_xe_gia_cao": "Tỷ lệ xe giá cao (>=40k) H1",
    "h1_doanh_so_nua_dau": "Doanh số 3 tháng đầu H1",
    "h1_doanh_so_nua_sau": "Doanh số 3 tháng sau H1",
    "h1_tang_truong_noi_ky": "Tăng trưởng nội kỳ H1",
}

FEATURE_COLS = list(FEATURE_LABELS_VI.keys())

print("=" * 70)
print("MO HINH CAY QUYET DINH DU DOAN DOANH SO (DECISION TREE REGRESSOR)")
print("=" * 70)

# =====================================================================
# PHAN 1: DU DOAN DOANH SO NHAN VIEN GIAI DOAN H2 TU DAC TRUNG H1
# =====================================================================
print("\n[PHAN 1] Du doan doanh so nhan vien giai doan H2 (6 thang cuoi)")

sp_df = pd.read_csv(PROCESSED_DIR / "salesperson_h1_h2_features.csv", encoding="utf-8-sig")
X = sp_df[FEATURE_COLS]
y = sp_df["h2_doanh_so"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"Tap huan luyen: {len(X_train):,} nhan vien | Tap kiem thu: {len(X_test):,} nhan vien")

experiments_sp = [
    {"experiment": "TN1", "max_depth": 3, "min_samples_leaf": 50, "min_samples_split": 100},
    {"experiment": "TN2", "max_depth": 5, "min_samples_leaf": 20, "min_samples_split": 40},
    {"experiment": "TN3", "max_depth": 10, "min_samples_leaf": 5, "min_samples_split": 10},
]

reg_results = []
best_model = None
best_r2 = float("-inf")
best_name = ""
tn1_model = None

for cfg in experiments_sp:
    model = DecisionTreeRegressor(
        max_depth=cfg["max_depth"],
        min_samples_leaf=cfg["min_samples_leaf"],
        min_samples_split=cfg["min_samples_split"],
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    train_r2 = r2_score(y_train, pred_train)
    test_r2 = r2_score(y_test, pred_test)
    test_mae = mean_absolute_error(y_test, pred_test)
    test_rmse = root_mean_squared_error(y_test, pred_test)

    reg_results.append({
        "experiment": cfg["experiment"],
        "max_depth": cfg["max_depth"],
        "min_samples_leaf": cfg["min_samples_leaf"],
        "actual_depth": model.get_depth(),
        "n_leaves": model.get_n_leaves(),
        "train_r2": round(train_r2, 4),
        "test_r2": round(test_r2, 4),
        "test_mae_usd": round(test_mae, 2),
        "test_rmse_usd": round(test_rmse, 2),
    })

    if cfg["experiment"] == "TN1":
        tn1_model = model

    if test_r2 > best_r2:
        best_r2 = test_r2
        best_model = model
        best_name = cfg["experiment"]

reg_comp_df = pd.DataFrame(reg_results)
reg_comp_df.to_csv(RESULT_DIR / "dt_regressor_comparison.csv", index=False, encoding="utf-8-sig")

print("\nBANG SO SANH 3 THUC NGHIEM DU DOAN DOANH SO H2:")
print(reg_comp_df.to_string(index=False))
print(f"Mo hinh tot nhat theo Test R2: {best_name} (R2 = {best_r2:.4f})")

# Luu Feature Importance cua mo hinh tot nhat
fi_df = pd.DataFrame({
    "feature": FEATURE_COLS,
    "feature_vi": [FEATURE_LABELS_VI[c] for c in FEATURE_COLS],
    "importance": best_model.feature_importances_,
}).sort_values("importance", ascending=False)
fi_df["importance_percent"] = (fi_df["importance"] * 100).round(2)
fi_df.to_csv(RESULT_DIR / "dt_regressor_feature_importance.csv", index=False, encoding="utf-8-sig")

# Luu mau du doan tren tap kiem thu
pred_best = best_model.predict(X_test)
pred_sample = pd.DataFrame({
    "Salesperson": sp_df.loc[X_test.index, "Salesperson"].values,
    "h1_doanh_so": X_test["h1_doanh_so"].values,
    "h2_doanh_so_thuc_te": y_test.values,
    "h2_doanh_so_du_doan": pred_best.round(2),
})
pred_sample["sai_so_tuyet_doi"] = (
    pred_sample["h2_doanh_so_thuc_te"] - pred_sample["h2_doanh_so_du_doan"]
).abs().round(2)
pred_sample.head(1000).to_csv(
    RESULT_DIR / "dt_regressor_predictions_sample.csv", index=False, encoding="utf-8-sig"
)

# Xuat luat cua cay TN1 (do sau 3) de de doc va trinh bay bao cao
rules_text = export_text(tn1_model, feature_names=[FEATURE_LABELS_VI[c] for c in FEATURE_COLS])
(RESULT_DIR / "dt_regressor_rules.txt").write_text(rules_text, encoding="utf-8")

# =====================================================================
# PHAN 2: DU DOAN HOA HONG GIAO DICH (COMMISSION EARNED) TREN MAU 100K
# =====================================================================
print("\n[PHAN 2] Du doan hoa hong giao dich (Commission Earned) tren mau 100.000 giao dich")

tx_df = pd.read_csv(PROCESSED_DIR / "sampled_transactions.csv", encoding="utf-8-sig")
tx_features = pd.get_dummies(
    tx_df[["Car Make", "Car Model", "Car Year", "Sale Price", "Commission Rate", "Month", "DayOfWeek", "IsWeekend"]],
    columns=["Car Make", "Car Model"],
    drop_first=False,
)
tx_target = tx_df["Commission Earned"]

X_tx_train, X_tx_test, y_tx_train, y_tx_test = train_test_split(
    tx_features, tx_target, test_size=0.2, random_state=RANDOM_STATE
)

experiments_tx = [
    {"experiment": "TN1", "max_depth": 4, "min_samples_leaf": 50},
    {"experiment": "TN2", "max_depth": 7, "min_samples_leaf": 20},
    {"experiment": "TN3", "max_depth": 12, "min_samples_leaf": 5},
]

tx_results = []
for cfg in experiments_tx:
    model = DecisionTreeRegressor(
        max_depth=cfg["max_depth"],
        min_samples_leaf=cfg["min_samples_leaf"],
        random_state=RANDOM_STATE,
    )
    model.fit(X_tx_train, y_tx_train)
    p_train = model.predict(X_tx_train)
    p_test = model.predict(X_tx_test)

    tx_results.append({
        "experiment": cfg["experiment"],
        "max_depth": cfg["max_depth"],
        "min_samples_leaf": cfg["min_samples_leaf"],
        "actual_depth": model.get_depth(),
        "n_leaves": model.get_n_leaves(),
        "train_r2": round(r2_score(y_tx_train, p_train), 4),
        "test_r2": round(r2_score(y_tx_test, p_test), 4),
        "test_mae_usd": round(mean_absolute_error(y_tx_test, p_test), 2),
        "test_rmse_usd": round(root_mean_squared_error(y_tx_test, p_test), 2),
    })

tx_comp_df = pd.DataFrame(tx_results)
tx_comp_df.to_csv(
    RESULT_DIR / "dt_transaction_commission_comparison.csv", index=False, encoding="utf-8-sig"
)

print("\nBANG SO SANH 3 THUC NGHIEM DU DOAN HOA HONG GIAO DICH:")
print(tx_comp_df.to_string(index=False))

print("\nDa luu cac tep ket qua Regressor trong results/.")
