from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, _tree, export_text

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


def extract_rules_table(tree_model, feature_names_vi, class_names):
    """Trich xuat cac nhanh la cua cay quyet dinh thanh tap luat IF-THEN de doc."""
    tree_ = tree_model.tree_
    rules = []

    def recurse(node, conditions):
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            fname = feature_names_vi[tree_.feature[node]]
            threshold = tree_.threshold[node]
            recurse(tree_.children_left[node], conditions + [f"{fname} <= {threshold:,.2f}"])
            recurse(tree_.children_right[node], conditions + [f"{fname} > {threshold:,.2f}"])
        else:
            counts = tree_.value[node][0]
            total_samples = int(tree_.n_node_samples[node])
            pred_idx = int(np.argmax(counts))
            confidence = float(counts[pred_idx] / counts.sum()) if counts.sum() > 0 else 0.0
            rules.append({
                "rule_if": " VÀ ".join(conditions) if conditions else "Mặc định",
                "predicted_class": str(class_names[pred_idx]),
                "samples": total_samples,
                "confidence": round(confidence, 4),
            })

    recurse(0, [])
    return pd.DataFrame(rules).sort_values(["samples", "confidence"], ascending=[False, False])


print("=" * 70)
print("MO HINH CAY QUYET DINH DANH GIA HIEU SUAT NHAN VIEN (CLASSIFIER)")
print("=" * 70)

sp_df = pd.read_csv(PROCESSED_DIR / "salesperson_h1_h2_features.csv", encoding="utf-8-sig")
active_df = sp_df[sp_df["la_nhan_vien_thuong_xuyen"] == 1].copy()
print(f"So nhan vien hoat dong thuong xuyen (h1_so_xe >= 3): {len(active_df):,}")

X = active_df[FEATURE_COLS]

experiments = [
    {"experiment": "TN1", "criterion": "gini", "max_depth": 3, "min_samples_leaf": 50},
    {"experiment": "TN2", "criterion": "gini", "max_depth": 5, "min_samples_leaf": 30},
    {"experiment": "TN3", "criterion": "entropy", "max_depth": 8, "min_samples_leaf": 20},
]

# =====================================================================
# PHAN 1: PHAN LOAI NHI PHAN (HIEU SUAT CAO >= 150.000 USD vs BINH THUONG)
# =====================================================================
print("\n[PHAN 1] Phan loai 2 lop: Hieu suat cao (>= 150.000 USD) vs Binh thuong")
y_bin = active_df["h2_hieu_suat_2lop"]
class_names_bin = ["Bình thường", "Hiệu suất cao"]

Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(
    X, y_bin, test_size=0.2, random_state=RANDOM_STATE, stratify=y_bin
)

bin_results = []
best_bin_model = None
best_bin_f1 = -1.0
best_bin_name = ""
tn1_bin_model = None

for cfg in experiments:
    clf = DecisionTreeClassifier(
        criterion=cfg["criterion"],
        max_depth=cfg["max_depth"],
        min_samples_leaf=cfg["min_samples_leaf"],
        random_state=RANDOM_STATE,
    )
    clf.fit(Xb_tr, yb_tr)

    p_tr = clf.predict(Xb_tr)
    p_te = clf.predict(Xb_te)
    classes = list(clf.classes_)
    pos_idx = classes.index("Hiệu suất cao")
    prob_te = clf.predict_proba(Xb_te)[:, pos_idx]

    acc_tr = accuracy_score(yb_tr, p_tr)
    acc_te = accuracy_score(yb_te, p_te)
    prec = precision_score(yb_te, p_te, pos_label="Hiệu suất cao")
    rec = recall_score(yb_te, p_te, pos_label="Hiệu suất cao")
    f1_pos = f1_score(yb_te, p_te, pos_label="Hiệu suất cao")
    f1_mac = f1_score(yb_te, p_te, average="macro")
    auc = roc_auc_score((yb_te == "Hiệu suất cao").astype(int), prob_te)

    bin_results.append({
        "experiment": cfg["experiment"],
        "criterion": cfg["criterion"],
        "max_depth": cfg["max_depth"],
        "min_samples_leaf": cfg["min_samples_leaf"],
        "actual_depth": clf.get_depth(),
        "n_leaves": clf.get_n_leaves(),
        "train_accuracy": round(acc_tr, 4),
        "test_accuracy": round(acc_te, 4),
        "precision_high": round(prec, 4),
        "recall_high": round(rec, 4),
        "f1_high": round(f1_pos, 4),
        "f1_macro": round(f1_mac, 4),
        "roc_auc": round(auc, 4),
    })

    if cfg["experiment"] == "TN1":
        tn1_bin_model = clf

    if f1_mac > best_bin_f1:
        best_bin_f1 = f1_mac
        best_bin_model = clf
        best_bin_name = cfg["experiment"]

bin_comp_df = pd.DataFrame(bin_results)
bin_comp_df.to_csv(RESULT_DIR / "dt_classifier_comparison.csv", index=False, encoding="utf-8-sig")

print("\nBANG SO SANH 3 THUC NGHIEM PHAN LOAI 2 LOP:")
print(bin_comp_df.to_string(index=False))
print(f"Mo hinh tot nhat (2 lop): {best_bin_name} (F1-macro = {best_bin_f1:.4f})")

# Luu Confusion Matrix, Classification Report, Feature Importance, va Tap luat
best_pred_bin = best_bin_model.predict(Xb_te)
cm_bin = confusion_matrix(yb_te, best_pred_bin, labels=class_names_bin)
cm_bin_df = pd.DataFrame(cm_bin, index=[f"Thực tế: {c}" for c in class_names_bin], columns=[f"Dự đoán: {c}" for c in class_names_bin])
cm_bin_df.to_csv(RESULT_DIR / "confusion_matrix_2class.csv", encoding="utf-8-sig")

rep_bin = classification_report(yb_te, best_pred_bin, target_names=class_names_bin, output_dict=True)
pd.DataFrame(rep_bin).T.round(4).to_csv(RESULT_DIR / "classification_report_2class.csv", encoding="utf-8-sig")

fi_cls = pd.DataFrame({
    "feature": FEATURE_COLS,
    "feature_vi": [FEATURE_LABELS_VI[c] for c in FEATURE_COLS],
    "importance": best_bin_model.feature_importances_,
}).sort_values("importance", ascending=False)
fi_cls["importance_percent"] = (fi_cls["importance"] * 100).round(2)
fi_cls.to_csv(RESULT_DIR / "dt_classifier_feature_importance.csv", index=False, encoding="utf-8-sig")

# Luat IF-THEN cua cay TN1 (do sau 3)
rules_vi_df = extract_rules_table(
    tn1_bin_model,
    [FEATURE_LABELS_VI[c] for c in FEATURE_COLS],
    list(tn1_bin_model.classes_),
)
rules_vi_df.to_csv(RESULT_DIR / "decision_tree_rules_vi.csv", index=False, encoding="utf-8-sig")
rules_txt = export_text(tn1_bin_model, feature_names=[FEATURE_LABELS_VI[c] for c in FEATURE_COLS])
(RESULT_DIR / "decision_tree_rules_vi.txt").write_text(rules_txt, encoding="utf-8")

# =====================================================================
# PHAN 2: PHAN LOAI 3 MUC HIEU SUAT (THAP / TRUNG BINH / CAO)
# =====================================================================
print("\n[PHAN 2] Phan loai 3 muc hieu suat: Thap / Trung binh / Cao")
y_3 = active_df["h2_hieu_suat_3lop"].astype(str)
class_names_3 = ["Thấp", "Trung bình", "Cao"]

X3_tr, X3_te, y3_tr, y3_te = train_test_split(
    X, y_3, test_size=0.2, random_state=RANDOM_STATE, stratify=y_3
)

cls3_results = []
best_3_model = None
best_3_f1 = -1.0
best_3_name = ""

for cfg in experiments:
    clf = DecisionTreeClassifier(
        criterion=cfg["criterion"],
        max_depth=cfg["max_depth"],
        min_samples_leaf=cfg["min_samples_leaf"],
        random_state=RANDOM_STATE,
    )
    clf.fit(X3_tr, y3_tr)

    p_tr = clf.predict(X3_tr)
    p_te = clf.predict(X3_te)

    acc_tr = accuracy_score(y3_tr, p_tr)
    acc_te = accuracy_score(y3_te, p_te)
    f1_mac = f1_score(y3_te, p_te, average="macro")
    f1_w = f1_score(y3_te, p_te, average="weighted")

    cls3_results.append({
        "experiment": cfg["experiment"],
        "criterion": cfg["criterion"],
        "max_depth": cfg["max_depth"],
        "min_samples_leaf": cfg["min_samples_leaf"],
        "actual_depth": clf.get_depth(),
        "n_leaves": clf.get_n_leaves(),
        "train_accuracy": round(acc_tr, 4),
        "test_accuracy": round(acc_te, 4),
        "f1_macro": round(f1_mac, 4),
        "f1_weighted": round(f1_w, 4),
    })

    if f1_mac > best_3_f1:
        best_3_f1 = f1_mac
        best_3_model = clf
        best_3_name = cfg["experiment"]

cls3_comp_df = pd.DataFrame(cls3_results)
cls3_comp_df.to_csv(RESULT_DIR / "dt_classifier_3class_comparison.csv", index=False, encoding="utf-8-sig")

print("\nBANG SO SANH 3 THUC NGHIEM PHAN LOAI 3 LOP:")
print(cls3_comp_df.to_string(index=False))
print(f"Mo hinh tot nhat (3 lop): {best_3_name} (F1-macro = {best_3_f1:.4f})")

best_pred_3 = best_3_model.predict(X3_te)
cm_3 = confusion_matrix(y3_te, best_pred_3, labels=class_names_3)
cm_3_df = pd.DataFrame(cm_3, index=[f"Thực tế: {c}" for c in class_names_3], columns=[f"Dự đoán: {c}" for c in class_names_3])
cm_3_df.to_csv(RESULT_DIR / "confusion_matrix_3class.csv", encoding="utf-8-sig")

rep_3 = classification_report(y3_te, best_pred_3, labels=class_names_3, output_dict=True)
pd.DataFrame(rep_3).T.round(4).to_csv(RESULT_DIR / "classification_report_3class.csv", encoding="utf-8-sig")

print("\nDa luu tat ca ket qua Classifier trong results/.")
