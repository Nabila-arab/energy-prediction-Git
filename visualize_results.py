import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error,
    f1_score, recall_score, precision_score, confusion_matrix,
    roc_auc_score, roc_curve
)

# Config visu
sns.set(style="whitegrid")
os.makedirs("reports", exist_ok=True)

# Charger données et modèles
df = pd.read_csv("data/df_hourly_features.csv", parse_dates=["Datetime"], index_col="Datetime")
features = [
    'hour', 'dayofweek', 'month', 'weekend',
    'hour_sin', 'hour_cos',
    'lag_1', 'lag_2', 'lag_24',
    'rolling_mean_3', 'rolling_mean_24'
]
reg = joblib.load("models/model_reg.pkl")
clf = joblib.load("models/model_clf.pkl")

# Splits cohérents avec train/predict
split1 = int(0.70 * len(df))
split2 = int(0.85 * len(df))
train, val, test = df.iloc[:split1], df.iloc[split1:split2], df.iloc[split2:]
X_train, y_train = train[features], train["Global_active_power"]
X_val, y_val = val[features], val["Global_active_power"]
X_test, y_test = test[features], test["Global_active_power"]
y_train_peak, y_val_peak, y_test_peak = train["is_peak"], val["is_peak"], test["is_peak"]

# 1) Exploration des données — Série temporelle (1000h)
plt.figure(figsize=(12,4))
plt.plot(df["Global_active_power"].iloc[:1000])
plt.title("Aperçu série temporelle (1000 heures)")
plt.xlabel("Temps (heures)")
plt.ylabel("Global_active_power (kW)")
plt.tight_layout()
plt.savefig("reports/series_apercu.png")

# 2) Distribution de la consommation
plt.figure(figsize=(6,4))
plt.hist(df["Global_active_power"], bins=40, color="steelblue", alpha=0.9)
plt.title("Distribution de Global_active_power (kW)")
plt.xlabel("kW")
plt.ylabel("Fréquence")
plt.tight_layout()
plt.savefig("reports/distribution_global_active_power.png")

# 3) Corrélation des features
corr = df[features + ["Global_active_power"]].corr()
plt.figure(figsize=(10,8))
sns.heatmap(corr, cmap="coolwarm", annot=False, square=True)
plt.title("Heatmap des corrélations (features vs cible)")
plt.tight_layout()
plt.savefig("reports/correlation_heatmap.png")

# 4) Évaluation Régression — Réel vs Prédit (300h) + Résidus
y_pred_test_reg = reg.predict(X_test)
mae = mean_absolute_error(y_test, y_pred_test_reg)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_test_reg))

plt.figure(figsize=(12,4))
plt.plot(y_test.values[:300], label="Réel", linewidth=2)
plt.plot(y_pred_test_reg[:300], label="Prédit", linewidth=2)
plt.legend()
plt.title(f"Réel vs Prédit (300h) — MAE={mae:.2f}, RMSE={rmse:.2f}")
plt.xlabel("Heures")
plt.ylabel("kW")
plt.tight_layout()
plt.savefig("reports/reg_forecast_300h.png")

residuals = y_test.values - y_pred_test_reg
plt.figure(figsize=(6,4))
plt.hist(residuals, bins=40, color="indianred", alpha=0.9)
plt.title("Distribution des résidus (Régression)")
plt.xlabel("Erreur (réel - prédit)")
plt.ylabel("Fréquence")
plt.tight_layout()
plt.savefig("reports/reg_residuals_hist.png")

# 5) Feature importance — Régression
try:
    importances_reg = reg.feature_importances_
    plt.figure(figsize=(8,5))
    sns.barplot(x=importances_reg, y=features, orient="h", color="forestgreen")
    plt.title("Importance des features (Régression)")
    plt.tight_layout()
    plt.savefig("reports/reg_feature_importance.png")
except Exception as e:
    print("Pas d'importances (régression):", e)

# 6) Évaluation Classification — Confusion, ROC/AUC, Histogramme pics
y_pred_test_cls = clf.predict(X_test)
y_prob_test_cls = clf.predict_proba(X_test)[:, 1]
f1 = f1_score(y_test_peak, y_pred_test_cls)
rec = recall_score(y_test_peak, y_pred_test_cls)
prec = precision_score(y_test_peak, y_pred_test_cls)
cm = confusion_matrix(y_test_peak, y_pred_test_cls)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title(f"Matrice de confusion (F1={f1:.2f}, Recall={rec:.2f}, Precision={prec:.2f})")
plt.xlabel("Prédit")
plt.ylabel("Réel")
plt.tight_layout()
plt.savefig("reports/cls_confusion_matrix.png")

if len(np.unique(y_test_peak)) == 2:
    auc = roc_auc_score(y_test_peak, y_prob_test_cls)
    fpr, tpr, _ = roc_curve(y_test_peak, y_prob_test_cls)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f"ROC (AUC={auc:.2f})")
    plt.plot([0,1],[0,1], "k--")
    plt.xlabel("Taux de faux positifs")
    plt.ylabel("Taux de vrais positifs")
    plt.title("Courbe ROC (Classification des pics)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/cls_roc_curve.png")

# Histogramme déjà utile, on régénère avec une légende compacte
plt.figure(figsize=(6,4))
plt.hist(y_test_peak, alpha=0.6, label="Pics réels", bins=[-0.5,0.5,1.5])
plt.hist(y_pred_test_cls, alpha=0.6, label="Pics prédits", bins=[-0.5,0.5,1.5])
plt.xticks([0,1], ["0 (pas pic)","1 (pic)"])
plt.legend()
plt.title("Distribution des classes (test)")
plt.tight_layout()
plt.savefig("reports/cls_class_distribution.png")

print("Toutes les figures ont été générées dans reports/")
print(f"Régression: MAE={mae:.3f}, RMSE={rmse:.3f} | Classification: F1={f1:.3f}, Recall={rec:.3f}, Precision={prec:.3f}")