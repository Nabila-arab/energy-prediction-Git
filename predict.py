import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, f1_score, recall_score, precision_score, confusion_matrix, roc_auc_score, roc_curve
import os

features = [
    'hour', 'dayofweek', 'month', 'weekend', 'hour_sin', 'hour_cos',
    'lag_1', 'lag_2', 'lag_24', 'rolling_mean_3', 'rolling_mean_24'
]

df = pd.read_csv('data/df_hourly_features.csv', index_col=0)
split2 = int(0.85 * len(df))
test = df.iloc[split2:]
X_test = test[features]
y_test = test['Global_active_power']
y_test_peak = test['is_peak']

reg = joblib.load('models/model_reg.pkl')
clf = joblib.load('models/model_clf.pkl')

y_pred_test = reg.predict(X_test)
mae = mean_absolute_error(y_test, y_pred_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
print(f"Test MAE: {mae:.3f}, RMSE: {rmse:.3f}")

y_pred_peak = clf.predict(X_test)
y_prob_peak = clf.predict_proba(X_test)[:, 1]

f1 = f1_score(y_test_peak, y_pred_peak)
rec = recall_score(y_test_peak, y_pred_peak)
prec = precision_score(y_test_peak, y_pred_peak)
cm = confusion_matrix(y_test_peak, y_pred_peak)

# ROC-AUC (si au moins 1 et 0 existent dans y_test_peak)
auc = None
if len(np.unique(y_test_peak)) == 2:
    auc = roc_auc_score(y_test_peak, y_prob_peak)
    print("ROC-AUC:", f"{auc:.3f}")
print("F1:", f"{f1:.3f}", "Recall:", f"{rec:.3f}", "Precision:", f"{prec:.3f}")
print("Confusion matrix:\n", cm)

os.makedirs('reports', exist_ok=True)
with open('reports/metrics.txt', 'w') as f:
    f.write(f"MAE: {mae:.4f}\nRMSE: {rmse:.4f}\nF1: {f1:.4f}\nRecall: {rec:.4f}\nPrecision: {prec:.4f}\n")
    if auc is not None:
        f.write(f"AUC: {auc:.4f}\n")

# Visu consommation (300h)
plt.figure(figsize=(10, 4))
plt.plot(y_test.values[:300], label='Réel')
plt.plot(y_pred_test[:300], label='Prévu')
plt.legend()
plt.title('Prévision de la consommation sur 300h')
plt.xlabel('Heures')
plt.ylabel('kW')
plt.tight_layout()
plt.savefig('reports/forecast_test.png')

# Histogramme pics
plt.figure()
plt.hist(y_test_peak, alpha=0.6, label='Pics réels')
plt.hist(y_pred_peak, alpha=0.6, label='Pics prédits')
plt.legend()
plt.title('Distribution des pics (test)')
plt.tight_layout()
plt.savefig('reports/pics_test.png')

# Courbe ROC (si applicable)
if auc is not None:
    fpr, tpr, _ = roc_curve(y_test_peak, y_prob_peak)
    plt.figure()
    plt.plot(fpr, tpr, label=f'ROC (AUC={auc:.2f})')
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel('FPR')
    plt.ylabel('TPR')
    plt.title('Courbe ROC (classification pics)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('reports/roc_curve.png')

print('Figures générées dans reports/')