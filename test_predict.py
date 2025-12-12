import pandas as pd
import joblib

# Liste des features utilisées par les modèles
features = [
    'hour', 'dayofweek', 'month', 'weekend',
    'hour_sin', 'hour_cos',
    'lag_1', 'lag_2', 'lag_24',
    'rolling_mean_3', 'rolling_mean_24'
]

# Charger le dataset déjà préparé
df = pd.read_csv("data/df_hourly_features.csv", index_col=0)

# On prend 5 lignes récentes pour tester
X_test = df[features].iloc[-5:]

# Charger les modèles
clf = joblib.load("models/model_clf.pkl")
reg = joblib.load("models/model_reg.pkl")

# Prédictions
print("🔍 Prédiction PIC (0=non, 1=oui) :", clf.predict(X_test))
print("📊 Probabilités PIC :", clf.predict_proba(X_test))

print("🔌 Consommation prédite (kW) :", reg.predict(X_test))

# Voir 5 vrais pics dans les données
real_peaks = df[df["is_peak"] == 1].iloc[-5:]
print("\n🔥 Derniers vrais pics du dataset :")
print(real_peaks[["Global_active_power"]])

# Testons un vrai pic
X_peaks = real_peaks[features]
print("\n🔍 Prédiction sur VRAIS pics :")
print(clf.predict(X_peaks))
print("Probabilités :", clf.predict_proba(X_peaks))

print("🔌 Consommation prévue :", reg.predict(X_peaks))
