import pandas as pd
import lightgbm as lgb
import joblib
import os

features = [
    'hour', 'dayofweek', 'month', 'weekend', 'hour_sin', 'hour_cos',
    'lag_1', 'lag_2', 'lag_24', 'rolling_mean_3', 'rolling_mean_24'
]

df = pd.read_csv('data/df_hourly_features.csv', index_col=0)
split1 = int(0.7 * len(df))
split2 = int(0.85 * len(df))
train, val, test = df.iloc[:split1], df.iloc[split1:split2], df.iloc[split2:]
X_train, y_train = train[features], train['Global_active_power']
X_val, y_val = val[features], val['Global_active_power']
y_train_peak = train['is_peak']
y_val_peak = val['is_peak']

# Créer dossier models si absent
os.makedirs('models', exist_ok=True)

# Régression
reg = lgb.LGBMRegressor(num_leaves=64, learning_rate=0.05, n_estimators=700, subsample=0.8,
                        colsample_bytree=0.8, random_state=42)
reg.fit(X_train, y_train)
joblib.dump(reg, 'models/model_reg.pkl')

# Classification
scale_pos = float((y_train_peak == 0).sum()) / max(1, (y_train_peak == 1).sum())
clf = lgb.LGBMClassifier(num_leaves=128, learning_rate=0.04, n_estimators=1000, subsample=0.9,
                        colsample_bytree=0.9, scale_pos_weight=scale_pos, random_state=42)
clf.fit(X_train, y_train_peak)
joblib.dump(clf, 'models/model_clf.pkl')