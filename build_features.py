import pandas as pd
import numpy as np
import os

def build_hourly_features(path):
    df = pd.read_csv(
        path,
        sep=';',
        parse_dates={'Datetime': ['Date', 'Time']},
        dayfirst=True,            # explicite pour format FR
        na_values='?',
        low_memory=False
    )
    df = df[['Datetime', 'Global_active_power']]
    df['Global_active_power'] = pd.to_numeric(df['Global_active_power'], errors='coerce')
    df = df.dropna(subset=['Global_active_power'])
    df.set_index('Datetime', inplace=True)

    df_hourly = df.resample('h').mean()   # 'h' au lieu de 'H' (déprécié)
    df_hourly['hour'] = df_hourly.index.hour
    df_hourly['dayofweek'] = df_hourly.index.dayofweek
    df_hourly['month'] = df_hourly.index.month
    df_hourly['weekend'] = (df_hourly['dayofweek'] >= 5).astype(int)
    df_hourly['hour_sin'] = np.sin(2 * np.pi * df_hourly['hour'] / 24)
    df_hourly['hour_cos'] = np.cos(2 * np.pi * df_hourly['hour'] / 24)

    for lag in [1, 2, 24]:
        df_hourly[f'lag_{lag}'] = df_hourly['Global_active_power'].shift(lag)
    df_hourly['rolling_mean_3'] = df_hourly['Global_active_power'].rolling(window=3).mean()
    df_hourly['rolling_mean_24'] = df_hourly['Global_active_power'].rolling(window=24).mean()
    df_hourly = df_hourly.dropna()

    threshold = df_hourly['Global_active_power'].quantile(0.9)
    df_hourly['is_peak'] = (df_hourly['Global_active_power'] > threshold).astype(int)

    os.makedirs('data', exist_ok=True)
    df_hourly.to_csv('data/df_hourly_features.csv')
    print('Features horaires extraites vers data/df_hourly_features.csv')
    return df_hourly

if __name__ == '__main__':
    build_hourly_features('data/household_power_consumption.txt')