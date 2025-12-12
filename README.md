<h1 align="center" style="color:#4F8BF9;">⚡ Prédiction de Consommation Électrique (Streamlit + Machine Learning)</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Streamlit-1.x-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/LightGBM-3.x-7CB342?style=for-the-badge&logo=leaflet&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--learn-1.x-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-2.x-150458?style=for-the-badge&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
</p>

<p align="center"><strong>Application interactive de prédiction de consommation électrique basée sur LightGBM.</strong></p>

---

## 📌 À propos du projet

- ⚡ Prédire la consommation horaire (kW)
- 🔥 Détecter la probabilité d’un pic (classification)
- 📈 Visualiser les courbes et métriques
- 🧠 Modèles LightGBM entraînés sur UCI Household Electricity

---
# 🎯 Objectifs principaux

✔️ Prédire la consommation horaire (tâche de régression)  
✔️ Détecter si un pic (> 90ᵉ percentile) est attendu (tâche de classification)  
✔️ Fournir une interface moderne avec onglets, graphiques et analyses

---

## 🗂️ Arborescence

```
.
├── app.py                      # Application Streamlit (UI + inférence + graphiques)
├── build_features.py           # Préparation des features horaires
├── train_models.py             # Entraînement LightGBM (régression + classification)
├── predict.py                  # Évaluation test + figures
├── visualize_results.py        # Rapports visuels complets (PNG)
├── test_predict.py             # Vérification rapide des modèles
├── README.md                   # Documentation
├── requirements.txt            # Dépendances
├── data/
│   ├── household_power_consumption.txt  # Données brutes (UCI)
│   └── df_hourly_features.csv           # Données préparées (générées)
├── models/
│   ├── model_reg.pkl           # Modèle régression
│   └── model_clf.pkl           # Modèle classification
└── reports/
    ├── *.png                   # Figures
    └── metrics.txt             # Métriques (MAE, RMSE, F1, Recall, Precision, AUC)
```

---

# 🧠 Données utilisées

Dataset : **Household Power Consumption (UCI Machine Learning Repository)**  
https://archive.ics.uci.edu/

Variables principales :
- `Global_active_power`  
- `Date`, `Time`  
- 2 075 259 lignes → 4 ans de données  

Le fichier doit être placé dans :

data/household_power_consumption.txt

---


## ⚙️ Installation

1) Environnement virtuel
```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Linux/Mac
python3 -m venv .venv
source .venv/bin/activate
```

2) Dépendances
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🚀 Exécution (pipeline complet)

```bash
# 1) Construire les features
python build_features.py

# 2) Entraîner les modèles
python train_models.py

# 3) Générer métriques et figures rapides
python predict.py

# 4) Rapports visuels complets
python visualize_results.py

# 5) Lancer l'application
python -m streamlit run app.py
# Local URL: http://localhost:8501
```

---

## 🧪 Tests rapides

- Vérifier la présence du dataset:
```bash
python test_path.py
```

- Tester les modèles sur 5 dernières lignes:
```bash
python test_predict.py
```

# 🚀 Conclusion

Ce projet combine Machine Learning, visualisation avancée et application web, rendant la prédiction énergétique accessible et interactive.  
Il constitue un socle robuste pour un déploiement en production ou une extension vers des scénarios industriels (smart home, optimisation énergétique, alertes de consommation, etc.).


Des pistes d’amélioration incluent :  
- ajout de données météo 🌦️  
- tuning via Optuna 🎯  
- déploiement Docker ou Cloud ☁️ 
