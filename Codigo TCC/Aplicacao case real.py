

# =========================
# 0. IMPORTS
# =========================
import pandas as pd
import numpy as np
import time
import re

from xgboost import XGBClassifier
from boruta import BorutaPy
from greedy_boruta import GreedyBorutaPy

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# =========================
# 1. CARREGAR BASE
# =========================
df = pd.read_excel("C:/Users/PICHAU/Desktop/Churn_Modelling.xlsx")

# Remover colunas irrelevantes
df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])

# Renomear variável alvo
df = df.rename(columns={"Exited": "churn"})

# =========================
# 2. TRATAR VARIÁVEIS
# =========================
# One-hot encoding (equivalente ao factor do R)
df = pd.get_dummies(df, drop_first=True)

# Garantir que tudo é numérico
df = df.apply(pd.to_numeric)

# =========================
# 3. SEPARAR X e y
# =========================
X = df.drop(columns=['churn'])
y = df['churn']

# =========================
# 4. MODELO BASE (XGBOOST)
# =========================
scale_pos_weight = (len(y) - sum(y)) / sum(y)

xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1
)

# =========================
# 5. BORUTA
# =========================
boruta = BorutaPy(
    estimator=xgb_model,
    n_estimators='auto',
    max_iter=100,
    random_state=42,
    verbose=0
)

inicio = time.time()
boruta.fit(X.values, y.values)
tempo_boruta = time.time() - inicio

features_boruta = set(X.columns[boruta.support_])

# =========================
# 6. GREEDY BORUTA
# =========================
greedy = GreedyBorutaPy(
    estimator=xgb_model,
    alpha=0.05,
    random_state=42
)

inicio = time.time()
greedy.fit(X.values, y.values)
tempo_greedy = time.time() - inicio

features_greedy = set(X.columns[greedy.support_])

# =========================
# 7. RESULTADOS DA SELEÇÃO
# =========================
print("\n===== TEMPO =====")
print(f"Boruta: {tempo_boruta:.2f} s")
print(f"Greedy Boruta: {tempo_greedy:.2f} s")

print("\n===== VARIÁVEIS SELECIONADAS =====")
print(f"Boruta: {len(features_boruta)}")
print(f"Greedy: {len(features_greedy)}")

print(f"\nEm comum: {len(features_boruta & features_greedy)}")
print(f"Só Boruta: {len(features_boruta - features_greedy)}")
print(f"Só Greedy: {len(features_greedy - features_boruta)}")

# =========================
# 8. ORDENAR VARIÁVEIS
# =========================
def extrair_numero(var):
    match = re.search(r'\d+', var)
    return int(match.group()) if match else 9999

features_boruta_ord = sorted(features_boruta, key=extrair_numero)
features_greedy_ord = sorted(features_greedy, key=extrair_numero)

print("\n===== BORUTA =====")
print(features_boruta_ord)

print("\n===== GREEDY BORUTA =====")
print(features_greedy_ord)

# =========================
# 9. BASES REDUZIDAS
# =========================
X_boruta = X[list(features_boruta)]
X_greedy = X[list(features_greedy)]

Xb_train, Xb_test, yb_train, yb_test = train_test_split(
    X_boruta, y, test_size=0.3, random_state=42, stratify=y
)

Xg_train, Xg_test, yg_train, yg_test = train_test_split(
    X_greedy, y, test_size=0.3, random_state=42, stratify=y
)

# =========================
# 10. AVALIAÇÃO COM XGBOOST
# =========================
modelo_boruta = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1
)

modelo_boruta.fit(Xb_train, yb_train)
prob_boruta = modelo_boruta.predict_proba(Xb_test)[:, 1]
auc_boruta = roc_auc_score(yb_test, prob_boruta)

modelo_greedy = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1
)

modelo_greedy.fit(Xg_train, yg_train)
prob_greedy = modelo_greedy.predict_proba(Xg_test)[:, 1]
auc_greedy = roc_auc_score(yg_test, prob_greedy)

# =========================
# 11. RESULTADO FINAL
# =========================
print("\n===== PERFORMANCE =====")
print(f"AUC Boruta: {auc_boruta:.4f}")
print(f"AUC Greedy Boruta: {auc_greedy:.4f}")