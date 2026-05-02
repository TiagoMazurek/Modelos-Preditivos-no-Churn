import sys
print(sys.executable)
print(sys.version)

# =========================
# IMPORTS
# =========================
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator
from xgboost import XGBClassifier
import pandas as pd
import numpy as np
import time
from boruta import BorutaPy
from greedy_boruta import GreedyBorutaPy
import re

# =========================
# 1. GERANDO BASE
# =========================
X, y = make_classification(
    n_samples=10000,
    n_features=500,
    n_informative=50,
    n_redundant=20,
    weights=[0.7, 0.3],
    flip_y=0.02,
    random_state=42,
    shuffle=False
)

df = pd.DataFrame(X, columns=[f'var_{i}' for i in range(500)])
df['churn'] = y

# =========================
# 2. SEPARAÇÃO
# =========================
X = df.drop(columns=['churn'])
X = (X - np.mean(X, axis=0)) / np.std(X, axis=0)
y = df['churn']

# =========================
# FUNÇÕES AUXILIARES
# =========================
def extrair_numero(var):
    return int(re.search(r'\d+', var).group())

def avaliar_selecao(features_selecionadas, nome):
    TP = len(features_selecionadas & features_relevantes)
    FP = len(features_selecionadas - features_relevantes)
    FN = len(features_relevantes - features_selecionadas)
    TN = 500 - TP - FP - FN

    acuracia = (TP + TN) / 500
    precisao = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * (precisao * recall) / (precisao + recall) if (precisao + recall) > 0 else 0

    print(f"\n===== {nome} =====")
    print(f"TP: {TP} | FP: {FP} | FN: {FN} | TN: {TN}")
    print(f"Acurácia: {acuracia:.4f}")
    print(f"Precisão: {precisao:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")

def mostrar_variaveis(features_boruta, features_greedy, nome):
    print(f"\n===== VARIÁVEIS - {nome} =====")

    boruta_ord = sorted(features_boruta, key=extrair_numero)
    greedy_ord = sorted(features_greedy, key=extrair_numero)

    print(f"\nBoruta ({len(boruta_ord)} variáveis):")
    print(boruta_ord)

    print(f"\nGreedy Boruta ({len(greedy_ord)} variáveis):")
    print(greedy_ord)

def mostrar_tempo(tempo_boruta, tempo_greedy, nome):
    print(f"\n===== TEMPO - {nome} =====")
    print(f"Boruta: {tempo_boruta:.2f} s")
    print(f"Greedy Boruta: {tempo_greedy:.2f} s")

# Verdade
features_relevantes = set([f'var_{i}' for i in range(70)])

# =========================
# RANDOM FOREST
# =========================
rf_model = RandomForestClassifier(n_jobs=-1, random_state=42)

inicio = time.time()
boruta = BorutaPy(estimator=rf_model, random_state=42)
boruta.fit(X.values, y.values)
tempo_boruta = time.time() - inicio
features_boruta = set(X.columns[boruta.support_])

inicio = time.time()
greedy = GreedyBorutaPy(estimator=rf_model, random_state=42)
greedy.fit(X.values, y.values)
tempo_greedy = time.time() - inicio
features_greedy = set(X.columns[greedy.support_])

mostrar_tempo(tempo_boruta, tempo_greedy, "Random Forest")
avaliar_selecao(features_boruta, "BORUTA (RF)")
avaliar_selecao(features_greedy, "GREEDY BORUTA (RF)")
mostrar_variaveis(features_boruta, features_greedy, "Random Forest")

# =========================
# EXTRA TREES
# =========================
et_model = ExtraTreesClassifier(n_jobs=-1, random_state=42)

inicio = time.time()
boruta = BorutaPy(estimator=et_model, random_state=42)
boruta.fit(X.values, y.values)
tempo_boruta = time.time() - inicio
features_boruta = set(X.columns[boruta.support_])

inicio = time.time()
greedy = GreedyBorutaPy(estimator=et_model, random_state=42)
greedy.fit(X.values, y.values)
tempo_greedy = time.time() - inicio
features_greedy = set(X.columns[greedy.support_])

mostrar_tempo(tempo_boruta, tempo_greedy, "Extra Trees")
avaliar_selecao(features_boruta, "BORUTA (Extra Trees)")
avaliar_selecao(features_greedy, "GREEDY BORUTA (Extra Trees)")
mostrar_variaveis(features_boruta, features_greedy, "Extra Trees")

# =========================
# LOGÍSTICA
# =========================
class LogisticWrapper(BaseEstimator):
    def __init__(self):
        self.model = LogisticRegression(max_iter=1000, solver='liblinear')

    def fit(self, X, y):
        self.model.fit(X, y)
        self.feature_importances_ = np.abs(self.model.coef_[0])
        return self

    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        return self

log_model = LogisticWrapper()

inicio = time.time()
boruta = BorutaPy(estimator=log_model, n_estimators=1, random_state=42)
boruta.fit(X.values, y.values)
tempo_boruta = time.time() - inicio
features_boruta = set(X.columns[boruta.support_])

inicio = time.time()
greedy = GreedyBorutaPy(estimator=log_model, random_state=42)
greedy.fit(X.values, y.values)
tempo_greedy = time.time() - inicio
features_greedy = set(X.columns[greedy.support_])

mostrar_tempo(tempo_boruta, tempo_greedy, "Logística")
avaliar_selecao(features_boruta, "BORUTA (Logística)")
avaliar_selecao(features_greedy, "GREEDY BORUTA (Logística)")
mostrar_variaveis(features_boruta, features_greedy, "Logística")

# =========================
# XGBOOST
# =========================
xgb_model = XGBClassifier(n_estimators=100, max_depth=2, learning_rate=0.1)

inicio = time.time()
boruta = BorutaPy(estimator=xgb_model, random_state=42)
boruta.fit(X.values, y.values)
tempo_boruta = time.time() - inicio
features_boruta = set(X.columns[boruta.support_])

inicio = time.time()
greedy = GreedyBorutaPy(estimator=xgb_model, random_state=42)
greedy.fit(X.values, y.values)
tempo_greedy = time.time() - inicio
features_greedy = set(X.columns[greedy.support_])

mostrar_tempo(tempo_boruta, tempo_greedy, "XGBoost")
avaliar_selecao(features_boruta, "BORUTA (XGBoost)")
avaliar_selecao(features_greedy, "GREEDY BORUTA (XGBoost)")
mostrar_variaveis(features_boruta, features_greedy, "XGBoost")