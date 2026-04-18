"""
Genera practica1_notebook.ipynb con todas las celdas de la Practica 1.

Uso:
    uv run python make_notebook.py
"""

from textwrap import dedent
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(dedent(text).strip("\n")))

def code(text):
    cells.append(nbf.v4.new_code_cell(dedent(text).strip("\n")))


md("""
# Práctica 1 — Pipeline ML para detección de impago en LendingClub

**Curso:** Modelización en Ingeniería de Datos — CUNEF 2026

## Objetivo
Construir un pipeline alternativo al base y comparar tres familias de modelos.

- **Preprocesamiento alternativo:** `src/preprocessing/practica1_preprocessing.py`
  (IterativeImputer + OrdinalEncoder/TargetEncoder + PowerTransformer + ratios financieros).
- **Filtrado alternativo:** `src/filtering/practica1_filtering.py`
  (VarianceThreshold + SelectKBest con información mutua).
- **Modelos:** HistGradientBoostingClassifier, SVC(rbf), MLPClassifier.
- **Métricas en test:** Accuracy, Precision (impago), Recall (impago), PR-AUC.
- **Comparación** con el modelo base FICO (umbral 0.67 sobre FICO normalizado).

## Datos
- `data/df_train_small.csv` — 80.000 filas, distribución original ~80/20.
- `data/df_test_small.csv` — 20.000 filas, misma distribución.

## Target
`loan_status != 'Fully Paid'` → clase 1 = impago.
""")

code("""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    precision_recall_curve, auc, confusion_matrix,
)

from src.preprocessing.practica1_preprocessing import Practica1Preprocess
from src.filtering.practica1_filtering import Practica1Filtering

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid")
""")

md("""
## 1. Preprocesamiento

Instanciamos `Practica1Preprocess` con `data/variables_withExperts.xlsx`
(incluye grade, sub_grade, fico_range_*, int_rate, installment, ...).

Diferencias respecto a `BasePreprocess`:

- **Imputación numérica:** `IterativeImputer` (MICE) — multivariante,
  aprovecha correlaciones entre columnas. Alternativa al -1 sentinel.
- **Imputación categórica:** `SimpleImputer(most_frequent)` aplicado
  uniformemente.
- **Categóricas ordinales** (grade A→G, sub_grade, emp_length, term) con
  `OrdinalEncoder` y orden explícito. Mantiene la estructura ordinal
  que OneHotEncoder pierde.
- **Categóricas nominales** con `TargetEncoder`: codifica cada categoría
  por la probabilidad media de impago en ese grupo (con smoothing auto
  y CV interno para reducir leakage).
- **Escalado numérico:** `PowerTransformer(yeo-johnson, standardize=True)`
  — normaliza distribuciones sesgadas (monetarias) y tolera negativos.
- **Features nuevas por dominio financiero:**
  - `fico_medio = (fico_range_low + fico_range_high) / 2`
  - `installment_to_income = installment * 12 / annual_inc`
  - `loan_to_income = loan_amnt / annual_inc`
  - `credit_history_years = issue_year − earliest_cr_line_year`
  - `bin__annual_inc` — quintil de renta (`KBinsDiscretizer`).

El `fit` se hace SOLO en train.
""")

code("""
pre = Practica1Preprocess(
    var_to_process="data/variables_withExperts.xlsx",
    target="loan_status",
)

pre.fit("data/df_train_small.csv")  # aprende SOLO en train

X_train, y_train = pre.transform("data/df_train_small.csv")
X_test,  y_test  = pre.transform("data/df_test_small.csv")

print(f"X_train shape: {X_train.shape}")
print(f"X_test  shape: {X_test.shape}")
print(f"Impago en train: {y_train.mean().values[0]:.2%}")
print(f"Impago en test : {y_test.mean().values[0]:.2%}")
""")

code("""
# y como array 1D para los modelos
y_train_1d = y_train.values.ravel().astype(int)
y_test_1d  = y_test.values.ravel().astype(int)

# Aseguramos tipos numéricos homogéneos
X_train = X_train.astype(np.float64)
X_test  = X_test.astype(np.float64)

X_train.head()
""")

md("""
## 2. Filtrado de features

`Practica1Filtering` en dos etapas puramente scikit-learn:

1. **VarianceThreshold(0.0)** — elimina features estrictamente constantes.
2. **SelectKBest(mutual_info_classif, k=50)** — rankea features por
   información mutua con el target. MI captura dependencias no lineales,
   algo típico en riesgo crediticio.

El fit del filtrado también es SOLO sobre train.
""")

code("""
flt = Practica1Filtering(variance_threshold=0.0, k=50, random_state=RANDOM_STATE)
flt.fit(X_train, y_train_1d)

X_train_sel = flt.transform(X_train).astype(np.float64)
X_test_sel  = flt.transform(X_test).astype(np.float64)

flt.print_summary()

print("\\nTop 10 features por información mutua:")
print(flt.top_features(10))
""")

md("""
## 3. Entrenamiento de tres modelos

### 3.1 Ensemble: `HistGradientBoostingClassifier`

Gradient boosting basado en histogramas. Parámetros razonables para datos
tabulares desbalanceados:

- `learning_rate=0.05`, `max_iter=300` — aprendizaje gradual y suficiente profundidad temporal.
- `max_depth=7`, `min_samples_leaf=30` — control de sobreajuste.
- `l2_regularization=1.0` — regularización L2.
- `class_weight='balanced'` — compensa el desbalanceo 80/20.
""")

code("""
hgb = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=300,
    max_depth=7,
    min_samples_leaf=30,
    l2_regularization=1.0,
    class_weight="balanced",
    random_state=RANDOM_STATE,
)
hgb.fit(X_train_sel, y_train_1d)

proba_hgb = hgb.predict_proba(X_test_sel)[:, 1]
pred_hgb  = (proba_hgb >= 0.5).astype(int)

print("HistGradientBoosting entrenado.")
""")

md("""
### 3.2 SVM: `SVC(kernel='rbf', probability=True)`

SVC con kernel RBF y `probability=True` (necesario para PR-AUC).
SVC escala O(n²)–O(n³) en muestras: con 80.000 filas sería inviable.
Entrenamos con una **muestra estratificada de 15.000 filas** manteniendo
la proporción 80/20. Evaluación siempre sobre el test completo.
""")

code("""
X_train_svm, _, y_train_svm, _ = train_test_split(
    X_train_sel, y_train_1d,
    train_size=15000,
    stratify=y_train_1d,
    random_state=RANDOM_STATE,
)

svc = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale",
    class_weight="balanced",
    probability=True,
    cache_size=500,
    random_state=RANDOM_STATE,
)
svc.fit(X_train_svm, y_train_svm)

proba_svc = svc.predict_proba(X_test_sel)[:, 1]
pred_svc  = (proba_svc >= 0.5).astype(int)

print("SVC entrenado.")
""")

md("""
### 3.3 Red neuronal: `MLPClassifier`

MLP (100, 50). `MLPClassifier` no soporta `class_weight` ni `sample_weight`,
así que entrenamos sin reponderar y confiamos en que la probabilidad
resultante refleje bien el orden relativo de riesgo (PR-AUC no depende
del umbral). Activamos `early_stopping` para cortar si la validación
interna deja de mejorar.
""")

code("""
mlp = MLPClassifier(
    hidden_layer_sizes=(100, 50),
    activation="relu",
    solver="adam",
    alpha=1e-4,
    batch_size=256,
    learning_rate_init=1e-3,
    max_iter=100,
    early_stopping=True,
    n_iter_no_change=10,
    validation_fraction=0.1,
    random_state=RANDOM_STATE,
)
mlp.fit(X_train_sel, y_train_1d)

proba_mlp = mlp.predict_proba(X_test_sel)[:, 1]
pred_mlp  = (proba_mlp >= 0.5).astype(int)

print(f"MLP entrenado ({mlp.n_iter_} iteraciones, loss final={mlp.loss_:.4f}).")
""")

md("""
## 4. Evaluación en test

Cuatro métricas por modelo:

- **Accuracy** — proporción global de aciertos.
- **Precision (clase 1 = impago)** — de los que predecimos impago, cuántos lo son.
- **Recall (clase 1 = impago)** — de los impagos reales, cuántos detectamos.
- **PR-AUC** — área bajo la curva Precisión-Recall. Más informativa que
  ROC-AUC cuando las clases están desbalanceadas.

En banca, el **recall** sobre impagos es crítico (un impago no detectado
es una pérdida) y **PR-AUC** resume la calidad del ranking de riesgo.
""")

code("""
def eval_model(name, y_true, y_pred, y_proba):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec  = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    p_vals, r_vals, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = auc(r_vals, p_vals)
    return {
        "Modelo": name,
        "Accuracy": acc,
        "Precision (impago)": prec,
        "Recall (impago)": rec,
        "PR-AUC": pr_auc,
    }

results = [
    eval_model("HistGradientBoosting", y_test_1d, pred_hgb, proba_hgb),
    eval_model("SVC (rbf)",             y_test_1d, pred_svc, proba_svc),
    eval_model("MLP (100, 50)",         y_test_1d, pred_mlp, proba_mlp),
]
df_results = pd.DataFrame(results).set_index("Modelo").round(4)
df_results
""")

code("""
# Matrices de confusión de los 3 modelos
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, pred) in zip(
    axes,
    [("HistGradientBoosting", pred_hgb),
     ("SVC (rbf)", pred_svc),
     ("MLP", pred_mlp)],
):
    cm = confusion_matrix(y_test_1d, pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False,
                xticklabels=["Fully Paid", "Impago"],
                yticklabels=["Fully Paid", "Impago"])
    ax.set_title(name)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
plt.tight_layout()
plt.show()
""")

md("""
## 5. Modelo base de referencia (FICO)

Construido en `03_modelo_base.ipynb`: clasificador naive que usa solo el
FICO medio normalizado a [0, 1] con umbral 0.67 (~670 FICO).

- FICO normalizado >= 0.67 → predicción 0 (Fully Paid)
- FICO normalizado <  0.67 → predicción 1 (Impago)

Lo recomputamos sobre `df_test_small.csv` para comparar en igualdad de condiciones.
""")

code("""
test_raw = pd.read_csv("data/df_test_small.csv", low_memory=False)

fico_medio = (test_raw["fico_range_low"] + test_raw["fico_range_high"]) / 2.0
fico_norm  = (fico_medio - 300) / (850 - 300)  # [300, 850] → [0, 1]

pred_base  = (fico_norm < 0.67).astype(int).values
score_base = (1 - fico_norm).values  # score "de impago": más alto si FICO más bajo

y_base_true = (test_raw["loan_status"] != "Fully Paid").astype(int).values

base_row = eval_model("Base FICO (umbral 0.67)", y_base_true, pred_base, score_base)
pd.DataFrame([base_row]).set_index("Modelo").round(4)
""")

md("""
## 6. Tabla comparativa

Cuatro filas: modelo base + los tres modelos entrenados.
""")

code("""
df_all = pd.DataFrame([base_row] + results).set_index("Modelo").round(4)
df_all
""")

code("""
fig, ax = plt.subplots(figsize=(11, 5))
df_all.plot(kind="bar", ax=ax, rot=15, edgecolor="black")
ax.set_title("Comparativa de métricas en test")
ax.set_ylabel("Valor")
ax.set_ylim(0, 1)
ax.legend(loc="upper right", ncol=4)
plt.tight_layout()
plt.show()
""")

md("""
## 7. Análisis y conclusiones

Rellena esta sección a mano tras ejecutar el notebook, comentando sobre los
resultados reales que obtengas. Plantilla orientativa:

- **Qué modelo supera al base en qué métrica**: comparar cada fila con la del
  modelo base FICO (~72% acc, ~26% precision, ~24% recall).
- **Qué modelo es el mejor globalmente** según PR-AUC, que es la métrica más
  fiable con clases desbalanceadas.
- **Por qué MLP puede quedarse atrás**: no tiene `class_weight` nativo, así que
  aprende a favorecer la clase mayoritaria (Fully Paid). Para mejorar podrían
  aplicarse:
  - Reescalado de clases por sub-muestreo explícito.
  - Umbral de decisión distinto de 0.5 (p. ej. 0.3) para maximizar recall.
  - Mayor capacidad de red (más neuronas o capas).
- **Precision vs Recall**: en banca se prefiere alto recall (no perder impagos)
  aunque baje la precision. El umbral de decisión se suele bajar por debajo
  de 0.5 precisamente por eso. Aquí mantenemos 0.5 por simplicidad, pero la
  PR-AUC resume el comportamiento del modelo en todos los umbrales.
- **Limitaciones del enfoque**:
  - SVC se entrenó solo con 15k filas (restricción de tiempo).
  - No se hizo búsqueda de hiperparámetros (tal y como pide el enunciado).
  - No se incluyen variables de texto (`emp_title`, `desc`) que sí usa la base.
""")

nb.cells = cells
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3 (.venv)",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3.11"},
}

with open("practica1_notebook.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("practica1_notebook.ipynb generado.")