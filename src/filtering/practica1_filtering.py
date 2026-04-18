"""
Practica 1 — Pipeline de filtrado alternativo.

Diferencias respecto a BaseFiltering:
  - BaseFiltering usa 3 etapas: DropConstantFeatures, DropCorrelatedFeatures y
    ProbeFeatureSelection (feature-engine) con RandomForest interno.
  - Aquí usamos un pipeline de 2 etapas puramente scikit-learn:
      1. VarianceThreshold  -> elimina features de varianza ~0 (constantes).
      2. SelectKBest con mutual_info_classif -> selecciona las K features con
         mayor información mutua respecto al target. A diferencia de Pearson
         (que sólo captura relaciones lineales), la información mutua mide
         cualquier dependencia estadística, lo que encaja mejor con un target
         desbalanceado y relaciones no lineales (típicas en riesgo crediticio).
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import (
    SelectKBest,
    VarianceThreshold,
    mutual_info_classif,
)


class Practica1Filtering:
    """
    Pipeline de selección de features en 2 etapas con patrón fit/transform.

    Parámetros
    ----------
    variance_threshold : float
        Umbral de varianza por debajo del cual se descarta una feature.
        0.0 elimina únicamente las constantes estrictas.
    k : int
        Número de features a conservar tras SelectKBest.
    random_state : int
        Semilla para mutual_info_classif (usa aleatoriedad interna).
    """

    def __init__(self, variance_threshold=0.0, k=50, random_state=42):
        self.variance_threshold_value = variance_threshold
        self.k = k
        self.random_state = random_state

    def _mi_score(self, X, y):
        """Scoring function que fija random_state (SelectKBest no la pasa)."""
        return mutual_info_classif(X, y, random_state=self.random_state)

    def fit(self, X_data, y_data):
        # aseguramos y 1D numérico
        if isinstance(y_data, pd.DataFrame):
            y_data = y_data.iloc[:, 0]
        y = np.asarray(y_data).ravel().astype(int)

        # Paso 1: eliminar features con varianza <= threshold
        self.variance_filter = VarianceThreshold(threshold=self.variance_threshold_value)
        self.variance_filter.fit(X_data)
        self.cols_after_variance = (
            X_data.columns[self.variance_filter.get_support()].tolist()
        )
        self.n_dropped_variance = X_data.shape[1] - len(self.cols_after_variance)
        X_var = X_data[self.cols_after_variance]

        # Paso 2: SelectKBest con información mutua
        effective_k = min(self.k, X_var.shape[1])
        self.select_kbest = SelectKBest(score_func=self._mi_score, k=effective_k)
        self.select_kbest.fit(X_var, y)

        mask = self.select_kbest.get_support()
        self.selected_features = X_var.columns[mask].tolist()
        self.mi_scores = pd.Series(
            self.select_kbest.scores_, index=X_var.columns, name="mi_score"
        ).sort_values(ascending=False)
        self.n_dropped_kbest = X_var.shape[1] - len(self.selected_features)

        # info para print_summary
        self.n_features_initial = X_data.shape[1]
        self.n_features_final = len(self.selected_features)
        return self

    def transform(self, X_data):
        X_var = X_data[self.cols_after_variance]
        X_sel = self.select_kbest.transform(X_var)
        return pd.DataFrame(
            X_sel, columns=self.selected_features, index=X_data.index
        )

    def print_summary(self):
        print("=" * 60)
        print("RESUMEN DEL PIPELINE DE FILTRADO (Practica1Filtering)")
        print("=" * 60)
        print(f"  Features iniciales:                {self.n_features_initial}")
        print(f"  Eliminadas por varianza (~0):     -{self.n_dropped_variance}")
        print(f"  Eliminadas por SelectKBest (MI):  -{self.n_dropped_kbest}")
        print(f"  Features seleccionadas finales:    {self.n_features_final}")
        print("=" * 60)

    def top_features(self, n=10):
        """Devuelve las top-n features por información mutua (entre las que pasaron
        la varianza)."""
        return self.mi_scores.head(n)