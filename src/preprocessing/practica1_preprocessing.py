"""
Practica 1 — Preprocesamiento alternativo para LendingClub.

Diferencias respecto a BasePreprocess:
  - Imputación numérica con IterativeImputer (MICE) en vez de mediana/moda + sentinel -1.
  - Imputación categórica con SimpleImputer(most_frequent) + sentinel explícito.
  - Categóricas ordinales (grade, sub_grade, emp_length, term) con OrdinalEncoder
    usando orden natural explícito; resto de categóricas con TargetEncoder.
  - Numéricas escaladas con PowerTransformer (Yeo-Johnson) en vez de QuantileTransformer.
  - Features nuevas por dominio financiero (fico_medio, ratios cuota/ingreso,
    histórico de crédito en años, binning de renta) en vez de PolynomialFeatures.
  - Usa data/variables_withExperts.xlsx (incluye grade, fico, int_rate, ...).
"""

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.preprocessing import (
    KBinsDiscretizer,
    OrdinalEncoder,
    PowerTransformer,
    TargetEncoder,
)


class Practica1Preprocess:
    """
    Pipeline de preprocesamiento alternativo con interfaz fit/transform
    equivalente a BasePreprocess: se pasan rutas a CSV, no DataFrames.
    """

    # Variables categóricas con orden natural (orden explícito).
    ORDINAL_CATEGORIES = {
        "grade": ["A", "B", "C", "D", "E", "F", "G"],
        "sub_grade": [f"{g}{n}" for g in "ABCDEFG" for n in range(1, 6)],
        "emp_length": [
            "< 1 year", "1 year", "2 years", "3 years", "4 years",
            "5 years", "6 years", "7 years", "8 years", "9 years", "10+ years",
        ],
        # En el CSV original 'term' viene como ' 36 months' / ' 60 months' (con espacio inicial)
        "term": [" 36 months", " 60 months"],
    }

    # Texto libre: el pipeline base lo codifica con e5-small-v2. Aquí lo descartamos
    # para no arrastrar dependencia de sentence-transformers y centrarnos en
    # técnicas puramente scikit-learn / feature-engine.
    TEXT_VARS_TO_DROP = ["emp_title", "desc", "title", "url"]

    def __init__(self, var_to_process, target):
        df_vars = pd.read_excel(var_to_process)
        self.raw_predictors_vars = (
            df_vars.query("posible_predictora == 'si'").variable.tolist()
        )
        self.target_var = target

    # ------------------------------------------------------------------
    # helpers internos
    # ------------------------------------------------------------------

    def _load_X_y(self, data):
        df = pd.read_csv(data, low_memory=False)
        present = [v for v in self.raw_predictors_vars if v in df.columns]
        X = df[present].copy()
        y = df[[self.target_var]].copy()
        return X, y

    def _parse_dates_and_generate_features(self, X):
        """Parsea fechas y genera features financieras. Determinista."""
        # earliest_cr_line -> año
        if "earliest_cr_line" in X.columns:
            ecl = pd.to_datetime(X["earliest_cr_line"], errors="coerce")
            X["earliest_cr_line_year"] = ecl.dt.year
            X = X.drop(columns=["earliest_cr_line"])

        # issue_d -> año + histórico de crédito
        if "issue_d" in X.columns:
            issue = pd.to_datetime(X["issue_d"], errors="coerce")
            X["issue_year"] = issue.dt.year
            if "earliest_cr_line_year" in X.columns:
                X["credit_history_years"] = X["issue_year"] - X["earliest_cr_line_year"]
            X = X.drop(columns=["issue_d"])

        # FICO medio
        if {"fico_range_low", "fico_range_high"}.issubset(X.columns):
            X["fico_medio"] = (X["fico_range_low"] + X["fico_range_high"]) / 2.0

        # Ratios financieros (protegidos contra división por cero)
        if {"installment", "annual_inc"}.issubset(X.columns):
            denom = X["annual_inc"].replace(0, np.nan)
            X["installment_to_income"] = (X["installment"] * 12) / denom
        if {"loan_amnt", "annual_inc"}.issubset(X.columns):
            denom = X["annual_inc"].replace(0, np.nan)
            X["loan_to_income"] = X["loan_amnt"] / denom

        # revol_util a veces viene como '10.3%' (string). Lo convertimos a float.
        if "revol_util" in X.columns and X["revol_util"].dtype == "object":
            X["revol_util"] = (
                X["revol_util"].astype(str).str.rstrip("%").replace("nan", np.nan).astype(float)
            )

        # Reemplazamos ±inf por NaN para que el imputador los maneje
        X = X.replace([np.inf, -np.inf], np.nan)
        return X

    def _split_columns(self, X):
        ordinal_cols = [c for c in self.ORDINAL_CATEGORIES if c in X.columns]
        text_to_drop = [c for c in self.TEXT_VARS_TO_DROP if c in X.columns]
        all_object = X.select_dtypes(include="object").columns.tolist()
        nominal_cols = [
            c for c in all_object if c not in ordinal_cols and c not in text_to_drop
        ]
        numeric_cols = [
            c for c in X.columns
            if c not in ordinal_cols + nominal_cols + text_to_drop
        ]
        return ordinal_cols, nominal_cols, numeric_cols, text_to_drop

    # ------------------------------------------------------------------
    # fit / transform
    # ------------------------------------------------------------------

    def fit(self, data):
        X, y = self._load_X_y(data)
        y_bin = (y[self.target_var] != "Fully Paid").astype(int)

        # drop columnas con >98% nulos
        size = X.shape[0]
        nulls_perc = X.isnull().sum() / size
        self.var_with_most_nulls = nulls_perc[nulls_perc > 0.98].index.tolist()
        X = X.drop(columns=self.var_with_most_nulls)

        # fechas + features nuevas
        X = self._parse_dates_and_generate_features(X)

        # división por tipo
        (self.ordinal_cols, self.nominal_cols,
         self.numeric_cols, self.text_dropped) = self._split_columns(X)
        X = X.drop(columns=self.text_dropped)

        # ---- imputación categórica ----
        self.cat_cols = self.ordinal_cols + self.nominal_cols
        if self.cat_cols:
            self.cat_imputer = SimpleImputer(strategy="most_frequent")
            self.cat_imputer.fit(X[self.cat_cols])
        else:
            self.cat_imputer = None

        # ---- imputación numérica (MICE) ----
        if self.numeric_cols:
            self.num_imputer = IterativeImputer(max_iter=5, random_state=42)
            self.num_imputer.fit(X[self.numeric_cols])
        else:
            self.num_imputer = None

        # ---- encoders categóricos ----
        if self.cat_cols:
            X_cat_imp = pd.DataFrame(
                self.cat_imputer.transform(X[self.cat_cols]),
                columns=self.cat_cols, index=X.index,
            )
        else:
            X_cat_imp = pd.DataFrame(index=X.index)

        if self.ordinal_cols:
            self.ordinal_encoder = OrdinalEncoder(
                categories=[self.ORDINAL_CATEGORIES[c] for c in self.ordinal_cols],
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
            self.ordinal_encoder.fit(X_cat_imp[self.ordinal_cols])
        else:
            self.ordinal_encoder = None

        if self.nominal_cols:
            self.target_encoder = TargetEncoder(smooth="auto", random_state=42)
            self.target_encoder.fit(X_cat_imp[self.nominal_cols], y_bin)
        else:
            self.target_encoder = None

        # ---- scaler numérico ----
        if self.numeric_cols:
            X_num_imp = pd.DataFrame(
                self.num_imputer.transform(X[self.numeric_cols]),
                columns=self.numeric_cols, index=X.index,
            )
            self.power_transformer = PowerTransformer(method="yeo-johnson", standardize=True)
            self.power_transformer.fit(X_num_imp)

            # binning de annual_inc como feature adicional
            if "annual_inc" in self.numeric_cols:
                self.income_binner = KBinsDiscretizer(
                    n_bins=5, encode="ordinal", strategy="quantile"
                )
                self.income_binner.fit(X_num_imp[["annual_inc"]])
            else:
                self.income_binner = None
        else:
            self.power_transformer = None
            self.income_binner = None

        return self

    def transform(self, data):
        X, y = self._load_X_y(data)
        X = X.drop(columns=[c for c in self.var_with_most_nulls if c in X.columns])
        X = self._parse_dates_and_generate_features(X)
        X = X.drop(columns=[c for c in self.text_dropped if c in X.columns])

        # imputación
        if self.cat_imputer is not None:
            X_cat_imp = pd.DataFrame(
                self.cat_imputer.transform(X[self.cat_cols]),
                columns=self.cat_cols, index=X.index,
            )
        else:
            X_cat_imp = pd.DataFrame(index=X.index)

        if self.num_imputer is not None:
            X_num_imp = pd.DataFrame(
                self.num_imputer.transform(X[self.numeric_cols]),
                columns=self.numeric_cols, index=X.index,
            )
        else:
            X_num_imp = pd.DataFrame(index=X.index)

        pieces = []

        # encoders
        if self.ordinal_encoder is not None:
            X_ord = self.ordinal_encoder.transform(X_cat_imp[self.ordinal_cols])
            pieces.append(pd.DataFrame(
                X_ord, columns=[f"ord__{c}" for c in self.ordinal_cols], index=X.index
            ))

        if self.target_encoder is not None:
            X_nom = self.target_encoder.transform(X_cat_imp[self.nominal_cols])
            pieces.append(pd.DataFrame(
                X_nom, columns=[f"te__{c}" for c in self.nominal_cols], index=X.index
            ))

        # numérico escalado
        if self.power_transformer is not None:
            X_num_scaled = self.power_transformer.transform(X_num_imp)
            pieces.append(pd.DataFrame(
                X_num_scaled, columns=[f"pw__{c}" for c in self.numeric_cols], index=X.index
            ))

        # binning de income (feature adicional)
        if self.income_binner is not None:
            X_bin = self.income_binner.transform(X_num_imp[["annual_inc"]])
            pieces.append(pd.DataFrame(
                X_bin, columns=["bin__annual_inc"], index=X.index
            ))

        X_out = pd.concat(pieces, axis=1)
        y_out = (y[self.target_var] != "Fully Paid").astype(int).to_frame()
        return X_out, y_out