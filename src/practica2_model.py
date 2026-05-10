import numpy as np


class Practica2Model:
    def __init__(
        self,
        point_model,
        interval_models,
        threshold=0.5,
        lower_q=10,
        upper_q=90,
    ):
        self.point_model = point_model
        self.interval_models = interval_models
        self.threshold = threshold
        self.lower_q = lower_q
        self.upper_q = upper_q

    def predict_proba(self, X):
        return self.point_model.predict_proba(X)

    def predict(self, X):
        p_default = self.predict_proba(X)[:, 1]
        return (p_default >= self.threshold).astype(int)

    def predict_interval(self, X):
        p_default = self.predict_proba(X)[:, 1]

        bootstrap_probs = np.column_stack([
            model.predict_proba(X)[:, 1]
            for model in self.interval_models
        ])

        p_low = np.percentile(bootstrap_probs, self.lower_q, axis=1)
        p_high = np.percentile(bootstrap_probs, self.upper_q, axis=1)

        return p_default, p_low, p_high