"""A fitted linear classifier, reduced to the four arrays that define it.

The learned scorers are fitted with scikit-learn and then scored through this
object instead of through the fitted estimator. Two reasons. A certificate is a
threshold on a score, so the score computed when the certificate is issued and the
score computed when a question is asked must be the same arithmetic -- one code
path, not an estimator on one side and a reimplementation on the other. And four
arrays can be written to a file and read back without unpickling anything.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["LinearReadout"]


@dataclass
class LinearReadout:
    """P(wrong) = sigmoid(((x - mean) / scale) . coef + intercept)."""

    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    @classmethod
    def from_pipeline(cls, pipeline) -> "LinearReadout":
        """Read a fitted StandardScaler -> LogisticRegression pipeline."""
        scaler, logit = pipeline.named_steps["scale"], pipeline.named_steps["logit"]
        if list(logit.classes_) != [0.0, 1.0]:
            raise ValueError(f"expected labels 0 (right) and 1 (wrong), got {list(logit.classes_)}")
        return cls(
            mean=np.asarray(scaler.mean_, dtype=np.float64),
            scale=np.asarray(scaler.scale_, dtype=np.float64),
            coef=np.asarray(logit.coef_[0], dtype=np.float64),
            intercept=float(logit.intercept_[0]),
        )

    def probability(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.coef.size:
            raise ValueError(f"expected {self.coef.size} features per row, got shape {X.shape}")
        margin = ((X - self.mean) / self.scale) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-margin))

    def arrays(self, prefix: str) -> dict[str, np.ndarray]:
        return {
            f"{prefix}.mean": self.mean,
            f"{prefix}.scale": self.scale,
            f"{prefix}.coef": self.coef,
            f"{prefix}.intercept": np.array([self.intercept]),
        }

    @classmethod
    def from_arrays(cls, arrays, prefix: str) -> "LinearReadout":
        return cls(
            mean=np.asarray(arrays[f"{prefix}.mean"], dtype=np.float64),
            scale=np.asarray(arrays[f"{prefix}.scale"], dtype=np.float64),
            coef=np.asarray(arrays[f"{prefix}.coef"], dtype=np.float64),
            intercept=float(arrays[f"{prefix}.intercept"][0]),
        )
