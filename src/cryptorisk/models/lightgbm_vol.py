"""Gradient-boosted conditional variance (LightGBM) with a Student-t innovation.

The boosting counterpart of the suite's two machine-learning models. Trees
predict ``f_t = log h_t``, the log of next-day variance, by minimising the
Gaussian negative log-likelihood (QLIKE up to constants)

    L(f_t) = r_t^2 * exp(-f_t) + f_t,

whose minimiser in expectation is the true conditional variance, so no
log-squared-return bias correction is needed. Gradient ``1 - r^2 e^{-f}`` and
Hessian ``r^2 e^{-f}`` are passed to LightGBM as a custom objective. The
boosting starts from the window's unconditional log-variance.

Features are the same HAR-style frame as RF-QR (``random_forest._feature_frame``),
so a difference between the two is the learner and the target, not the inputs.
The tail is a unit-variance Student-t.

Boosting fits the training rows closely, so in-sample standardized residuals
look thinner-tailed and smaller than real forecast errors: calibrating on them
gave a 99% VaR breached on about 2.4% of days. The variance level and the
Student-t degrees of freedom are therefore estimated from *out-of-fold*
residuals (contiguous blocks inside the window, each predicted by a model that
did not see it); the forecast itself comes from the fit on the whole window.

Hyper-parameters are fixed in advance and deliberately small (shallow trees,
slow learning rate, row/column subsampling): the window has about 500 noisy
observations and nothing is tuned on out-of-sample data.

``lightgbm`` is part of the optional ``ml`` extra.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from cryptorisk.models._dist import student_t_z
from cryptorisk.models.base import Context, EmpiricalDist, ParametricDist, PredictiveDist
from cryptorisk.models.random_forest import _MIN_TRAIN, _SEED, _feature_frame

_HESS_FLOOR = 1e-3   # a near-zero return gives a near-zero Hessian; keep leaf values finite
_F_CLIP = 6.0        # trees may move log-variance at most this far from the unconditional level


def _qlike_objective(y_true: np.ndarray, f: np.ndarray):
    ratio = y_true * np.exp(-f)      # y_true is r^2
    return 1.0 - ratio, np.maximum(ratio, _HESS_FLOOR)


class LightGbmVol:
    """LightGBM forecast of next-day variance, Student-t tail. Refit every day."""

    def __init__(
        self,
        n_estimators: int = 150,
        learning_rate: float = 0.03,
        num_leaves: int = 4,
        min_child_samples: int = 25,
        cv_folds: int = 5,
        name: str | None = None,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.cv_folds = cv_folds
        self.name = name or "LightGBM-Vol"

    def _fit(self, ctx: Context):
        """``(booster, feature_names, x_train, r_train, x_fcast, base)`` or ``None``
        when the window cannot support a fit."""
        r = ctx.returns
        n = r.size
        feats = _feature_frame(r, ctx.realized)
        mask = feats.iloc[:n].notna().all(axis=1).to_numpy()
        x_fcast = feats.iloc[n].to_numpy()
        if mask.sum() < _MIN_TRAIN or not np.all(np.isfinite(x_fcast)):
            return None
        x_train = feats.iloc[:n].to_numpy()[mask]
        r_train = r[mask]
        base = float(np.log(np.var(r_train) + 1e-18))
        try:
            gbm = self._boost(x_train, r_train, base)
        except (ValueError, FloatingPointError):
            return None
        return gbm, list(feats.columns), x_train, r_train, x_fcast, base

    def _boost(self, x: np.ndarray, r: np.ndarray, base: float):
        from lightgbm import LGBMRegressor

        gbm = LGBMRegressor(
            objective=_qlike_objective,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=_SEED,
            n_jobs=1,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
        gbm.fit(x, r**2, init_score=np.full(r.size, base))
        return gbm

    def _out_of_fold_var(self, x: np.ndarray, r: np.ndarray, base: float) -> np.ndarray:
        """Variance for every training row from a model that did not see its block."""
        h = np.empty(r.size)
        for block in np.array_split(np.arange(r.size), self.cv_folds):
            rest = np.ones(r.size, bool)
            rest[block] = False
            h[block] = np.exp(self._log_var(self._boost(x[rest], r[rest], base), x[block], base))
        return h

    @staticmethod
    def _log_var(gbm, x: np.ndarray, base: float) -> np.ndarray:
        # with a custom objective `predict` returns the raw boosted score, without init_score
        return base + np.clip(gbm.predict(x), -_F_CLIP, _F_CLIP)

    def fit_predict(self, ctx: Context) -> PredictiveDist:
        fit = self._fit(ctx)
        if fit is None:
            return EmpiricalDist(ctx.returns)
        gbm, _, x_train, r_train, x_fcast, base = fit
        h_next = float(np.exp(self._log_var(gbm, x_fcast.reshape(1, -1), base)[0]))
        if not np.isfinite(h_next) or h_next <= 0:
            return EmpiricalDist(ctx.returns)
        try:
            z = r_train / np.sqrt(self._out_of_fold_var(x_train, r_train, base))
        except (ValueError, FloatingPointError):
            return EmpiricalDist(ctx.returns)
        z = z[np.isfinite(z)]
        scale2 = float(np.mean(z**2)) if z.size else 1.0
        if np.isfinite(scale2) and scale2 > 0:
            h_next *= scale2
            z = z / np.sqrt(scale2)
        nu = float(np.clip(stats.t.fit(z, floc=0)[0], 3.0, 50.0)) if z.size > 50 else 6.0
        ppf, cdf, es = student_t_z(nu)
        return ParametricDist(loc=0.0, scale=float(np.sqrt(h_next)), z_ppf=ppf, z_cdf=cdf, z_es=es)

    def explain(self, ctx: Context) -> dict | None:
        """Gain-based feature importance for this window's fit (shares sum to 1)."""
        fit = self._fit(ctx)
        if fit is None:
            return None
        gbm, names, *_ = fit
        gain = gbm.booster_.feature_importance(importance_type="gain").astype(float)
        total = gain.sum()
        return {"features": names, "importance": (gain / total if total > 0 else gain).tolist()}
