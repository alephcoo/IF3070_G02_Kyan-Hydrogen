"""Linear Regression from scratch (NumPy saja) dengan gradient descent.

Regularisasi: 'none', 'l2' (Ridge), 'l1' (Lasso, subgradient/proximal). Bias tidak diregularisasi.
Fitur diharapkan sudah distandardisasi (lihat src/preprocessing_regresi.py).
Formulasi mengacu pada objective Ridge/Lasso sklearn:
    J(w) = (1/2n) * ||y - Xw - b||^2 + alpha * R(w)
dengan R(w) = 0.5 * ||w||^2 (L2) atau ||w||_1 (L1).
"""
import numpy as np

from src.base import BaseModel


class LinearRegressionScratch(BaseModel):
    def __init__(self, penalty="none", alpha=0.0, lr=None, n_iter=2000, batch_size=None,
                 tol=1e-9, random_state=42):
        super().__init__(random_state=random_state)
        assert penalty in ("none", "l1", "l2")
        self.penalty, self.alpha = penalty, alpha
        self.lr, self.n_iter, self.batch_size, self.tol = lr, n_iter, batch_size, tol
        self.coef_, self.intercept_, self.loss_history_ = None, 0.0, []

    def _loss(self, X, y):
        r = y - X @ self.coef_ - self.intercept_
        loss = 0.5 * np.mean(r ** 2)
        if self.penalty == "l2":
            loss += 0.5 * self.alpha * np.sum(self.coef_ ** 2)
        elif self.penalty == "l1":
            loss += self.alpha * np.sum(np.abs(self.coef_))
        return loss

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        self.coef_ = np.zeros(d)
        self.intercept_ = float(y.mean())  # inisialisasi bias di rata-rata target
        self.loss_history_ = []
        bs = n if self.batch_size is None else min(self.batch_size, n)
        # lr=None -> 1/L, L = eigenvalue terbesar Hessian (X^T X / n [+ alpha]); aman untuk GD
        lr = self.lr
        if lr is None:
            lam = np.linalg.eigvalsh(X.T @ X / n).max() + (self.alpha if self.penalty == "l2" else 0.0)
            lr = 1.0 / max(lam, 1e-12)
        self.lr_ = lr
        prev = np.inf
        for _ in range(self.n_iter):
            idx = np.arange(n) if bs == n else rng.choice(n, bs, replace=False)
            Xb, yb = X[idx], y[idx]
            r = Xb @ self.coef_ + self.intercept_ - yb
            g_w = Xb.T @ r / len(idx)
            g_b = r.mean()
            if self.penalty == "l2":
                g_w = g_w + self.alpha * self.coef_
            self.coef_ -= lr * g_w
            self.intercept_ -= lr * g_b
            if self.penalty == "l1":  # proximal step (soft-thresholding), bias tidak ikut
                t = lr * self.alpha
                self.coef_ = np.sign(self.coef_) * np.maximum(np.abs(self.coef_) - t, 0.0)
            loss = self._loss(X, y)
            self.loss_history_.append(loss)
            if bs == n and abs(prev - loss) < self.tol:
                break
            prev = loss
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        raise NotImplementedError("Model regresi tidak punya predict_proba")

    @staticmethod
    def normal_equation(X, y, alpha=0.0):
        """Pembanding closed-form (bias tidak diregularisasi)."""
        X, y = np.asarray(X, float), np.asarray(y, float)
        n = len(y)
        Xc, yc = X - X.mean(0), y - y.mean()
        w = np.linalg.solve(Xc.T @ Xc / n + alpha * np.eye(X.shape[1]), Xc.T @ yc / n)
        return w, y.mean() - X.mean(0) @ w
