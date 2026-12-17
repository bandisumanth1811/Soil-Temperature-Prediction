"""Masked-target multi-output regressors (LR, DT, RF, XGBoost, ANN).

Every model is ONE estimator fitted jointly on a two-column target matrix Y (n x 2) that may contain NaN.
Missing target values are never imputed: they are masked, i.e. they contribute nothing to the training loss.
Both outputs receive balanced weights w_j = mean(n)/n_j (n_j = number of available training values of output j), so the more frequently
observed output does not dominate the loss.  Targets are standardised with training-set (available-value) statistics; predictions are returned in the
original units.  Pre-processing statistics are stored on the fitted object (x_mean_, x_std_, y_mean_, y_std_, w_).
Every `fit` accepts `time` (day numbers of the rows); only the ANN uses it (chronological internal validation split).
"""
import numpy as np
from joblib import Parallel, delayed


class _MaskedBase:
    def _prepare(self, X, Y, mask=None):
        X = np.asarray(X, float); Y = np.asarray(Y, float)
        M = ~np.isnan(Y) if mask is None else np.asarray(mask, bool)
        assert X.ndim == 2 and Y.ndim == 2 and X.shape[0] == Y.shape[0] and not np.isnan(X).any()
        self.n_available_ = M.sum(0); assert (self.n_available_ > 0).all(), "an output has no available training target"
        self.y_mean_ = np.array([Y[M[:, j], j].mean() for j in range(Y.shape[1])])
        self.y_std_ = np.array([Y[M[:, j], j].std() for j in range(Y.shape[1])])
        self.w_ = self.n_available_.mean() / self.n_available_                      # balanced loss weights
        Z = np.where(M, (np.where(M, Y, 0.0) - self.y_mean_) / self.y_std_, 0.0)   # standardised, 0 where masked (never used)
        self.n_outputs_ = Y.shape[1]; self.n_features_in_ = X.shape[1]
        return X, Z, M.astype(float)

    def _scale_x(self, X, fit=False):
        if fit:
            self.x_mean_ = X.mean(0); self.x_std_ = X.std(0); self.x_std_[self.x_std_ == 0] = 1.0
        return (X - self.x_mean_) / self.x_std_

    def _inverse(self, Zp):
        return Zp * self.y_std_ + self.y_mean_


# ------------------------------------------------------------------ Linear regression
class MaskedLinearRegression(_MaskedBase):
    """One multi-output linear model, masked least squares.  Least squares decouples by output, so with masking this equals one OLS fit per
    output on its available rows (no information is shared between depths); it is nevertheless a single estimator with a 2-column target."""
    def fit(self, X, Y, mask=None, time=None):
        X, Z, M = self._prepare(X, Y, mask); Xs = self._scale_x(X, fit=True); A = np.c_[np.ones(len(Xs)), Xs]
        self.coef_ = np.zeros((Z.shape[1], Xs.shape[1])); self.intercept_ = np.zeros(Z.shape[1])
        for j in range(Z.shape[1]):
            m = M[:, j] > 0; beta = np.linalg.lstsq(A[m], Z[m, j], rcond=None)[0]; self.intercept_[j] = beta[0]; self.coef_[j] = beta[1:]
        return self

    def predict(self, X):
        return self._inverse(self._scale_x(np.asarray(X, float)) @ self.coef_.T + self.intercept_)


# ------------------------------------------------------------------ masked multi-output regression tree (CART)
class MaskedMultiOutputTree(_MaskedBase):
    """CART with a masked, weighted multi-output squared-error criterion:
    gain = sum_j w_j [S_Lj^2/n_Lj + S_Rj^2/n_Rj - S_j^2/n_j]  (sums over AVAILABLE standardised targets only).
    A leaf stores, for every output, the mean of the available targets in the leaf (parent value if the leaf has none)."""
    def __init__(self, max_depth=None, min_samples_leaf=1, random_state=None):
        self.max_depth = max_depth; self.min_samples_leaf = min_samples_leaf; self.random_state = random_state

    def fit(self, X, Y, mask=None, time=None):
        X, Z, M = self._prepare(X, Y, mask); self._build(X, Z, M, self.w_); return self

    def _build(self, X, Z, M, w):
        msl = self.min_samples_leaf; k = Z.shape[1]; feat, thr, left, right, val = [], [], [], [], []
        ZM = Z * M
        def mean_val(idx, parent):
            c = M[idx].sum(0); s = ZM[idx].sum(0); return np.where(c > 0, s / np.maximum(c, 1), parent)
        feat.append(-1); thr.append(0.0); left.append(-1); right.append(-1); val.append(mean_val(np.arange(len(X)), np.zeros(k)))
        stack = [(0, np.arange(len(X)), 0)]
        while stack:
            node, idx, depth = stack.pop(); m = len(idx)
            if m < 2 * msl or (self.max_depth is not None and depth >= self.max_depth): continue
            Xn = X[idx]; order = np.argsort(Xn, axis=0, kind="stable"); xs = np.take_along_axis(Xn, order, 0)
            Zs = ZM[idx][order]; Ms = M[idx][order]                                  # (m, p, k)
            cS = np.cumsum(Zs, axis=0); cC = np.cumsum(Ms, axis=0); S_T = cS[-1]; C_T = cC[-1]   # (p, k)
            i0, i1 = msl - 1, m - msl                                               # left sizes msl .. m-msl
            SL, CL = cS[i0:i1], cC[i0:i1]; SR, CR = S_T - SL, C_T - CL
            term = np.where(CL > 0, SL ** 2 / np.maximum(CL, 1), 0.0) + np.where(CR > 0, SR ** 2 / np.maximum(CR, 1), 0.0)   # (npos, p, k)
            gain = (term * w).sum(2)                                                 # (npos, p)
            ok = xs[i0:i1] < xs[i0 + 1:i1 + 1]; gain = np.where(ok, gain, -np.inf)
            parent = (np.where(C_T[0] > 0, S_T[0] ** 2 / np.maximum(C_T[0], 1), 0.0) * w).sum()       # identical for every feature
            pos, f = np.unravel_index(np.argmax(gain), gain.shape)
            if not np.isfinite(gain[pos, f]) or gain[pos, f] - parent <= 1e-12: continue
            t = 0.5 * (xs[i0 + pos, f] + xs[i0 + pos + 1, f])
            if t >= xs[i0 + pos + 1, f]: t = xs[i0 + pos, f]                    # guard against float rounding of the midpoint
            go = Xn[:, f] <= t
            L, R = idx[go], idx[~go]
            if len(L) == 0 or len(R) == 0: continue
            feat[node] = int(f); thr[node] = float(t)
            for sub in (L, R):
                feat.append(-1); thr.append(0.0); left.append(-1); right.append(-1); val.append(mean_val(sub, val[node]))
            left[node] = len(feat) - 2; right[node] = len(feat) - 1
            stack.append((left[node], L, depth + 1)); stack.append((right[node], R, depth + 1))
        self.feature_ = np.array(feat); self.threshold_ = np.array(thr); self.value_ = np.array(val)
        self.left_ = np.array(left); self.right_ = np.array(right)
        return self

    def predict_standardised(self, X):
        X = np.asarray(X, float); node = np.zeros(len(X), int)
        while True:
            internal = self.feature_[node] >= 0
            if not internal.any(): break
            nd = node[internal]; go = X[internal, self.feature_[nd]] <= self.threshold_[nd]
            node[internal] = np.where(go, self.left_[nd], self.right_[nd])
        return self.value_[node]

    def predict(self, X):
        return self._inverse(self.predict_standardised(X))


def _fit_forest_chunk(X, Z, M, w, seeds, max_depth, msl):
    trees = []
    for s in seeds:
        rng = np.random.RandomState(s); idx = rng.randint(0, len(X), len(X))            # bootstrap sample of rows
        tr = MaskedMultiOutputTree(max_depth=max_depth, min_samples_leaf=msl)
        tr._build(X[idx], Z[idx], M[idx], w); trees.append((tr.feature_, tr.threshold_, tr.value_, tr.left_, tr.right_))
    return trees


class MaskedRandomForest(_MaskedBase):
    """Bagged masked multi-output trees (bootstrap rows, all features at every split = max_features 1.0, as in the New York configuration)."""
    def __init__(self, n_estimators=300, max_depth=None, min_samples_leaf=3, random_state=42, n_jobs=1):
        self.n_estimators = n_estimators; self.max_depth = max_depth; self.min_samples_leaf = min_samples_leaf; self.random_state = random_state; self.n_jobs = n_jobs

    def fit(self, X, Y, mask=None, time=None):
        X, Z, M = self._prepare(X, Y, mask); seeds = self.random_state + np.arange(self.n_estimators)
        nj = 1 if self.n_jobs in (None, 1) else (8 if self.n_jobs == -1 else self.n_jobs); chunks = [c for c in np.array_split(seeds, nj) if len(c)]
        if nj == 1: out = [_fit_forest_chunk(X, Z, M, self.w_, c, self.max_depth, self.min_samples_leaf) for c in chunks]          # sequential (default: parallelism is across folds)
        else: out = Parallel(n_jobs=nj, backend="loky")(delayed(_fit_forest_chunk)(X, Z, M, self.w_, c, self.max_depth, self.min_samples_leaf) for c in chunks)
        self.trees_ = []
        for chunk in out:
            for f, t, v, l, r in chunk:
                tr = MaskedMultiOutputTree(); tr.feature_, tr.threshold_, tr.value_, tr.left_, tr.right_ = f, t, v, l, r; self.trees_.append(tr)
        return self

    def predict(self, X):
        X = np.asarray(X, float); return self._inverse(np.mean([t.predict_standardised(X) for t in self.trees_], axis=0))


class MaskedXGBoost(_MaskedBase):
    """XGBoost with multi_strategy='multi_output_tree' (vector-leaf trees: one tree predicts both depths) trained with a custom masked,
    balanced squared-error objective: gradient and hessian are zero for missing targets."""
    def __init__(self, n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, reg_lambda=1.0, random_state=42):
        self.n_estimators = n_estimators; self.learning_rate = learning_rate; self.max_depth = max_depth; self.subsample = subsample
        self.reg_lambda = reg_lambda; self.random_state = random_state

    def fit(self, X, Y, mask=None, time=None):
        import xgboost as xgb
        X, Z, M = self._prepare(X, Y, mask); w = self.w_[None, :]
        dtrain = xgb.DMatrix(X, label=Z)
        def obj(pred, dm):
            pred = np.asarray(pred).reshape(Z.shape); g = w * M * (pred - Z); h = w * M
            return g, h
        params = dict(tree_method="hist", multi_strategy="multi_output_tree", max_depth=self.max_depth, eta=self.learning_rate, subsample=self.subsample,
                      reg_lambda=self.reg_lambda, seed=self.random_state, nthread=1, base_score=0.0, num_target=Z.shape[1], disable_default_eval_metric=1)
        self.booster_ = xgb.train(params, dtrain, num_boost_round=self.n_estimators, obj=obj)
        return self

    def predict(self, X):
        import xgboost as xgb
        return self._inverse(np.asarray(self.booster_.predict(xgb.DMatrix(np.asarray(X, float)))).reshape(len(X), self.n_outputs_))


class MaskedANN(_MaskedBase):
    """One MLP with shared hidden layers (32, 16), ReLU, two linear outputs, trained with Adam on a masked, balanced MSE loss.

    Chronological, leakage-free training protocol (replaces the earlier random 15 % internal split):
      1. EPOCH SELECTION.  The training rows are ordered by time (`time` = day numbers).  The LAST 15 % of the rows form the internal validation block and the
         rows earlier than (first validation day - `val_gap_days`) form the internal training block; the 30-day buffer is dropped.  The feature scaler, the target
         standardisation and the balanced loss weights are fitted on the internal TRAINING block only.  The network is trained with early stopping on the masked,
         balanced validation loss (patience 30, tol 1e-4); the epoch with the lowest validation loss is the selected epoch (`epochs_selected_`).
      2. REFIT.  Scaler, target statistics and weights are re-fitted on the COMPLETE training fold, a fresh network (same seed) is trained for exactly the selected
         number of epochs without any validation data, and this network is used for prediction."""
    def __init__(self, hidden=(32, 16), alpha=1e-4, lr=1e-3, max_iter=2000, batch_size=200, validation_fraction=0.15, n_iter_no_change=30, tol=1e-4,
                 val_gap_days=30, random_state=42):
        self.hidden = hidden; self.alpha = alpha; self.lr = lr; self.max_iter = max_iter; self.batch_size = batch_size
        self.validation_fraction = validation_fraction; self.n_iter_no_change = n_iter_no_change; self.tol = tol
        self.val_gap_days = val_gap_days; self.random_state = random_state

    @staticmethod
    def _stats(Y, M):
        n = M.sum(0); assert (n > 0).all(), "an output has no available target in this block"
        mean = np.array([Y[M[:, j], j].mean() for j in range(Y.shape[1])]); std = np.array([Y[M[:, j], j].std() for j in range(Y.shape[1])])
        return mean, std, n.mean() / n

    def _train(self, Xs, Z, M, w, epochs, val=None):
        import torch, copy
        torch.set_num_threads(1); torch.manual_seed(self.random_state)
        T = lambda a: torch.tensor(a, dtype=torch.float64)
        Xt, Zt, Mt, wt = T(Xs), T(Z), T(M), T(w)
        dims = [Xs.shape[1], *self.hidden, Z.shape[1]]; layers = []
        for a_, b_ in zip(dims[:-1], dims[1:]):
            lin = torch.nn.Linear(a_, b_).double(); torch.nn.init.xavier_uniform_(lin.weight); layers.append(lin)
            if b_ != dims[-1]: layers.append(torch.nn.ReLU())
        net = torch.nn.Sequential(*layers); opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        W = [l.weight for l in net if isinstance(l, torch.nn.Linear)]
        if val is not None:
            Xv, Zv, Mv = T(val[0]), T(val[1]), T(val[2]); vloss = lambda: float((0.5 * (wt * Mv * (net(Xv) - Zv) ** 2).sum() / len(Xv)).item())
        g = torch.Generator().manual_seed(self.random_state); B = min(self.batch_size, len(Xt))
        tl, vl, best, best_ep, bad = [], [], np.inf, 1, 0
        for ep in range(1, epochs + 1):
            order = torch.randperm(len(Xt), generator=g); tot = 0.0
            for s in range(0, len(Xt), B):
                bi = order[s:s + B]; opt.zero_grad()
                loss = 0.5 * (wt * Mt[bi] * (net(Xt[bi]) - Zt[bi]) ** 2).sum() / len(bi) + 0.5 * self.alpha * sum((p ** 2).sum() for p in W) / len(bi)
                loss.backward(); opt.step(); tot += float(loss.item()) * len(bi)
            tl.append(tot / len(Xt))
            if val is not None:
                v = vloss(); vl.append(v)
                if v < best - self.tol: best, best_ep, bad = v, ep, 0
                else:
                    bad += 1
                    if bad >= self.n_iter_no_change: break
        return net, best_ep, tl, vl

    def fit(self, X, Y, mask=None, time=None):
        X = np.asarray(X, float); Y = np.asarray(Y, float); M = ~np.isnan(Y) if mask is None else np.asarray(mask, bool)
        n = len(X); t = np.arange(n, dtype=float) if time is None else np.asarray(time, float); assert len(t) == n
        order = np.argsort(t, kind="stable"); nv = max(1, int(round(self.validation_fraction * n)))
        val = order[-nv:]; inner = order[t[order] < t[val].min() - self.val_gap_days]; assert len(inner) > 20, "internal training block too small"
        # ---- 1. epoch selection: all pre-processing fitted on the internal TRAINING block only ----
        sx_mean = X[inner].mean(0); sx_std = X[inner].std(0); sx_std[sx_std == 0] = 1.0
        ym, ys, w_in = self._stats(Y[inner], M[inner])
        Zs = lambda idx: np.where(M[idx], (np.where(M[idx], Y[idx], 0.0) - ym) / ys, 0.0)
        net_sel, best_ep, tl, vl = self._train((X[inner] - sx_mean) / sx_std, Zs(inner), M[inner].astype(float), w_in, self.max_iter,
                                               val=((X[val] - sx_mean) / sx_std, Zs(val), M[val].astype(float)))
        self.epochs_selected_ = int(best_ep); self.inner_train_idx_ = inner; self.inner_val_idx_ = val
        self.sel_x_mean_, self.sel_y_mean_, self.sel_w_ = sx_mean, ym, w_in; self.selection_loss_curve_, self.val_curve_ = tl, vl
        # ---- 2. refit on the COMPLETE training fold for the selected number of epochs ----
        Xf, Zf, Mf = self._prepare(X, Y, M); Xs = self._scale_x(Xf, fit=True)
        self.net_, _, self.loss_curve_, _ = self._train(Xs, Zf, Mf, self.w_, self.epochs_selected_)
        self.n_iter_ = self.epochs_selected_
        return self

    def predict(self, X):
        import torch
        Xs = self._scale_x(np.asarray(X, float))
        with torch.no_grad(): return self._inverse(self.net_(torch.tensor(Xs, dtype=torch.float64)).numpy())


MODEL_FACTORY = {
    "LR": lambda: MaskedLinearRegression(),
    "DT": lambda: MaskedMultiOutputTree(max_depth=6, min_samples_leaf=5, random_state=42),
    "RF": lambda: MaskedRandomForest(n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=1),
    "XG": lambda: MaskedXGBoost(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, reg_lambda=1.0, random_state=42),
    "ANN": lambda: MaskedANN(hidden=(32, 16), alpha=1e-4, lr=1e-3, max_iter=2000, random_state=42),
}
