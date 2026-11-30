"""
gplib.py -- Procesos Gaussianos, GP multisalida (ICM) y Optimización Bayesiana
en numpy/scipy puro, pensado para enseñar.

Contenido
---------
- Kernels: RBF, Matérn (1/2, 3/2, 5/2), periódico.
- GP: regresión con hiperparámetros por máxima verosimilitud marginal (tipo II).
- ICMGP: GP multisalida con el Modelo de Corregionalización Intrínseca,
         K((x,i),(x',j)) = B[i,j] k(x,x'),  B = W W^T + diag(kappa).
- Adquisición (para MAXIMIZAR): EI, PI, UCB y probabilidad de factibilidad.
- Diseño de experimentos: hipercubo latino (LHS) y LHS maximin.
- Simulador (sintético) del helicóptero de papel, para ensayar la actividad.

Referencias: Rasmussen & Williams (2006); Álvarez, Rosasco & Lawrence (2012);
Garnett (2023); McKay, Beckman & Conover (1979).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm

JITTER = 1e-8


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
def _as2d(X):
    X = np.asarray(X, dtype=float)
    return X.reshape(-1, 1) if X.ndim == 1 else X


def sqdist(X1, X2, ls=1.0):
    A, B = _as2d(X1) / ls, _as2d(X2) / ls
    d2 = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
    return np.maximum(d2, 0.0)


def k_rbf(X1, X2, ls=1.0, sf=1.0):
    return sf**2 * np.exp(-0.5 * sqdist(X1, X2, ls))


def k_matern12(X1, X2, ls=1.0, sf=1.0):
    return sf**2 * np.exp(-np.sqrt(sqdist(X1, X2, ls)))


def k_matern32(X1, X2, ls=1.0, sf=1.0):
    s = np.sqrt(3 * sqdist(X1, X2, ls))
    return sf**2 * (1 + s) * np.exp(-s)


def k_matern52(X1, X2, ls=1.0, sf=1.0):
    s = np.sqrt(5 * sqdist(X1, X2, ls))
    return sf**2 * (1 + s + s**2 / 3) * np.exp(-s)


def k_periodic(X1, X2, ls=1.0, sf=1.0, period=1.0):
    d = np.abs(_as2d(X1)[:, None, 0] - _as2d(X2)[None, :, 0])
    return sf**2 * np.exp(-2 * np.sin(np.pi * d / period) ** 2 / ls**2)


KERNELS = {
    "rbf": k_rbf,
    "matern12": k_matern12,
    "matern32": k_matern32,
    "matern52": k_matern52,
}


def sample_mvn(mean, cov, n, rng):
    L = np.linalg.cholesky(cov + 1e-8 * np.eye(len(mean)))
    return mean[:, None] + L @ rng.standard_normal((len(mean), n))


# ---------------------------------------------------------------------------
# GP de una salida
# ---------------------------------------------------------------------------
class GP:
    """Regresión con GP (Algoritmo 2.1 de Rasmussen & Williams).

    Parámetros en escala log: theta = log[ls_1..ls_D, sf, sn].
    Con normalize=True se estandariza y (media 0, desviación 1).
    """

    def __init__(self, kernel="matern52", ls=1.0, sf=1.0, sn=0.1,
                 normalize=True, ls_bounds=(0.03, 10.0), sf_bounds=(0.1, 10.0),
                 sn_bounds=(1e-3, 1.0)):
        self.kfun = KERNELS[kernel] if isinstance(kernel, str) else kernel
        self.ls, self.sf, self.sn = np.atleast_1d(ls).astype(float), float(sf), float(sn)
        self.normalize = normalize
        self.bounds = (ls_bounds, sf_bounds, sn_bounds)
        self.X = None
        self.ym, self.ys = 0.0, 1.0

    # -- verosimilitud marginal ------------------------------------------
    def _unpack(self, theta, D):
        e = np.exp(theta)
        return e[:D], e[D], e[D + 1]

    def neg_lml(self, theta, X, y):
        D = X.shape[1]
        ls, sf, sn = self._unpack(theta, D)
        K = self.kfun(X, X, ls, sf) + (sn**2 + JITTER) * np.eye(len(y))
        try:
            c = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        alpha = cho_solve(c, y)
        return 0.5 * y @ alpha + np.log(np.diag(c[0])).sum() + 0.5 * len(y) * np.log(2 * np.pi)

    # -- ajuste ------------------------------------------------------------
    def fit(self, X, y, optimize=True, restarts=6, rng=None):
        X, y = _as2d(X), np.asarray(y, float).ravel()
        self.X, self.y_raw = X, y
        if self.normalize and len(y) > 1:
            self.ym, self.ys = y.mean(), (y.std() if y.std() > 0 else 1.0)
        else:
            self.ym, self.ys = 0.0, 1.0
        self.y = (y - self.ym) / self.ys
        D = X.shape[1]
        if self.ls.size != D:
            self.ls = np.full(D, self.ls[0])
        if optimize and len(y) >= 2:
            rng = np.random.default_rng(0) if rng is None else rng
            (l0, l1), (s0, s1), (n0, n1) = self.bounds
            bnds = [(np.log(l0), np.log(l1))] * D + [(np.log(s0), np.log(s1)), (np.log(n0), np.log(n1))]
            starts = [np.log(np.r_[self.ls, self.sf, self.sn])]
            for _ in range(restarts):
                starts.append(np.array([rng.uniform(a, b) for a, b in bnds]))
            best = None
            for t0 in starts:
                t0 = np.clip(t0, [b[0] for b in bnds], [b[1] for b in bnds])
                r = minimize(self.neg_lml, t0, args=(X, self.y), method="L-BFGS-B", bounds=bnds)
                if best is None or r.fun < best.fun:
                    best = r
            self.ls, self.sf, self.sn = self._unpack(best.x, D)
        self._factor()
        return self

    def _factor(self):
        K = self.kfun(self.X, self.X, self.ls, self.sf) + (self.sn**2 + JITTER) * np.eye(len(self.y))
        self.L = cho_factor(K, lower=True)
        self.alpha = cho_solve(self.L, self.y)

    def lml(self):
        D = self.X.shape[1]
        return -self.neg_lml(np.log(np.r_[self.ls, self.sf, self.sn]), self.X, self.y)

    # -- predicción --------------------------------------------------------
    def predict(self, Xs, full_cov=False, noise=False):
        Xs = _as2d(Xs)
        if self.X is None:  # prior
            mu = np.zeros(len(Xs))
            cov = self.kfun(Xs, Xs, self.ls, self.sf)
        else:
            Ks = self.kfun(self.X, Xs, self.ls, self.sf)
            mu = Ks.T @ self.alpha
            v = cho_solve(self.L, Ks)
            if full_cov:
                cov = self.kfun(Xs, Xs, self.ls, self.sf) - Ks.T @ v
            else:
                var = self.sf**2 - np.einsum("ij,ij->j", Ks, v)
        if self.X is None and not full_cov:
            var = np.diag(cov).copy()
        mu = mu * self.ys + self.ym
        if full_cov:
            cov = cov * self.ys**2
            if noise:
                cov += (self.sn * self.ys) ** 2 * np.eye(len(Xs))
            return mu, cov
        var = np.maximum(var, 1e-12) * self.ys**2
        if noise:
            var = var + (self.sn * self.ys) ** 2
        return mu, var

    def sample(self, Xs, n, rng):
        mu, cov = self.predict(Xs, full_cov=True)
        return sample_mvn(mu, cov, n, rng)

    def fantasize(self, x, yval):
        """Añade una observación ficticia SIN re-optimizar hiperparámetros
        (Kriging Believer, para proponer lotes)."""
        g = GP(self.kfun, self.ls, self.sf, self.sn, self.normalize, *self.bounds)
        g.X = np.vstack([self.X, _as2d(x)])
        g.y_raw = np.r_[self.y_raw, yval]
        g.ym, g.ys = self.ym, self.ys
        g.y = (g.y_raw - g.ym) / g.ys
        g._factor()
        return g


# ---------------------------------------------------------------------------
# GP multisalida: Modelo de Corregionalización Intrínseca (ICM)
# ---------------------------------------------------------------------------
class ICMGP:
    """f_i(x) = sum_q W[i,q] u_q(x) + v_i(x)  ==>  cov = B[i,j] k(x,x'),
    B = W W^T + diag(kappa). Admite datos heterotópicos (cada salida
    observada en puntos distintos). Cada salida se estandariza por separado.
    """

    def __init__(self, n_tasks, rank=1, kernel="matern52", ls_bounds=(0.03, 10.0),
                 sn_bounds=(1e-3, 1.0), scale="task"):
        # scale="task": cada salida se divide por su desviación (unidades distintas,
        #               p. ej. segundos y centímetros). scale="pooled": una sola escala
        #               (útil si una salida solo se observó en una región "plana").
        self.T, self.R = n_tasks, rank
        self.scale = scale
        self.kfun = KERNELS[kernel] if isinstance(kernel, str) else kernel
        self.ls_bounds, self.sn_bounds = ls_bounds, sn_bounds

    def _unpack(self, th, D):
        T, R = self.T, self.R
        i = 0
        ls = np.exp(th[i:i + D]); i += D
        W = th[i:i + T * R].reshape(T, R); i += T * R
        kappa = np.exp(th[i:i + T]); i += T
        sn = np.exp(th[i:i + T]); i += T
        mu = th[i:i + T]                 # media constante de cada salida (aprendida)
        return ls, W, kappa, sn, mu

    @staticmethod
    def B_from(W, kappa):
        return W @ W.T + np.diag(kappa)

    def _Kfull(self, ls, W, kappa, sn, X, t):
        B = self.B_from(W, kappa)
        return B[np.ix_(t, t)] * self.kfun(X, X, ls, 1.0) + np.diag(sn[t] ** 2 + JITTER)

    def neg_lml(self, th, X, t, y):
        ls, W, kappa, sn, mu = self._unpack(th, X.shape[1])
        K = self._Kfull(ls, W, kappa, sn, X, t)
        try:
            c = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        r = y - mu[t]
        a = cho_solve(c, r)
        return 0.5 * r @ a + np.log(np.diag(c[0])).sum()

    def fit(self, X, t, y, restarts=8, rng=None):
        X, t, y = _as2d(X), np.asarray(t, int), np.asarray(y, float)
        self.ym = np.array([y[t == i].mean() for i in range(self.T)])
        if self.scale == "pooled":
            self.ys = np.full(self.T, (y - self.ym[t]).std() or 1.0)
        else:
            self.ys = np.array([y[t == i].std() if (t == i).sum() > 1 and y[t == i].std() > 0 else 1.0
                                for i in range(self.T)])
        yn = (y - self.ym[t]) / self.ys[t]
        D, T, R = X.shape[1], self.T, self.R
        rng = np.random.default_rng(0) if rng is None else rng
        lb, ub = np.log(self.ls_bounds)
        nb = np.log(self.sn_bounds)
        bnds = [(lb, ub)] * D + [(-3, 3)] * (T * R) + [(np.log(1e-4), np.log(5.0))] * T + [tuple(nb)] * T + [(-4, 4)] * T
        best = None
        for _ in range(restarts):
            th0 = np.r_[rng.uniform(np.log(0.2), np.log(2.0), D),
                        rng.normal(0, 1, T * R),
                        np.log(rng.uniform(0.01, 0.3, T)),
                        np.log(rng.uniform(0.01, 0.3, T)),
                        np.zeros(T)]
            r = minimize(self.neg_lml, th0, args=(X, t, yn), method="L-BFGS-B", bounds=bnds)
            if best is None or r.fun < best.fun:
                best = r
        self.ls, self.W, self.kappa, self.sn, self.mu = self._unpack(best.x, D)
        self.B = self.B_from(self.W, self.kappa)
        self.X, self.t, self.yn = X, t, yn
        K = self._Kfull(self.ls, self.W, self.kappa, self.sn, X, t)
        self.L = cho_factor(K, lower=True)
        self.alpha = cho_solve(self.L, yn - self.mu[t])
        return self

    def predict(self, Xs, task):
        Xs = _as2d(Xs)
        Ks = self.B[task, self.t][:, None] * self.kfun(self.X, Xs, self.ls, 1.0)
        mu = self.mu[task] + Ks.T @ self.alpha
        v = cho_solve(self.L, Ks)
        var = self.B[task, task] - np.einsum("ij,ij->j", Ks, v)
        return mu * self.ys[task] + self.ym[task], np.maximum(var, 1e-12) * self.ys[task] ** 2

    def correlation(self):
        d = np.sqrt(np.diag(self.B))
        return self.B / np.outer(d, d)


# ---------------------------------------------------------------------------
# Funciones de adquisición (MAXIMIZACIÓN)
# ---------------------------------------------------------------------------
def expected_improvement(mu, sd, best, xi=0.01):
    sd = np.maximum(sd, 1e-12)
    imp = mu - best - xi
    z = imp / sd
    return imp * norm.cdf(z) + sd * norm.pdf(z)


def probability_improvement(mu, sd, best, xi=0.01):
    return norm.cdf((mu - best - xi) / np.maximum(sd, 1e-12))


def ucb(mu, sd, beta=2.0):
    return mu + beta * sd


def prob_feasible(mu_c, sd_c, threshold):
    """P[c(x) <= threshold] bajo el posterior Gaussiano de c."""
    return norm.cdf((threshold - mu_c) / np.maximum(sd_c, 1e-12))


# ---------------------------------------------------------------------------
# Diseño de experimentos
# ---------------------------------------------------------------------------
def lhs(n, d, rng):
    """Hipercubo latino en [0,1]^d: en cada eje, exactamente un punto por estrato."""
    perms = np.array([rng.permutation(n) for _ in range(d)]).T
    return (perms + rng.random((n, d))) / n


def min_dist(P):
    D = np.sqrt(sqdist(P, P)) + np.eye(len(P)) * 1e9
    return D.min()


def maximin_lhs(n, d, rng, iters=3000):
    """LHS maximin: de muchos LHS aleatorios, el de mayor distancia mínima."""
    best, best_d = None, -1
    for _ in range(iters):
        P = lhs(n, d, rng)
        m = min_dist(P)
        if m > best_d:
            best, best_d = P, m
    return best


# ---------------------------------------------------------------------------
# Simulador sintético del helicóptero de papel (para ensayar, NO es física exacta)
# ---------------------------------------------------------------------------
def helicoptero_sim(a, b, c, rng=None, H=2.5, ruido=True):
    """Tiempo de vuelo (s) y deriva (cm) de un helicóptero de papel.

    a: largo del rotor (cm)   b: ancho del rotor (cm)   c: largo del cuerpo (cm)
    Modelo: velocidad terminal de autorrotación v = sqrt(2 m g / (rho Cd A)),
    con A = pi a^2 (disco del rotor), un coeficiente Cd que cae si el rotor es
    muy esbelto o muy chato (relación a/b) y si el cuerpo es corto frente al
    rotor (inestabilidad). La deriva crece con la inestabilidad.
    """
    a, b, c = (np.asarray(v, float) for v in (a, b, c))
    rho_p = 0.0075                                  # g/cm^2 (papel de 75 g/m^2)
    m = rho_p * 2 * b * (a + 1.5 + c) + 0.45        # g (papel + clip)
    ar = a / b
    eta = np.exp(-0.5 * ((ar - 2.3) / 1.0) ** 2)    # eficiencia aerodinámica del rotor
    stab = 1 / (1 + np.exp(-(c / a - 0.55) * 10))   # estabilidad (cuerpo vs rotor)
    flex = 1 / (1 + np.exp((a - 11.0) * 1.2))       # rotores muy largos se doblan
    Cd = 0.25 + 1.05 * eta * stab * flex
    A = np.pi * (a / 100) ** 2
    v = np.sqrt(2 * (m / 1000) * 9.81 / (1.2 * Cd * A))
    t = H / v + 0.25                                # + transitorio de arranque
    deriva = 8 + 60 * (1 - stab) + 5 * np.abs(ar - 2.3) + 25 * (1 - flex) + 4.0 * (a - 5)
    if ruido:
        rng = np.random.default_rng() if rng is None else rng
        t = t + rng.normal(0, 0.06, np.shape(t))
        deriva = np.maximum(deriva + rng.normal(0, 6, np.shape(deriva)), 0)
    return t, deriva
