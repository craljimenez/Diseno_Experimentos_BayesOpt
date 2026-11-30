"""
make_figures.py -- Genera TODAS las figuras (y los cuadros de cada animación
por overlays) de la presentación en ../slides/fig/gen/.

    python3 make_figures.py            # todas
    python3 make_figures.py bo lhs     # solo algunas (ver FIGS al final)

Paleta: Manual de identidad institucional UdeA v.8.
"""
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, Ellipse
from matplotlib.gridspec import GridSpec

from gplib import (GP, ICMGP, k_rbf, k_matern12, k_matern32, k_periodic, sample_mvn,
                   expected_improvement, probability_improvement, ucb, prob_feasible,
                   lhs, maximin_lhs, min_dist, helicoptero_sim)

OUT = Path(__file__).resolve().parent.parent / "slides" / "fig" / "gen"
OUT.mkdir(parents=True, exist_ok=True)

# --- Paleta institucional ---------------------------------------------------
G, GM, GL, LIME = "#026937", "#35944B", "#43B649", "#8DC63F"
TEAL, TM, TD = "#3EBDAC", "#069A7E", "#0E7774"
RED, ORANGE, PURPLE, INK, GRAY = "#EF434D", "#F9A12C", "#532D87", "#16241D", "#9AA59F"
SAMPLE_COLS = [TM, PURPLE, ORANGE, GL, RED, TD]

mpl.rcParams.update({
    "font.family": ["Lato", "DejaVu Sans"], "font.size": 8.5,
    "mathtext.fontset": "stixsans",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#5b6b63", "axes.labelcolor": INK, "axes.linewidth": 0.7,
    "xtick.color": "#5b6b63", "ytick.color": "#5b6b63",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "legend.frameon": False, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "savefig.transparent": True,
})
W = 5.9  # ancho estándar (pulgadas) ~ ancho de texto en beamer 16:9


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def band(ax, x, mu, sd, color=TEAL, alpha=0.25, label=r"$\mu \pm 2\sigma$"):
    ax.fill_between(x, mu - 2 * sd, mu + 2 * sd, color=color, alpha=alpha, lw=0, label=label)


# Función 1D de demostración ("el tiempo de vuelo como función de una perilla")
def f1d(x):
    return 0.9 * np.sin(1.7 * x) + 0.55 * np.sin(4.3 * x + 0.5) + 0.12 * x


XG = np.linspace(0, 5, 400)


# ===========================================================================
# 1. Diseño de experimentos
# ===========================================================================
def fig_lhs_build():
    """Construcción paso a paso de un LHS de n=6 en 2D (7 cuadros)."""
    rng = np.random.default_rng(4)
    n = 6
    P = lhs(n, 2, rng)
    for k in range(n + 1):
        fig, ax = plt.subplots(figsize=(2.75, 2.75))
        for i in range(n + 1):
            ax.axhline(i / n, color=GRAY, lw=0.5)
            ax.axvline(i / n, color=GRAY, lw=0.5)
        for j in range(k):
            cx, cy = np.floor(P[j] * n) / n
            ax.add_patch(Rectangle((cx, 0), 1 / n, 1, color=TEAL, alpha=0.13, lw=0))
            ax.add_patch(Rectangle((0, cy), 1, 1 / n, color=TEAL, alpha=0.13, lw=0))
        for j in range(k):
            last = j == k - 1
            ax.plot(*P[j], "o", ms=7 if last else 6, color=RED if last else G, mec="white", mew=0.8, zorder=5, clip_on=False)
            ax.plot([P[j, 0]] * 2, [-0.06, -0.015], color=G, lw=1.6, clip_on=False)
            ax.plot([-0.06, -0.015], [P[j, 1]] * 2, color=G, lw=1.6, clip_on=False)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xticks(np.arange(n + 1) / n); ax.set_yticks(np.arange(n + 1) / n)
        ax.set_xticklabels([]); ax.set_yticklabels([])
        ax.set_xlabel(r"$x_1$ (largo del aspa)"); ax.set_ylabel(r"$x_2$ (largo del cuerpo)")
        ax.set_title(f"{k} de {n} puntos" if k else "Dividir cada eje en n = 6 franjas", fontsize=8.5)
        save(fig, f"lhs_build_{k}")


def fig_lhs_formula():
    """El LHS de la animación (n=6) con franjas numeradas 0..5 y puntos numerados por helicóptero."""
    rng = np.random.default_rng(4)
    n = 6
    P = lhs(n, 2, rng)
    fig, ax = plt.subplots(figsize=(2.6, 2.6))
    for i in range(n + 1):
        ax.axhline(i / n, color=GRAY, lw=0.5)
        ax.axvline(i / n, color=GRAY, lw=0.5)
    F = np.floor(P * n)
    ax.add_patch(Rectangle((F[0, 0] / n, 0), 1 / n, 1, color=ORANGE, alpha=0.15, lw=0))
    ax.add_patch(Rectangle((0, F[0, 1] / n), 1, 1 / n, color=ORANGE, alpha=0.15, lw=0))
    for k, (x, y) in enumerate(P):
        ax.plot(x, y, "o", ms=6.5, color=RED if k == 0 else G, mec="white", mew=0.8, zorder=5, clip_on=False)
        ax.annotate(str(k + 1), (x, y), xytext=(3.5, 3.5), textcoords="offset points", fontsize=7.5,
                    weight="bold", color=RED if k == 0 else INK)
    c = (np.arange(n) + 0.5) / n
    ax.set_xticks(c); ax.set_yticks(c)
    ax.set_xticklabels(range(n), fontsize=7); ax.set_yticklabels(range(n), fontsize=7)
    ax.tick_params(length=0)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel(r"franja de $a$:  $\pi_a(i)$"); ax.set_ylabel(r"franja de $c$:  $\pi_c(i)$")
    save(fig, "lhs_formula")


def fig_doe_compare():
    rng = np.random.default_rng(11)
    n = 9
    g = (np.arange(3) + 0.5) / 3
    grid = np.array([[a, b] for a in g for b in g])
    rnd = rng.random((n, 2))
    lh = lhs(n, 2, np.random.default_rng(3))
    mm = maximin_lhs(n, 2, np.random.default_rng(5), iters=4000)
    designs = [("Rejilla 3×3", grid), ("Aleatorio", rnd), ("Hipercubo latino", lh), ("LHS maximin", mm)]
    fig, axs = plt.subplots(1, 4, figsize=(W, 1.75))
    for ax, (name, P) in zip(axs, designs):
        # d_min: segmento rojo entre los dos puntos más cercanos
        Dm = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1) + np.eye(len(P)) * 9
        i, k = np.unravel_index(np.argmin(Dm), Dm.shape)
        ax.plot(P[[i, k], 0], P[[i, k], 1], color=RED, lw=1.8, zorder=3, solid_capstyle="round")
        ax.plot(P[:, 0], P[:, 1], "o", color=G, ms=4.5, mec="white", mew=0.6, zorder=4)
        ax.plot(P[[i, k], 0], P[[i, k], 1], "o", color=RED, ms=4.5, mec="white", mew=0.6, zorder=5)
        for v in P[:, 0]:
            ax.plot([v, v], [-0.09, -0.03], color=TM, lw=1.3, clip_on=False)
        for v in P[:, 1]:
            ax.plot([-0.09, -0.03], [v, v], color=TM, lw=1.3, clip_on=False)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ("top", "right"):
            ax.spines[s].set_visible(True)
        nd = len(np.unique(np.round(P[:, 0], 6)))
        ax.set_title(name, fontsize=8)
        ax.text(0.5, -0.24, f"{nd} niveles por eje", transform=ax.transAxes, ha="center", fontsize=6.8, color=INK)
        ax.text(0.5, -0.40, f"$d_{{min}}$ = {min_dist(P):.2f}", transform=ax.transAxes, ha="center",
                fontsize=6.8, color=RED, weight="bold")
    save(fig, "doe_compare")


def fig_doe_projection():
    """Si solo x1 importa (dispersión de efectos), la rejilla 'desperdicia' puntos."""
    g = (np.arange(3) + 0.5) / 3
    grid = np.array([[a, b] for a in g for b in g])
    lh = maximin_lhs(9, 2, np.random.default_rng(5), iters=4000)
    h = lambda x: np.sin(7 * x) * np.exp(-x) + 0.6 * x
    xs = np.linspace(0, 1, 300)
    fig, axs = plt.subplots(1, 2, figsize=(W * 0.72, 1.5), sharey=True)
    for ax, (name, P) in zip(axs, [("Rejilla: 3 valores distintos de $x_1$", grid),
                                   ("LHS: 9 valores distintos de $x_1$", lh)]):
        ax.plot(xs, h(xs), color=GRAY, lw=1, ls="--")
        ax.plot(P[:, 0], h(P[:, 0]), "o", color=G, ms=4.5, mec="white", mew=0.6)
        ax.set_title(name, fontsize=7.8)
        ax.set_xlabel("$x_1$"); ax.set_xticks([0, 1])
    axs[0].set_ylabel("respuesta")
    save(fig, "doe_projection")


# ===========================================================================
# 2. Gaussiana multivariada y condicionamiento
# ===========================================================================
def fig_mvn_cond():
    rho = 0.8
    S = np.array([[1, rho], [rho, 1]])
    rng = np.random.default_rng(2)
    Z = sample_mvn(np.zeros(2), S, 250, rng)
    a = 1.2
    mu_c, sd_c = rho * a, np.sqrt(1 - rho**2)
    t = np.linspace(-3.5, 3.5, 400)
    pdf = lambda x, m, s: np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    for k in range(3):
        fig = plt.figure(figsize=(W * 0.82, 2.35))
        gs = GridSpec(1, 2, width_ratios=[1, 0.55], wspace=0.08)
        ax = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1], sharey=ax)
        ax.plot(Z[0], Z[1], ".", color=TM, ms=2.5, alpha=0.45)
        vals, vecs = np.linalg.eigh(S)
        ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        for c in (1, 2):
            ax.add_patch(Ellipse((0, 0), 2 * c * np.sqrt(vals[1]), 2 * c * np.sqrt(vals[0]), angle=ang,
                                 fill=False, color=G, lw=1.1))
        ax.set_xlim(-3.3, 3.3); ax.set_ylim(-3.3, 3.3); ax.set_aspect("equal")
        ax.set_xlabel("$f_1 = f(x_1)$"); ax.set_ylabel("$f_2 = f(x_2)$")
        ax.set_title(r"Conjunta $p(f_1,f_2)$,  $\rho = 0.8$")
        ax2.plot(pdf(t, 0, 1), t, color=GRAY, lw=1.3, label="marginal $p(f_2)$")
        if k >= 1:
            ax.axvline(a, color=RED, lw=1.4)
            ax.text(a + 0.1, -3.0, f"observamos\n$f_1 = {a}$", color=RED, fontsize=7.5)
        if k >= 2:
            yy = np.linspace(mu_c - 2.5 * sd_c, mu_c + 2.5 * sd_c, 100)
            ax.plot(np.full_like(yy, a), yy, color=RED, lw=4, alpha=0.35, solid_capstyle="round")
            ax2.fill_betweenx(t, 0, pdf(t, mu_c, sd_c), color=RED, alpha=0.18, lw=0)
            ax2.plot(pdf(t, mu_c, sd_c), t, color=RED, lw=1.5, label=r"condicional $p(f_2\mid f_1)$")
            ax2.axhline(mu_c, color=RED, lw=0.6, ls=":")
        ax2.legend(loc="lower right", fontsize=6.5)
        ax2.set_xlabel("densidad"); ax2.set_xticks([])
        plt.setp(ax2.get_yticklabels(), visible=False)
        save(fig, f"mvn_cond_{k}")


def fig_vec2func():
    """De vectores a funciones: muestras de N(0,K) graficadas contra el índice."""
    rng = np.random.default_rng(7)
    for k, d in enumerate([2, 5, 20, 200]):
        x = np.linspace(0, 1, d)
        K = k_rbf(x, x, ls=0.2)
        F = sample_mvn(np.zeros(d), K, 4, rng)
        fig = plt.figure(figsize=(W * 0.92, 2.05))
        gs = GridSpec(1, 2, width_ratios=[0.6, 1.4], wspace=0.25)
        ax0 = fig.add_subplot(gs[0]); ax1 = fig.add_subplot(gs[1])
        ax0.imshow(K, cmap="Greens", vmin=0, vmax=1, extent=[0, 1, 1, 0])
        ax0.set_title(f"$K$  ({d}×{d})"); ax0.set_xticks([]); ax0.set_yticks([])
        for j in range(4):
            ax1.plot(x, F[:, j], "-", color=SAMPLE_COLS[j], lw=1.2 if d > 20 else 0.8,
                     marker="o" if d <= 20 else None, ms=4 if d <= 5 else 2.5, alpha=0.95)
        ax1.set_ylim(-2.8, 2.8); ax1.set_xlim(-0.03, 1.03)
        ax1.set_xlabel("posición del índice  $x_i$"); ax1.set_ylabel("$f_i$")
        ax1.set_title(f"4 muestras de un vector Gaussiano de dimensión {d}")
        save(fig, f"vec2func_{k}")


def fig_kernels():
    rng = np.random.default_rng(3)
    x = np.linspace(-3, 3, 300)
    ks = [("RBF", lambda a, b: k_rbf(a, b, 0.8)),
          ("Matérn 3/2", lambda a, b: k_matern32(a, b, 0.8)),
          ("Matérn 1/2", lambda a, b: k_matern12(a, b, 0.8)),
          ("Periódico", lambda a, b: k_periodic(a, b, 1.0, 1.0, 2.0))]
    fig, axs = plt.subplots(2, 4, figsize=(W, 2.6), gridspec_kw={"height_ratios": [0.7, 1]})
    for j, (name, kf) in enumerate(ks):
        axs[0, j].plot(x, kf(x, np.zeros(1))[:, 0], color=G, lw=1.6)
        axs[0, j].set_title(name); axs[0, j].set_ylim(-0.05, 1.1); axs[0, j].set_xticks([-3, 0, 3])
        axs[0, j].set_xlabel("$x - x'$", labelpad=1)
        F = sample_mvn(np.zeros(len(x)), kf(x, x), 3, rng)
        for i in range(3):
            axs[1, j].plot(x, F[:, i], color=SAMPLE_COLS[i], lw=1)
        axs[1, j].set_ylim(-3, 3); axs[1, j].set_xticks([-3, 0, 3])
    axs[0, 0].set_ylabel("$k(x,x')$"); axs[1, 0].set_ylabel("muestras $f(x)$")
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    save(fig, "kernels")


# ===========================================================================
# 3. Posterior del GP, paso a paso
# ===========================================================================
def fig_posterior():
    rng = np.random.default_rng(10)
    Xall = np.array([2.3, 0.6, 4.1, 3.2, 1.4, 4.7, 0.1, 2.8])
    yall = f1d(Xall) + 0.03 * rng.standard_normal(len(Xall))
    for k, n in enumerate([0, 1, 2, 3, 5, 8]):
        gp = GP("rbf", ls=0.55, sf=1.0, sn=0.03, normalize=False)
        if n:
            gp.fit(Xall[:n], yall[:n], optimize=False)
        mu, var = gp.predict(XG)
        sd = np.sqrt(var)
        S = gp.sample(XG, 3, np.random.default_rng(1))
        fig, ax = plt.subplots(figsize=(W, 2.15))
        ax.plot(XG, f1d(XG), color=GRAY, lw=1, ls="--", label="función real (desconocida)")
        band(ax, XG, mu, sd)
        for i in range(3):
            ax.plot(XG, S[:, i], color=SAMPLE_COLS[i + 1], lw=0.7, alpha=0.8)
        ax.plot(XG, mu, color=G, lw=1.8, label=r"media $\mu(x)$")
        if n:
            ax.plot(Xall[:n], yall[:n], "o", color=INK, ms=5, mec="white", mew=0.8, zorder=6, label="observaciones")
            ax.plot(Xall[n - 1], yall[n - 1], "o", color=RED, ms=6.5, mec="white", mew=0.8, zorder=7)
        ax.set_ylim(-3.1, 3.1); ax.set_xlim(0, 5)
        ax.set_xlabel("$x$"); ax.set_ylabel("$f(x)$")
        ax.set_title("Prior: sin datos" if n == 0 else f"Posterior con n = {n} observaciones", loc="left")
        ax.legend(loc="upper left", ncol=4, bbox_to_anchor=(0, 1.0), fontsize=6.8)
        save(fig, f"posterior_{k}")


def fig_lengthscale():
    rng = np.random.default_rng(4)
    X = np.sort(rng.uniform(0, 5, 14))
    y = f1d(X) + 0.12 * rng.standard_normal(14)
    gml = GP("rbf", ls=1.0, sf=1.0, sn=0.1, normalize=False).fit(X, y)
    cfgs = [("ℓ = 0.12: sobreajuste", 0.12, gml.sf, 0.02),
            (f"ℓ = {gml.ls[0]:.2f}: máx. verosimilitud", gml.ls[0], gml.sf, gml.sn),
            ("ℓ = 3: subajuste", 3.0, gml.sf, 0.3)]
    fig, axs = plt.subplots(1, 4, figsize=(W, 1.7), gridspec_kw={"width_ratios": [1, 1, 1, 0.9]})
    for ax, (name, l, sf, sn) in zip(axs[:3], cfgs):
        g = GP("rbf", ls=l, sf=sf, sn=sn, normalize=False).fit(X, y, optimize=False)
        mu, var = g.predict(XG)
        band(ax, XG, mu, np.sqrt(var))
        ax.plot(XG, mu, color=G, lw=1.4)
        ax.plot(X, y, "o", color=INK, ms=3, mec="white", mew=0.5)
        ax.set_title(name, fontsize=7.3); ax.set_ylim(-3, 3); ax.set_xticks([0, 5])
    ells = np.logspace(-1.2, 0.7, 80)
    lml = [GP("rbf", ls=l, sf=gml.sf, sn=gml.sn, normalize=False).fit(X, y, optimize=False).lml() for l in ells]
    axs[3].plot(ells, lml, color=G, lw=1.5)
    axs[3].axvline(gml.ls[0], color=RED, lw=1, ls=":")
    axs[3].set_xscale("log"); axs[3].set_xlabel("ℓ"); axs[3].set_ylim(np.max(lml) - 25, np.max(lml) + 3)
    axs[3].set_title(r"$\log p(\mathbf{y}\mid X, \ell)$", fontsize=7.5)
    fig.tight_layout(w_pad=0.5)
    save(fig, "lengthscale")


# ===========================================================================
# 4. GP multisalida
# ===========================================================================
def fig_lmc_latent():
    rng = np.random.default_rng(21)
    x = np.linspace(0, 5, 300)
    u1 = sample_mvn(np.zeros(300), k_rbf(x, x, 1.2), 1, rng)[:, 0]
    u2 = sample_mvn(np.zeros(300), k_rbf(x, x, 0.25), 1, rng)[:, 0]
    A = np.array([[1.0, 0.25], [0.8, -0.55], [-0.6, 0.15]])
    F = np.c_[u1, u2] @ A.T
    for k in range(2):
        fig, axs = plt.subplots(1, 2, figsize=(W, 1.8), sharey=True)
        axs[0].plot(x, u1, color=PURPLE, lw=1.6, label=r"$u_1$ (lenta, $\ell=1.2$)")
        axs[0].plot(x, u2, color=ORANGE, lw=1.2, label=r"$u_2$ (rápida, $\ell=0.25$)")
        axs[0].set_title("Funciones latentes independientes", loc="left")
        axs[0].legend(loc="lower left", fontsize=6.5, ncol=2)
        if k:
            names = [r"$f_1 = 1.0\,u_1 + 0.25\,u_2$", r"$f_2 = 0.8\,u_1 - 0.55\,u_2$", r"$f_3 = -0.6\,u_1 + 0.15\,u_2$"]
            for i, c in enumerate([G, TM, RED]):
                axs[1].plot(x, F[:, i], color=c, lw=1.4, label=names[i])
            axs[1].legend(loc="lower left", fontsize=6.3)
        else:
            axs[1].axis("off")
        axs[1].set_title("Salidas = combinaciones lineales" if k else "", loc="left")
        axs[0].set_ylim(-3.6, 2.6)
        save(fig, f"lmc_latent_{k}")


def fig_icm_cov():
    x = np.linspace(0, 5, 40)
    K = k_rbf(x, x, 0.8)
    B = np.array([[1.0, 0.8], [0.8, 1.0]])
    big = np.kron(B, K)
    fig, axs = plt.subplots(1, 3, figsize=(W * 0.85, 1.65), gridspec_kw={"width_ratios": [0.55, 1, 1.6]})
    axs[0].imshow(B, cmap="Greens", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(B):
        axs[0].text(j, i, f"{v:.1f}", ha="center", va="center", color="white" if v > 0.6 else INK, fontsize=8)
    axs[0].set_title(r"$\mathbf{B}$ (salidas)")
    axs[1].imshow(K, cmap="Greens", vmin=0, vmax=1); axs[1].set_title(r"$k(\mathbf{x},\mathbf{x}')$ (entradas)")
    axs[2].imshow(big, cmap="Greens", vmin=0, vmax=1); axs[2].set_title(r"$\mathbf{B}\otimes\mathbf{K}$ (conjunta)")
    axs[2].axhline(39.5, color="white", lw=1.2); axs[2].axvline(39.5, color="white", lw=1.2)
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
    fig.text(0.255, 0.45, r"$\otimes$", fontsize=16, ha="center", color=INK)
    fig.text(0.535, 0.45, "=", fontsize=16, ha="center", color=INK)
    save(fig, "icm_cov")


def fig_mogp():
    """Datos heterotópicos: la salida 2 no tiene datos en la zona derecha."""
    rng = np.random.default_rng(8)
    fa = lambda x: np.sin(1.3 * x) + 0.3 * np.cos(3.1 * x)
    fb = lambda x: 1.1 * fa(x) + 0.1 * np.sin(0.7 * x) + 0.4
    x1 = np.sort(rng.uniform(0, 5, 16))
    x2 = np.sort(rng.uniform(0, 2.4, 7))
    y1 = fa(x1) + 0.05 * rng.standard_normal(16)
    y2 = fb(x2) + 0.05 * rng.standard_normal(7)
    ind = [GP("rbf", ls=1.0).fit(x1, y1), GP("rbf", ls=1.0).fit(x2, y2)]
    icm = ICMGP(2, rank=1, kernel="rbf", scale="pooled").fit(np.r_[x1, x2], np.r_[np.zeros(16, int), np.ones(7, int)], np.r_[y1, y2])
    rho = icm.correlation()[0, 1]
    for k in range(3):
        fig, axs = plt.subplots(2, 1, figsize=(W, 2.6), sharex=True)
        for i, (ax, xs, ys, f, lab) in enumerate(zip(axs, [x1, x2], [y1, y2], [fa, fb],
                                                     ["Salida 1: tiempo de vuelo", "Salida 2: deriva"])):
            ax.plot(XG, f(XG), color=GRAY, lw=1, ls="--")
            if k == 1:
                mu, var = ind[i].predict(XG)
            elif k == 2:
                mu, var = icm.predict(XG, i)
            if k:
                band(ax, XG, mu, np.sqrt(var), color=TEAL if k == 1 else LIME, alpha=0.3)
                ax.plot(XG, mu, color=G, lw=1.6)
            ax.plot(xs, ys, "o", color=INK, ms=3.8, mec="white", mew=0.6, zorder=5)
            ax.set_ylabel(lab.split(": ")[1], fontsize=7.5); ax.set_ylim(-2.4, 2.6)
            if i == 1:
                ax.axvspan(2.4, 5, color=ORANGE, alpha=0.08, lw=0)
                ax.text(3.7, 2.0, "sin datos de la salida 2", color=ORANGE, ha="center", fontsize=7)
        title = ["Datos: la salida 2 solo se midió para x < 2.4",
                 "GPs independientes: la salida 2 vuelve al prior donde no hay datos",
                 f"GP multisalida (ICM): la salida 1 «informa» a la salida 2  (ρ estimado = {rho:.2f})"][k]
        axs[0].set_title(title, loc="left", fontsize=8.2)
        axs[1].set_xlabel("$x$"); axs[1].set_xlim(0, 5)
        save(fig, f"mogp_{k}")


# ===========================================================================
# 5. Optimización Bayesiana
# ===========================================================================
def _bo_gp(X, y):
    return GP("rbf", ls=0.55, sf=1.0, sn=0.02, normalize=False).fit(X, y, optimize=False)


def fig_bo_iters(n_iter=8):
    rng = np.random.default_rng(0)
    X = np.array([0.4, 2.1, 3.3])          # 3 puntos iniciales (LHS en 1D)
    y = f1d(X) + 0.01 * rng.standard_normal(3)
    for k in range(n_iter + 1):
        gp = _bo_gp(X, y)
        mu, var = gp.predict(XG); sd = np.sqrt(var)
        ei = expected_improvement(mu, sd, y.max())
        xn = XG[ei.argmax()]
        fig = plt.figure(figsize=(W, 2.75))
        gs = GridSpec(2, 1, height_ratios=[2.1, 1], hspace=0.12)
        ax = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1], sharex=ax)
        ax.plot(XG, f1d(XG), color=GRAY, lw=1, ls="--", label="objetivo real")
        band(ax, XG, mu, sd)
        ax.plot(XG, mu, color=G, lw=1.7, label=r"$\mu(x)$")
        ax.plot(X[:3], y[:3], "s", color=INK, ms=4.5, mec="white", mew=0.6, label="diseño inicial", zorder=5)
        if len(X) > 3:
            ax.plot(X[3:], y[3:], "o", color=INK, ms=4.8, mec="white", mew=0.6, label="sugeridos por BO", zorder=5)
        ib = y.argmax()
        ax.plot(X[ib], y[ib], "*", color=ORANGE, ms=12, mec=INK, mew=0.5, zorder=6, label="mejor hasta ahora")
        ax.axhline(y.max(), color=ORANGE, lw=0.6, ls=":")
        ax.axvline(xn, color=RED, lw=1, alpha=0.7)
        ax.set_ylim(-2.8, 3.2); ax.set_ylabel("$f(x)$")
        ax.legend(loc="lower left", ncol=6, fontsize=6.2, bbox_to_anchor=(0, 0.98), handlelength=1.6, columnspacing=1.0)
        plt.setp(ax.get_xticklabels(), visible=False)
        ax.text(0.995, 0.03, f"iteración {k}  ·  n = {len(X)}", transform=ax.transAxes, ha="right", fontsize=7.5, color=INK)
        ax2.fill_between(XG, 0, ei, color=ORANGE, alpha=0.35, lw=0)
        ax2.plot(XG, ei, color=ORANGE, lw=1.3)
        ax2.axvline(xn, color=RED, lw=1, alpha=0.7)
        ax2.plot(xn, ei.max(), "v", color=RED, ms=6)
        ax2.set_ylabel("EI(x)"); ax2.set_xlabel("$x$"); ax2.set_xlim(0, 5); ax2.set_yticks([])
        save(fig, f"bo_iter_{k}")
        X = np.r_[X, xn]
        y = np.r_[y, f1d(xn) + 0.01 * rng.standard_normal()]


def fig_acq_compare():
    X = np.array([0.4, 2.1, 3.3, 1.0, 4.4])
    y = f1d(X)
    gp = _bo_gp(X, y)
    mu, var = gp.predict(XG); sd = np.sqrt(var)
    acqs = [("PI  (probabilidad de mejora)", probability_improvement(mu, sd, y.max()), PURPLE),
            ("EI  (mejora esperada)", expected_improvement(mu, sd, y.max()), ORANGE),
            (r"UCB  ($\mu + 2\sigma$)", ucb(mu, sd, 2.0), TD)]
    fig = plt.figure(figsize=(W, 2.6))
    gs = GridSpec(3, 2, width_ratios=[1.25, 1], hspace=0.55, wspace=0.18)
    ax = fig.add_subplot(gs[:, 0])
    band(ax, XG, mu, sd); ax.plot(XG, mu, color=G, lw=1.7)
    ax.plot(X, y, "o", color=INK, ms=4.5, mec="white", mew=0.6, zorder=5)
    ax.axhline(y.max(), color=ORANGE, lw=0.7, ls=":")
    ax.text(0.05, y.max() + 0.12, r"$f^{+}$ (mejor observado)", color=ORANGE, fontsize=7)
    ax.set_title("Mismo posterior…", loc="left"); ax.set_xlabel("$x$"); ax.set_ylim(-2.8, 3.2)
    for i, (name, a, c) in enumerate(acqs):
        axi = fig.add_subplot(gs[i, 1])
        axi.fill_between(XG, a.min(), a, color=c, alpha=0.3, lw=0); axi.plot(XG, a, color=c, lw=1.2)
        xm = XG[a.argmax()]
        axi.axvline(xm, color=RED, lw=1); ax.axvline(xm, color=c, lw=1, ls="--", alpha=0.8)
        axi.set_title(name, loc="left", fontsize=7.5, color=c); axi.set_yticks([])
        if i < 2:
            plt.setp(axi.get_xticklabels(), visible=False)
    fig.text(0.56, 0.96, "…distintas preguntas", fontsize=9, weight="bold", color=INK)
    save(fig, "acq_compare")


# --- Helicóptero 2D (b fijo) ----------------------------------------------
A_RNG, C_RNG, B_FIX = (5.0, 12.0), (4.0, 10.0), 4.5


def to_phys(U):
    return np.c_[A_RNG[0] + U[:, 0] * (A_RNG[1] - A_RNG[0]), C_RNG[0] + U[:, 1] * (C_RNG[1] - C_RNG[0])]


def run_bo_heli(n0, budget, rng, strategy="bo"):
    if strategy == "random":
        U = rng.random((budget, 2))
    elif strategy == "lhs":
        U = lhs(budget, 2, rng)
    else:
        U = lhs(n0, 2, rng)
    P = to_phys(U)
    y = helicoptero_sim(P[:, 0], B_FIX, P[:, 1], rng)[0]
    hist = []
    if strategy == "bo":
        while len(y) < budget:
            gp = GP("matern52", ls=0.3, sn=0.05, ls_bounds=(0.05, 3.0), sn_bounds=(1e-3, 0.5)).fit(U, y, restarts=2, rng=rng)
            C = rng.random((3000, 2))
            mu, var = gp.predict(C)
            u = C[expected_improvement(mu, np.sqrt(var), y.max()).argmax()]
            p = to_phys(u[None])[0]
            U = np.vstack([U, u])
            y = np.r_[y, helicoptero_sim(p[0], B_FIX, p[1], rng)[0]]
            hist.append(gp)
    # mejor valor VERDADERO (sin ruido) del diseño recomendado = mejor observado
    P = to_phys(U)
    ttrue = helicoptero_sim(P[:, 0], B_FIX, P[:, 1], ruido=False)[0]
    best_so_far = np.array([ttrue[np.argmax(y[:i + 1])] for i in range(len(y))])
    return U, y, best_so_far, hist


def fig_bo_vs_random(runs=20, budget=24, n0=6):
    AA, CC = np.meshgrid(np.linspace(*A_RNG, 141), np.linspace(*C_RNG, 121))
    tmax = helicoptero_sim(AA, B_FIX, CC, ruido=False)[0].max()
    res = {}
    for s in ["random", "lhs", "bo"]:
        curves = []
        for r in range(runs):
            rng = np.random.default_rng(100 + r)
            curves.append(run_bo_heli(n0, budget, rng, s)[2])
        res[s] = tmax - np.array(curves)
    fig, ax = plt.subplots(figsize=(W * 0.7, 2.1))
    n = np.arange(1, budget + 1)
    for s, c, lab in [("random", GRAY, "Aleatorio"), ("lhs", PURPLE, "Solo LHS (todo el presupuesto)"),
                      ("bo", G, f"LHS ({n0}) + Optimización Bayesiana")]:
        R = res[s]
        if s == "lhs":   # un LHS no es secuencial: solo tiene sentido el valor final
            ax.errorbar(budget, np.median(R[:, -1]), yerr=[[np.median(R[:, -1]) - np.percentile(R[:, -1], 25)],
                        [np.percentile(R[:, -1], 75) - np.median(R[:, -1])]], fmt="D", color=c, ms=5, capsize=3, label=lab)
            continue
        med = np.median(R, 0); lo, hi = np.percentile(R, [25, 75], 0)
        ax.fill_between(n, lo, hi, color=c, alpha=0.2, lw=0)
        ax.plot(n, med, color=c, lw=1.8, label=lab)
    ax.axvline(n0, color=INK, lw=0.6, ls=":")
    ax.set_yscale("log"); ax.set_xlabel("número de helicópteros construidos y lanzados")
    ax.set_ylabel("brecha al óptimo (s)")
    ax.legend(loc="upper right", fontsize=6.8)
    ax.set_title(f"Simulación: mediana y rango intercuartil de {runs} repeticiones", loc="left", fontsize=8)
    save(fig, "bo_vs_random")


def fig_heli_bo():
    rng = np.random.default_rng(42)
    n0, budget = 6, 18
    U, y, _, hist = run_bo_heli(n0, budget, rng, "bo")
    g1 = np.linspace(0, 1, 90)
    UU = np.array(np.meshgrid(g1, g1)).reshape(2, -1).T
    PP = to_phys(UU)
    T = helicoptero_sim(PP[:, 0], B_FIX, PP[:, 1], ruido=False)[0].reshape(90, 90)
    ext = [*A_RNG, *C_RNG]
    iopt = T.argmax(); popt = PP[iopt]
    steps = [0, 2, 5, 11]  # índice en hist -> n = n0 + idx
    for k, s in enumerate(steps):
        gp = hist[s]; n = n0 + s
        mu, var = gp.predict(UU)
        ei = expected_improvement(mu, np.sqrt(var), y[:n].max())
        Pn = to_phys(U[:n]); pnext = to_phys(U[n:n + 1])[0]
        fig, axs = plt.subplots(1, 3, figsize=(W, 1.95))
        panels = [(T, "Real (desconocido)", "Greens"), (mu.reshape(90, 90), r"Media del GP $\mu$", "Greens"),
                  (ei.reshape(90, 90), "Mejora esperada (EI)", "Oranges")]
        for ax, (Z, ttl, cm) in zip(axs, panels):
            vmin, vmax = (T.min(), T.max()) if cm == "Greens" else (None, None)
            im = ax.imshow(Z, origin="lower", extent=ext, aspect="auto", cmap=cm, vmin=vmin, vmax=vmax)
            ax.plot(Pn[:n0, 0], Pn[:n0, 1], "s", color="white", mec=INK, ms=3.5, mew=0.6)
            ax.plot(Pn[n0:, 0], Pn[n0:, 1], "o", color="white", mec=INK, ms=3.5, mew=0.6)
            ax.plot(*popt, "*", color=ORANGE, mec=INK, ms=9, mew=0.5)
            ax.plot(*pnext, "X", color=RED, mec="white", ms=7, mew=0.6)
            ax.set_title(ttl, fontsize=7.8); ax.set_xlabel("largo aspa $a$ (cm)", fontsize=7)
            ax.tick_params(labelsize=6.5)
        axs[0].set_ylabel("largo cuerpo $c$ (cm)", fontsize=7)
        for ax in axs[1:]:
            ax.set_yticklabels([])
        pb = Pn[np.argmax(y[:n])]
        tb = helicoptero_sim(pb[0], B_FIX, pb[1], ruido=False)[0]
        fig.suptitle(f"n = {n} helicópteros  ·  mejor diseño: a = {pb[0]:.1f} cm, c = {pb[1]:.1f} cm  $\\rightarrow$  {tb:.2f} s   (óptimo real ≈ {T.max():.2f} s)",
                     fontsize=8, color=INK, y=1.04)
        save(fig, f"heli_bo_{k}")


def fig_constrained():
    """BO con restricción usando un GP multisalida (tiempo, deriva) en 1D:
    x = largo del aspa con b = 4.5 y c = 8 fijos."""
    rng = np.random.default_rng(5)
    a = np.linspace(5, 12, 300)
    tt, dd = helicoptero_sim(a, 4.5, 8.0, ruido=False)
    Xo = np.array([5.4, 6.9, 8.2, 10.6, 11.6])
    to, do = helicoptero_sim(Xo, 4.5, 8.0, rng)
    xs = (Xo - 5) / 7; ag = (a - 5) / 7
    icm = ICMGP(2, rank=1, kernel="rbf", ls_bounds=(0.08, 3)).fit(np.r_[xs, xs], np.r_[np.zeros(5, int), np.ones(5, int)], np.r_[to, do])
    mt, vt = icm.predict(ag, 0); md, vd = icm.predict(ag, 1)
    st, sd_ = np.sqrt(vt), np.sqrt(vd)
    tau = 26.0
    best_feas = to[do <= tau].max()
    ei = expected_improvement(mt, st, best_feas)
    pf = prob_feasible(md, sd_, tau)
    for k in range(3):
        fig = plt.figure(figsize=(W, 2.9))
        gs = GridSpec(3, 1, height_ratios=[1.3, 1.3, 1], hspace=0.15)
        ax0 = fig.add_subplot(gs[0]); ax1 = fig.add_subplot(gs[1], sharex=ax0); ax2 = fig.add_subplot(gs[2], sharex=ax0)
        ax0.plot(a, tt, color=GRAY, ls="--", lw=1); band(ax0, a, mt, st); ax0.plot(a, mt, color=G, lw=1.6)
        ax0.plot(Xo, to, "o", color=INK, ms=4, mec="white", mew=0.6, zorder=5)
        ax0.set_ylabel("tiempo (s)", fontsize=7.5)
        ax1.plot(a, dd, color=GRAY, ls="--", lw=1)
        if k >= 1:
            band(ax1, a, md, sd_, color=LIME, alpha=0.35); ax1.plot(a, md, color=TD, lw=1.6)
            ax1.axhline(tau, color=RED, lw=1); ax1.text(5.1, tau + 4, f"límite: deriva ≤ {tau:.0f} cm", color=RED, fontsize=7)
            ax1.fill_between(a, tau, 90, where=md > tau, color=RED, alpha=0.06, lw=0)
        ax1.plot(Xo, do, "o", color=INK, ms=4, mec="white", mew=0.6, zorder=5)
        ax1.set_ylabel("deriva (cm)", fontsize=7.5); ax1.set_ylim(0, 90)
        e = ei / ei.max()
        ax2.plot(a, e, color=ORANGE, lw=1.2, label="EI (ignora la restricción)")
        x_u = a[ei.argmax()]
        ax2.axvline(x_u, color=ORANGE, ls=":", lw=1)
        if k >= 1:
            ax2.plot(a, pf, color=TD, lw=1.2, ls="--", label=r"$P[\mathrm{deriva} \leq \tau]$")
        if k >= 2:
            c = ei * pf; c = c / c.max()
            ax2.fill_between(a, 0, c, color=RED, alpha=0.25, lw=0)
            ax2.plot(a, c, color=RED, lw=1.6, label=r"EI $\times$ P[factible]")
            ax2.axvline(a[c.argmax()], color=RED, lw=1.2)
        ax2.legend(loc="upper left", fontsize=6.2, ncol=3, bbox_to_anchor=(0, 1.02)); ax2.set_ylim(0, 1.75); ax2.set_yticks([])
        ax2.set_xlabel("largo del aspa $a$ (cm)   [b = 4.5 cm, c = 8 cm fijos]")
        for ax in (ax0, ax1):
            plt.setp(ax.get_xticklabels(), visible=False)
        save(fig, f"cbo_{k}")


FIGS = {
    "lhs": [fig_lhs_build, fig_lhs_formula, fig_doe_compare, fig_doe_projection],
    "mvn": [fig_mvn_cond, fig_vec2func],
    "gp": [fig_kernels, fig_posterior, fig_lengthscale],
    "mogp": [fig_lmc_latent, fig_icm_cov, fig_mogp],
    "bo": [fig_bo_iters, fig_acq_compare, fig_constrained],
    "heli": [fig_heli_bo, fig_bo_vs_random],
}

if __name__ == "__main__":
    keys = sys.argv[1:] or list(FIGS)
    for k in keys:
        for f in FIGS[k]:
            print("->", f.__name__, flush=True)
            f()
    print("Figuras en", OUT)
