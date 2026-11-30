#!/usr/bin/env python3
"""
helicoptero_bo.py -- Herramienta del facilitador para la actividad
"Optimización Bayesiana de helicópteros de papel".

Flujo típico (ver actividad/README o la guía en PDF):

  python3 helicoptero_bo.py iniciar --equipos 5 --por-equipo 2   # Ronda 0: LHS
  python3 helicoptero_bo.py plantillas --ronda 0                 # PDF para imprimir 1:1
  python3 helicoptero_bo.py registrar 3 2.41 35                  # id, tiempo (s), deriva (cm)
  python3 helicoptero_bo.py registrar 4 --tiempos 2.3 2.5 2.4 --derivas 30 41 22
  python3 helicoptero_bo.py estado                               # tabla + mapas para proyectar
  python3 helicoptero_bo.py sugerir                              # Ronda k: un diseño por equipo
  python3 helicoptero_bo.py sugerir --deriva-max 40              # ... con restricción (GP multisalida)
  python3 helicoptero_bo.py simular                              # ensayo: llena resultados simulados

Todos los datos quedan en  actividad/datos/experimentos.csv  (editable a mano).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gplib import (GP, ICMGP, expected_improvement, prob_feasible, maximin_lhs,  # noqa: E402
                   helicoptero_sim)

ROOT = Path(__file__).resolve().parent.parent / "actividad"
DATA = ROOT / "datos"
CSV = DATA / "experimentos.csv"
CFG = DATA / "config.json"
FIGS = ROOT / "figs"
PLANT = ROOT / "plantillas"
COLS = ["id", "ronda", "equipo", "origen", "a_cm", "b_cm", "c_cm", "tiempo_s", "deriva_cm"]

# Variables de diseño (cm). Modo básico: a y c; avanzado añade b.
VARS_BASICO = {"a_cm": (5.0, 12.0), "c_cm": (4.0, 10.0)}
VARS_AVANZADO = {"a_cm": (5.0, 12.0), "b_cm": (3.0, 6.0), "c_cm": (4.0, 10.0)}
B_FIJO = 4.5
PASO = 0.5           # resolución de construcción (cm)
NOMBRES = {"a_cm": "largo del aspa a", "b_cm": "ancho del aspa b", "c_cm": "largo del cuerpo c"}

G, TEAL, RED, ORANGE, INK, GRAY = "#026937", "#3EBDAC", "#EF434D", "#F9A12C", "#16241D", "#9AA59F"


# ---------------------------------------------------------------------------
# Persistencia
# ---------------------------------------------------------------------------
def load_cfg():
    if not CFG.exists():
        sys.exit("No hay actividad iniciada. Ejecute primero:  helicoptero_bo.py iniciar")
    return json.loads(CFG.read_text())


def load_rows():
    if not CSV.exists():
        return []
    with CSV.open() as f:
        return list(csv.DictReader(f))


def save_rows(rows):
    DATA.mkdir(parents=True, exist_ok=True)
    with CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLS})


def measured(rows, need_drift=False):
    out = [r for r in rows if r["tiempo_s"] not in ("", None)]
    if need_drift:
        out = [r for r in out if r["deriva_cm"] not in ("", None)]
    return out


def var_bounds(cfg):
    return {k: tuple(v) for k, v in cfg["variables"].items()}


def to_unit(rows, cfg):
    vb = var_bounds(cfg)
    return np.array([[(float(r[k]) - lo) / (hi - lo) for k, (lo, hi) in vb.items()] for r in rows])


def from_unit(U, cfg):
    vb = var_bounds(cfg)
    P = np.column_stack([lo + U[:, j] * (hi - lo) for j, (lo, hi) in enumerate(vb.values())])
    return np.round(P / PASO) * PASO


def design_dict(p, cfg):
    d = dict(zip(var_bounds(cfg).keys(), p))
    d.setdefault("b_cm", B_FIJO)
    return d


def fmt(x):
    return f"{float(x):.1f}"


# ---------------------------------------------------------------------------
# Comandos
# ---------------------------------------------------------------------------
def cmd_iniciar(args):
    if CSV.exists() and not args.forzar:
        sys.exit(f"Ya existe {CSV}. Use --forzar para empezar de cero (se sobrescribe).")
    cfg = {"variables": VARS_AVANZADO if args.avanzado else VARS_BASICO,
           "equipos": args.equipos, "altura_m": args.altura, "papel": args.papel}
    DATA.mkdir(parents=True, exist_ok=True)
    CFG.write_text(json.dumps(cfg, indent=2))
    n = args.equipos * args.por_equipo
    rng = np.random.default_rng(args.semilla)
    U = maximin_lhs(n, len(cfg["variables"]), rng, iters=5000)
    P = from_unit(U, cfg)
    rows = []
    for i, p in enumerate(P):
        d = design_dict(p, cfg)
        rows.append({"id": i + 1, "ronda": 0, "equipo": i % args.equipos + 1, "origen": "LHS",
                     "a_cm": fmt(d["a_cm"]), "b_cm": fmt(d["b_cm"]), "c_cm": fmt(d["c_cm"]),
                     "tiempo_s": "", "deriva_cm": ""})
    save_rows(rows)
    print(f"Ronda 0: hipercubo latino maximin de {n} diseños ({args.por_equipo} por equipo).")
    tabla(rows)
    print(f"\nDatos en {CSV}\nSiguiente paso:  helicoptero_bo.py plantillas --ronda 0")


def cmd_registrar(args):
    rows = load_rows()
    r = next((r for r in rows if int(r["id"]) == args.id), None)
    if r is None:
        sys.exit(f"No existe el diseño con id {args.id}")
    t = np.mean(args.tiempos) if args.tiempos else args.tiempo
    d = np.mean(args.derivas) if args.derivas else args.deriva
    if t is None:
        sys.exit("Indique el tiempo:  registrar ID TIEMPO [DERIVA]  o  --tiempos t1 t2 t3")
    r["tiempo_s"] = f"{t:.3f}"
    if d is not None:
        r["deriva_cm"] = f"{d:.1f}"
    save_rows(rows)
    print(f"Diseño {args.id} (equipo {r['equipo']}): tiempo = {t:.2f} s" + (f", deriva = {d:.0f} cm" if d is not None else ""))


def cmd_simular(args):
    rows = load_rows()
    rng = np.random.default_rng(args.semilla)
    k = 0
    for r in rows:
        if r["tiempo_s"] == "":
            ts, ds = helicoptero_sim(np.full(3, float(r["a_cm"])), float(r["b_cm"]), float(r["c_cm"]), rng)
            r["tiempo_s"], r["deriva_cm"] = f"{ts.mean():.3f}", f"{ds.mean():.1f}"
            k += 1
    save_rows(rows)
    print(f"Simulados {k} diseños (promedio de 3 lanzamientos con el simulador sintético).")


def fit_models(rows, cfg, deriva_max):
    M = measured(rows, need_drift=deriva_max is not None)
    if len(M) < 3:
        sys.exit("Se necesitan al menos 3 diseños medidos para ajustar el GP.")
    U = to_unit(M, cfg)
    t = np.array([float(r["tiempo_s"]) for r in M])
    if deriva_max is None:
        gp = GP("matern52", ls=0.3, sn=0.1, ls_bounds=(0.05, 3.0), sn_bounds=(1e-2, 0.7)).fit(U, t, restarts=8)
        return M, U, t, None, gp, None
    d = np.array([float(r["deriva_cm"]) for r in M])
    n = len(M)
    icm = ICMGP(2, rank=1, kernel="matern52", ls_bounds=(0.05, 3.0), sn_bounds=(1e-2, 0.7)).fit(
        np.r_[U, U], np.r_[np.zeros(n, int), np.ones(n, int)], np.r_[t, d], restarts=10)
    return M, U, t, d, None, icm


def predict(models, Uc):
    gp, icm = models
    if icm is None:
        mu, var = gp.predict(Uc)
        return mu, np.sqrt(var), None, None
    mt, vt = icm.predict(Uc, 0)
    md, vd = icm.predict(Uc, 1)
    return mt, np.sqrt(vt), md, np.sqrt(vd)


def acquisition(mt, st, md, sd, t, d, deriva_max):
    if deriva_max is None:
        return expected_improvement(mt, st, t.max(), xi=0.01)
    feas = d <= deriva_max
    pf = prob_feasible(md, sd, deriva_max)
    if not feas.any():
        return pf                      # aún no hay diseños factibles: buscarlos primero
    return expected_improvement(mt, st, t[feas].max(), xi=0.01) * pf


def candidates(cfg, rows, rng, n=6000):
    D = len(cfg["variables"])
    U = rng.random((n, D))
    P = np.unique(from_unit(U, cfg), axis=0)
    vb = var_bounds(cfg)
    lo = np.array([v[0] for v in vb.values()]); hi = np.array([v[1] for v in vb.values()])
    done = {tuple(float(r[k]) for k in vb) for r in rows}
    P = np.array([p for p in P if tuple(p) not in done])
    return (P - lo) / (hi - lo), P


def cmd_sugerir(args):
    cfg = load_cfg(); rows = load_rows()
    pend = [r for r in rows if r["tiempo_s"] == ""]
    if pend and not args.ignorar_pendientes:
        sys.exit(f"Hay {len(pend)} diseños sin medir (ids {[int(r['id']) for r in pend]}). "
                 "Regístrelos o use --ignorar-pendientes.")
    lote = args.lote or cfg["equipos"]
    M, U, t, d, gp, icm = fit_models(rows, cfg, args.deriva_max)
    rng = np.random.default_rng(args.semilla)
    Uc, Pc = candidates(cfg, rows, rng)
    mt, st, md, sd = predict((gp, icm), Uc)
    acq = acquisition(mt, st, md, sd, t, d, args.deriva_max)
    ls = (gp.ls if gp is not None else icm.ls) * np.ones(Uc.shape[1])
    # Lote por penalización local: tras elegir un punto, se "apaga" la adquisición a su alrededor
    chosen, a = [], acq.copy()
    for _ in range(lote):
        j = int(np.argmax(a))
        chosen.append(j)
        dist2 = (((Uc - Uc[j]) / ls) ** 2).sum(1)
        a = a * (1 - np.exp(-0.5 * dist2 / 0.25))
    ronda = max(int(r["ronda"]) for r in rows) + 1
    next_id = max(int(r["id"]) for r in rows) + 1
    new = []
    for k, j in enumerate(chosen):
        dd = design_dict(Pc[j], cfg)
        new.append({"id": next_id + k, "ronda": ronda, "equipo": k % cfg["equipos"] + 1, "origen": "BO",
                    "a_cm": fmt(dd["a_cm"]), "b_cm": fmt(dd["b_cm"]), "c_cm": fmt(dd["c_cm"]),
                    "tiempo_s": "", "deriva_cm": ""})
        extra = f"  deriva≈{md[j]:.0f}±{2*sd[j]:.0f} cm" if md is not None else ""
        print(f"  id {next_id + k:>3} · equipo {k % cfg['equipos'] + 1}:  "
              + ", ".join(f"{NOMBRES[c].split()[-1]}={dd[c]:.1f}" for c in ("a_cm", "b_cm", "c_cm"))
              + f"   => GP predice {mt[j]:.2f}±{2*st[j]:.2f} s{extra}")
    if not args.simulacro:
        save_rows(rows + new)
        print(f"\nRonda {ronda}: {len(new)} diseños agregados a {CSV}")
        print(f"Plantillas:  helicoptero_bo.py plantillas --ronda {ronda}")
    graficar(rows, cfg, (gp, icm), args.deriva_max, nuevos=[Pc[j] for j in chosen],
             nombre=f"ronda_{ronda}")


def cmd_estado(args):
    cfg = load_cfg(); rows = load_rows()
    tabla(rows, args.deriva_max)
    if args.deriva_max is not None:
        print(f"(★ = mejor diseño con deriva <= {args.deriva_max:g} cm)")
    M = measured(rows)
    if len(M) >= 3:
        _, _, _, _, gp, icm = fit_models(rows, cfg, args.deriva_max)
        graficar(rows, cfg, (gp, icm), args.deriva_max, nuevos=[], nombre="estado")


def tabla(rows, deriva_max=None):
    print(f"\n{'id':>3} {'ronda':>5} {'eq':>3} {'origen':>6} {'a':>5} {'b':>5} {'c':>5} {'tiempo':>7} {'deriva':>7}")
    ok = [r for r in rows if r["tiempo_s"] and (deriva_max is None or
          (r["deriva_cm"] and float(r["deriva_cm"]) <= deriva_max))]
    best = max((float(r["tiempo_s"]) for r in ok), default=None)
    for r in rows:
        star = " ★" if r["tiempo_s"] and best is not None and float(r["tiempo_s"]) == best else ""
        print(f"{r['id']:>3} {r['ronda']:>5} {r['equipo']:>3} {r['origen']:>6} {r['a_cm']:>5} {r['b_cm']:>5} "
              f"{r['c_cm']:>5} {r['tiempo_s'] or '—':>7} {r['deriva_cm'] or '—':>7}{star}")


# ---------------------------------------------------------------------------
# Gráficas para proyectar
# ---------------------------------------------------------------------------
def graficar(rows, cfg, models, deriva_max, nuevos, nombre):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        plt.rcParams["font.family"] = "Roboto"
    except Exception:
        pass
    FIGS.mkdir(parents=True, exist_ok=True)
    vb = var_bounds(cfg); keys = list(vb)
    M = measured(rows, need_drift=deriva_max is not None)
    t = np.array([float(r["tiempo_s"]) for r in M])
    tf = t.copy()
    if deriva_max is not None:
        tf[np.array([float(r["deriva_cm"]) for r in M]) > deriva_max] = -np.inf
        if np.isinf(tf).all():
            tf = t.copy()
    ib = int(np.argmax(tf)); best = M[ib]
    # Corte 2D en (a, c); si b es variable se fija en el b del mejor diseño
    na = 80
    ga = np.linspace(*vb["a_cm"], na); gc = np.linspace(*vb["c_cm"], na)
    AA, CC = np.meshgrid(ga, gc)
    cols = {"a_cm": AA.ravel(), "c_cm": CC.ravel()}
    if "b_cm" in vb:
        cols["b_cm"] = np.full(AA.size, float(best["b_cm"]))
    P = np.column_stack([cols[k] for k in keys])
    lo = np.array([v[0] for v in vb.values()]); hi = np.array([v[1] for v in vb.values()])
    Ug = (P - lo) / (hi - lo)
    mt, st, md, sd = predict(models, Ug)
    d = np.array([float(r["deriva_cm"]) for r in M]) if deriva_max is not None else None
    acq = acquisition(mt, st, md, sd, t, d, deriva_max)
    panels = [(mt, "Tiempo predicho  μ(x)  [s]", "Greens"), (2 * st, "Incertidumbre  2σ(x)  [s]", "Purples"),
              (acq, "Adquisición" + (" EI × P[factible]" if deriva_max else " (mejora esperada)"), "Oranges")]
    if deriva_max is not None:
        panels.insert(2, (md, f"Deriva predicha [cm]  (límite {deriva_max:g})", "Reds"))
    ncol = 3 if len(panels) + 1 > 4 else 2
    nrow = int(np.ceil((len(panels) + 1) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 4.3 * nrow))
    axs = axs.ravel()
    for ax in axs[len(panels) + 1:]:
        ax.axis("off")
    axs = list(axs[:len(panels) + 1])
    ext = [*vb["a_cm"], *vb["c_cm"]]
    Pm = np.array([[float(r["a_cm"]), float(r["c_cm"])] for r in M])
    org = np.array([r["origen"] for r in M])
    for ax, (Z, ttl, cm) in zip(axs, panels):
        im = ax.imshow(Z.reshape(na, na), origin="lower", extent=ext, aspect="auto", cmap=cm)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        if deriva_max is not None and "Deriva" in ttl:
            ax.contour(AA, CC, md.reshape(na, na), levels=[deriva_max], colors=INK, linewidths=1.2)
        ax.scatter(*Pm[org == "LHS"].T, marker="s", c="white", edgecolors=INK, s=28, label="LHS")
        ax.scatter(*Pm[org == "BO"].T, marker="o", c="white", edgecolors=INK, s=28, label="BO")
        ax.scatter(*Pm[ib], marker="*", c=ORANGE, edgecolors=INK, s=180, zorder=5, label="mejor")
        for k, p in enumerate(nuevos):
            dd = design_dict(p, cfg)
            ax.scatter(dd["a_cm"], dd["c_cm"], marker="X", c=RED, edgecolors="white", s=110, zorder=6)
            ax.annotate(str(k + 1), (dd["a_cm"], dd["c_cm"]), xytext=(4, 4), textcoords="offset points",
                        color=RED, fontsize=9, weight="bold")
        ax.set_title(ttl, fontsize=11); ax.set_xlabel("largo del aspa a (cm)")
        ax.set_ylabel("largo del cuerpo c (cm)")
    axs[0].legend(loc="lower right", fontsize=8)
    # convergencia
    ax = axs[len(panels)]
    order = np.argsort([int(r["id"]) for r in M])
    ts = t[order]; o = org[order]
    ax.plot(np.arange(1, len(ts) + 1), np.maximum.accumulate(ts), color=G, lw=2, label="mejor hasta ahora")
    ax.scatter(np.arange(1, len(ts) + 1)[o == "LHS"], ts[o == "LHS"], marker="s", c=GRAY, s=22, label="LHS")
    ax.scatter(np.arange(1, len(ts) + 1)[o == "BO"], ts[o == "BO"], marker="o", c=TEAL, s=22, label="BO")
    ax.set_xlabel("helicópteros medidos"); ax.set_ylabel("tiempo de vuelo (s)")
    ax.set_title("Progreso del grupo", fontsize=10); ax.legend(fontsize=8)
    sub = f"Mejor: a={best['a_cm']}, b={best['b_cm']}, c={best['c_cm']} cm  =>  {float(best['tiempo_s']):.2f} s"
    if "b_cm" in vb:
        sub += f"   (mapas con b = {best['b_cm']} cm)"
    fig.suptitle(sub, fontsize=13, weight="bold")
    fig.tight_layout()
    out = FIGS / f"{nombre}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"Figura para proyectar: {out}")


# ---------------------------------------------------------------------------
# Plantillas imprimibles a escala 1:1
# ---------------------------------------------------------------------------
PAPEL = {"carta": (21.59, 27.94), "a4": (21.0, 29.7)}
CUELLO = 2.0      # alto del bloque central (cm)
PLIEGUE = 1.5     # pliegue inferior para el clip (cm)


def dibujar_helicoptero(ax, x0, y0, a, b, c, etiqueta):
    """Dibuja la plantilla con su esquina superior izquierda en (x0, y0)."""
    W, H = 2 * b, a + CUELLO + c
    cut = dict(color="black", lw=1.1)
    fold = dict(color="#026937", lw=1.0, ls=(0, (4, 3)))
    y_rot, y_cue = y0 - a, y0 - a - CUELLO
    # contorno: aspas + cuello (ancho 2b) y cuerpo (ancho 2b, se dobla a b)
    ax.plot([x0, x0 + W, x0 + W, x0, x0], [y0, y0, y0 - H, y0 - H, y0], **cut)
    ax.plot([x0 + b, x0 + b], [y0, y_rot], **cut)                       # corte central de las aspas
    ax.plot([x0, x0 + b / 2], [y_cue, y_cue], **cut)                      # cortes laterales
    ax.plot([x0 + W - b / 2, x0 + W], [y_cue, y_cue], **cut)
    ax.plot([x0, x0 + W], [y_rot, y_rot], **fold)                         # pliegue de aspas
    ax.plot([x0 + b / 2] * 2, [y_cue, y0 - H], **fold)                    # pliegues del cuerpo
    ax.plot([x0 + W - b / 2] * 2, [y_cue, y0 - H], **fold)
    ax.plot([x0 + b / 2, x0 + W - b / 2], [y0 - H + PLIEGUE] * 2, **fold)  # pliegue inferior
    s = dict(ha="center", va="center", fontsize=7, color="#16241D")
    ax.text(x0 + b / 2, y0 - a / 2, "ASPA A\n\ndoblar\nhacia\nadelante", **s)
    ax.text(x0 + 1.5 * b, y0 - a / 2, "ASPA B\n\ndoblar\nhacia\natrás", **s)
    ax.text(x0 + b, y_rot - CUELLO / 2, "cuello", **s)
    ax.text(x0 + b, y_cue - c / 2, "cuerpo\n\ndoblar\nlaterales\nhacia\nadentro", **s)
    ax.text(x0 + b, y0 - H + PLIEGUE / 2, "clip", **s)
    ax.text(x0, y0 + 0.9, etiqueta, ha="left", va="bottom", fontsize=9, weight="bold", color="#026937")
    ax.text(x0, y0 + 0.3, f"a = {a:.1f}   b = {b:.1f}   c = {c:.1f} cm", ha="left", va="bottom", fontsize=7.5)
    return W


def cmd_plantillas(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    try:
        plt.rcParams["font.family"] = "Roboto"
    except Exception:
        pass
    cfg = load_cfg(); rows = load_rows()
    sel = [r for r in rows if (args.ids and int(r["id"]) in args.ids) or
           (args.ronda is not None and int(r["ronda"]) == args.ronda)]
    if not sel:
        sys.exit("No hay diseños seleccionados (use --ronda N o --ids ...)")
    pw, ph = PAPEL[cfg.get("papel", "carta")]
    PLANT.mkdir(parents=True, exist_ok=True)
    name = f"plantillas_ronda_{args.ronda}" if args.ronda is not None else "plantillas_" + "_".join(map(str, args.ids))
    out = PLANT / f"{name}.pdf"
    margin, gap = 1.0, 1.0
    with PdfPages(out) as pdf:
        i = 0
        while i < len(sel):
            fig = plt.figure(figsize=(pw / 2.54, ph / 2.54))
            ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, pw); ax.set_ylim(0, ph); ax.axis("off")
            x = margin
            while i < len(sel):
                r = sel[i]
                a, b, c = float(r["a_cm"]), float(r["b_cm"]), float(r["c_cm"])
                if x + 2 * b > pw - margin and x > margin:
                    break
                dibujar_helicoptero(ax, x, ph - margin - 1.6, a, b, c, f"Diseño {r['id']} · Equipo {r['equipo']} · Ronda {r['ronda']}")
                x += 2 * b + gap
                i += 1
            # regla de verificación de escala
            ax.plot([margin, margin + 5], [0.9, 0.9], color="black", lw=1.5)
            for xx in (margin, margin + 5):
                ax.plot([xx, xx], [0.75, 1.05], color="black", lw=1.5)
            ax.text(margin + 5.4, 0.9, "<- debe medir 5 cm (imprimir al 100 %, sin «ajustar a la página»)",
                    va="center", fontsize=7)
            ax.text(pw - margin, 0.9, "— corte    - - pliegue", ha="right", va="center", fontsize=7, color="#026937")
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Plantillas ({len(sel)} diseños): {out}")


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("iniciar", help="Ronda 0: diseño inicial por hipercubo latino maximin")
    s.add_argument("--equipos", type=int, default=5)
    s.add_argument("--por-equipo", type=int, default=2)
    s.add_argument("--avanzado", action="store_true", help="incluye el ancho del aspa b como variable")
    s.add_argument("--altura", type=float, default=2.5, help="altura de lanzamiento (m), solo informativa")
    s.add_argument("--papel", choices=list(PAPEL), default="carta")
    s.add_argument("--semilla", type=int, default=2026)
    s.add_argument("--forzar", action="store_true")
    s.set_defaults(func=cmd_iniciar)

    s = sp.add_parser("registrar", help="guardar el resultado medido de un diseño")
    s.add_argument("id", type=int)
    s.add_argument("tiempo", type=float, nargs="?")
    s.add_argument("deriva", type=float, nargs="?")
    s.add_argument("--tiempos", type=float, nargs="+", help="varios lanzamientos: se promedian")
    s.add_argument("--derivas", type=float, nargs="+")
    s.set_defaults(func=cmd_registrar)

    s = sp.add_parser("sugerir", help="ajustar el GP y proponer el siguiente lote (uno por equipo)")
    s.add_argument("--lote", type=int)
    s.add_argument("--deriva-max", type=float, help="restricción de deriva (cm): activa el GP multisalida")
    s.add_argument("--semilla", type=int, default=0)
    s.add_argument("--simulacro", action="store_true", help="solo mostrar, no guardar")
    s.add_argument("--ignorar-pendientes", action="store_true")
    s.set_defaults(func=cmd_sugerir)

    s = sp.add_parser("estado", help="tabla de resultados y mapas del GP")
    s.add_argument("--deriva-max", type=float)
    s.set_defaults(func=cmd_estado)

    s = sp.add_parser("plantillas", help="PDF imprimible a escala 1:1")
    s.add_argument("--ronda", type=int)
    s.add_argument("--ids", type=int, nargs="+")
    s.set_defaults(func=cmd_plantillas)

    s = sp.add_parser("simular", help="ENSAYO: llena los resultados pendientes con el simulador")
    s.add_argument("--semilla", type=int)
    s.set_defaults(func=cmd_simular)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
