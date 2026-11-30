"""
construir_notebook.py -- Genera el notebook de la actividad por equipos:
    ../actividad/taller_helicopteros_BO.ipynb

    python3 construir_notebook.py

El notebook es autocontenido (numpy, scipy, pandas, matplotlib, scikit-learn):
funciona en Google Colab o en Jupyter local sin archivos adicionales.
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent.parent / "actividad" / "taller_helicopteros_BO.ipynb"


def _enlace_colab():
    """Enlace 'Abrir en Colab' a partir del remote 'origin' de git (GitHub). None si no hay remote."""
    import re
    import subprocess
    raiz = OUT.parent.parent
    try:
        url = subprocess.run(["git", "-C", str(raiz), "remote", "get-url", "origin"],
                             capture_output=True, text=True, check=True).stdout.strip()
        rama = subprocess.run(["git", "-C", str(raiz), "rev-parse", "--abbrev-ref", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    # admite github.com y alias de ~/.ssh/config como "github-usuario"
    m = re.search(r"github[\w.\-]*[:/]([^/:]+)/(.+?)(?:\.git)?$", url)
    if not m:
        return None
    rama = rama if rama and rama != "HEAD" else "main"
    return f"https://colab.research.google.com/github/{m.group(1)}/{m.group(2)}/blob/{rama}/actividad/{OUT.name}"


ENLACE_COLAB = _enlace_colab()
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# ---------------------------------------------------------------------------
if ENLACE_COLAB:
    md(f'<a href="{ENLACE_COLAB}" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Abrir en Colab"/></a>')

md(r"""
# 🚁 Optimización Bayesiana de helicópteros de papel

**Taller de Procesos Gaussianos y Optimización Bayesiana** · Facultad de Ingeniería · Universidad de Antioquia
Cristian Alfonso Jiménez Castaño, MSc · Hernán Felipe García Arias, PhD

---

**Misión del equipo:** encontrar el helicóptero de papel que **más tiempo vuela** desde 2.5 m,
construyendo **la menor cantidad posible** de helicópteros (presupuesto sugerido: 12).

Ustedes harán *todo* el ciclo de la Optimización Bayesiana:

| Paso | Qué hacen | Sección |
|---|---|---|
| 0 | Definir **su** espacio de diseño (variables y rangos) | 0 |
| 1 | Programar (o usar) un **hipercubo latino** con sus rangos, verlo y exportarlo a CSV/TXT | 1 |
| 2 | **Construir** los helicópteros, **lanzarlos** 3 veces y **registrar** los tiempos | 2 |
| 3 | Elegir el kernel, ver funciones del **prior**, hacer los **cálculos** del GP a mano y ver el **posterior** | 3 |
| 4 | Usar la **mejora esperada** para decidir el **siguiente diseño** | 4 |
| 5 | **Repetir** 2 → 3 → 4 hasta agotar el presupuesto | 5 |
| 6 | Recomendar y **confirmar** el mejor diseño | 6 |
| ★ | *Reto avanzado:* GP multisalida con restricción de deriva | 7 |

### Cómo usar este notebook (Google Colab, sin instalar nada)
1. Entren a [colab.research.google.com](https://colab.research.google.com) con una cuenta de Google.
2. *Archivo → Subir notebook* y elijan `taller_helicopteros_BO.ipynb`
   (o ábranlo desde el enlace o la carpeta de Drive que comparta el facilitador).
3. *Archivo → Guardar una copia en Drive*, para que sus cambios queden en **su** cuenta.
4. Ejecuten las celdas **en orden** con `Shift + Enter`. Solo editen las celdas marcadas con ✏️.
5. En la sección 0 dejen `USAR_DRIVE = True`: Colab pedirá permiso para usar su Drive y **todos los
   archivos del equipo** (CSV, TXT y PDF) quedarán en `Mi unidad/taller_helicopteros/`.
   Así no se pierde nada si la sesión se desconecta.
6. **Cada PDF de plantillas se muestra en el notebook y se descarga solo** (con `DESCARGAR_AUTOMATICO = True`): ábranlo e
   impriman al 100 %. Si el navegador pregunta, permitan las descargas de Colab. Todo queda también en el panel 📁 de la izquierda.

> Si Colab se reinicia: ejecuten la sección 0 y la celda de apoyo, y luego `exp = cargar()` en la sección 1.

### Roles sugeridos
✂️ constructor/a · 🖐️ lanzador/a · ⏱️ cronometrista · 📏 registrador/a (deriva y notebook)
""")

md(r"""
## 0. Configuración del equipo ✏️

**El espacio de diseño lo definen ustedes.** Decidan qué variables van a optimizar y entre qué valores:

* `a_cm` (largo del aspa) y `c_cm` (largo del cuerpo) son obligatorias.
* `b_cm` (ancho del aspa) es opcional: si la incluyen en `RANGOS` se optimiza; si no, fijen su valor en `B_FIJO`.
* `CUELLO` ($h$): alto de la franja entre el pliegue de las aspas y los cortes laterales. **No es una variable de diseño:**
  elijan un valor y úsenlo **igual en todos sus helicópteros**, para que las diferencias de tiempo se deban solo a $a$, $b$ y $c$.
* **Restricción física:** la plantilla es una tira de $2b$ de ancho y $a + h + c$ de largo, y debe caber en una hoja
  carta (21.6 × 27.9 cm) con márgenes: $2b \le 19.5$ cm y $a + h + c \le 24.5$ cm.
* **Consejo:** antes de fijar los rangos, construyan uno o dos prototipos para ver qué tan corta puede ser un aspa y aún girar.

Si dejan algo sin completar, la celda de apoyo les dirá qué falta.
""")
code(r"""
EQUIPO = "equipo_1"        # ✏️ nombre del equipo (sin espacios)
PRESUPUESTO = 12           # ✏️ máximo de helicópteros que construirá el equipo
USAR_DRIVE = True          # ✏️ en Colab: guardar los archivos en Google Drive (recomendado)

RANGOS = {                 # ✏️ (mínimo, máximo) en cm de cada variable que van a optimizar
    "a_cm": (None, None),  #    largo del aspa
    "c_cm": (None, None),  #    largo del cuerpo
    # "b_cm": (None, None),#    ancho del aspa (opcional: quiten el '#' para optimizarlo también)
}
B_FIJO = None              # ✏️ ancho del aspa (cm) si b NO está en RANGOS
CUELLO = None              # ✏️ alto del cuello h (cm): el mismo en todos sus helicópteros
DESCARGAR_AUTOMATICO = True  # ✏️ en Colab: bajar al computador cada PDF de plantillas apenas se genera
""")

md(r"""
### Celda de apoyo
Contiene utilidades (tablas, CSV, plantillas y gráficas).
**Ejecútenla una vez; no necesitan modificarla.** Si tienen curiosidad, ¡léanla!
""")
code(r"""
# ======================= CELDA DE APOYO (no modificar) =======================
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, RBF, WhiteKernel, ConstantKernel
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
warnings.filterwarnings("ignore")
pd.set_option("display.width", 140)

EN_COLAB = "google.colab" in sys.modules
if EN_COLAB and USAR_DRIVE:
    import os
    from google.colab import drive
    drive.mount("/content/drive")
    CARPETA = Path("/content/drive/MyDrive/taller_helicopteros")
    CARPETA.mkdir(parents=True, exist_ok=True)
    os.chdir(CARPETA)
    print(f"📁 Trabajando en Google Drive: {CARPETA}")
VERDE, TEAL, ROJO, NARANJA, TINTA, GRIS = "#026937", "#3EBDAC", "#EF434D", "#F9A12C", "#16241D", "#9AA59F"
TM_ = "#069A7E"

# --- Variables de diseño: las define el equipo en RANGOS (sección 0) --------------
PASO, PIE = 0.5, 1.5
NOMBRE = {"a_cm": "largo del aspa a", "b_cm": "ancho del aspa b", "c_cm": "largo del cuerpo c"}


class ConfiguracionIncompleta(Exception):
    pass


def completar(**valores):
    faltan = [k for k, v in valores.items() if v is None]
    if faltan:
        raise ConfiguracionIncompleta("✏️ Completen en esta celda: " + ", ".join(faltan))


def _validar_rangos():
    errores = []
    if not isinstance(RANGOS, dict) or "a_cm" not in RANGOS or "c_cm" not in RANGOS:
        errores.append('RANGOS debe incluir "a_cm" y "c_cm".')
    for v, r in (RANGOS or {}).items():
        if v not in NOMBRE:
            errores.append(f'"{v}" no es una variable válida (usen "a_cm", "b_cm" o "c_cm").'); continue
        if r is None or len(r) != 2 or None in r:
            errores.append(f"Completen el rango (mínimo, máximo) de {NOMBRE[v]}."); continue
        if not r[0] < r[1]:
            errores.append(f"En {NOMBRE[v]} el mínimo debe ser menor que el máximo."); continue
        if r[0] <= 0:
            errores.append(f"En {NOMBRE[v]} el mínimo debe ser positivo.")
        if r[1] - r[0] < 2 * PASO:
            errores.append(f"El rango de {NOMBRE[v]} es muy estrecho para cortar con precisión de {PASO} cm.")
    if "b_cm" not in RANGOS and B_FIJO is None:
        errores.append("b no está en RANGOS: indiquen su valor en B_FIJO.")
    if CUELLO is None:
        errores.append("Indiquen el alto del cuello en CUELLO (el mismo para todos sus helicópteros).")
    elif CUELLO <= 0:
        errores.append("CUELLO debe ser positivo.")
    if not errores:
        b_max = RANGOS["b_cm"][1] if "b_cm" in RANGOS else B_FIJO
        if 2 * b_max > 19.5:
            errores.append(f"Con b = {b_max} cm la tira mide {2*b_max} cm de ancho y no cabe en una hoja carta.")
        largo = RANGOS["a_cm"][1] + CUELLO + RANGOS["c_cm"][1]
        if largo > 24.5:
            errores.append(f"El helicóptero más largo mediría {largo} cm (a + h + c) y no cabe en una hoja carta.")
    if errores:
        raise ConfiguracionIncompleta("Revisen la sección 0:\n  - " + "\n  - ".join(errores))


ARCHIVO = Path(f"experimentos_{EQUIPO}.csv")
COLUMNAS = ["id", "ronda", "origen", "a_cm", "b_cm", "c_cm", "cuello_cm", "t1", "t2", "t3",
            "d1", "d2", "d3", "tiempo_s", "deriva_cm", "notas"]


def redondear(X):
    # Ajusta los diseños a la resolución de construcción (0.5 cm) y a los rangos.
    return np.clip(np.round(np.asarray(X, float) / PASO) * PASO, LIM_INF, LIM_SUP)


def redondear_en_franja(X):
    # Redondea cada coordenada al múltiplo de PASO más cercano que quede DENTRO de su franja,
    # para que el diseño construible siga siendo un hipercubo latino.
    X = np.asarray(X, float); n = len(X); R = X.copy()
    for j in range(D):
        ancho = (LIM_SUP[j] - LIM_INF[j]) / n
        for i in range(n):
            k = min(int((X[i, j] - LIM_INF[j]) // ancho), n - 1)
            a_, b_ = LIM_INF[j] + k * ancho, LIM_INF[j] + (k + 1) * ancho
            opciones = np.arange(np.ceil(a_ / PASO) * PASO, b_ - 1e-9, PASO)
            if k == n - 1:
                opciones = np.arange(np.ceil(a_ / PASO) * PASO, b_ + 1e-9, PASO)
            R[i, j] = opciones[np.argmin(abs(opciones - X[i, j]))] if len(opciones) else np.round(X[i, j] / PASO) * PASO
    return np.clip(R, LIM_INF, LIM_SUP)


def a_unitario(X):
    # Escala física (cm) -> cubo unitario [0,1]^D, que es donde trabaja el GP.
    return (np.asarray(X, float) - LIM_INF) / (LIM_SUP - LIM_INF)


def nueva_tabla(X, ronda, origen, exp=None):
    X = np.atleast_2d(X)
    id0 = 1 if exp is None or len(exp) == 0 else int(exp["id"].max()) + 1
    filas = []
    for k, x in enumerate(X):
        d = dict(zip(VARS, x))
        filas.append({"id": id0 + k, "ronda": ronda, "origen": origen,
                      "a_cm": d["a_cm"], "b_cm": d.get("b_cm", B_FIJO), "c_cm": d["c_cm"], "cuello_cm": CUELLO})
    return pd.DataFrame(filas, columns=COLUMNAS)


def guardar(exp):
    exp.to_csv(ARCHIVO, index=False)
    print(f"💾 Guardado: {ARCHIVO.resolve()}  ({len(exp)} diseños)")


def cargar(ruta=None):
    ruta = Path(ruta or ARCHIVO)
    exp = pd.read_csv(ruta)
    for c in COLUMNAS:
        if c not in exp:
            exp[c] = np.nan
    exp["notas"] = exp["notas"].fillna("").astype(str)
    print(f"📂 Cargado {ruta} ({len(exp)} diseños, {exp['tiempo_s'].notna().sum()} medidos)")
    return exp[COLUMNAS]


def descargar(ruta=None):
    ruta = str(ruta or ARCHIVO)
    if EN_COLAB:
        from google.colab import files
        files.download(ruta)
    else:
        print("Archivo en:", Path(ruta).resolve())


def descargar_ronda(ronda):
    # Baja al computador la hoja de corte (TXT) y las plantillas (PDF) de una ronda, y el CSV.
    for r in (f"disenos_{EQUIPO}_ronda_{ronda}.txt", f"plantillas_{EQUIPO}_ronda_{ronda}.pdf", str(ARCHIVO)):
        if Path(r).exists():
            descargar(r)


def subir_csv():
    # En Colab: subir un CSV guardado antes (por ejemplo, si no usaron Drive y la sesión se reinició).
    if not EN_COLAB:
        print("Solo en Colab. En Jupyter local, copien el CSV a esta carpeta y usen cargar()."); return None
    from google.colab import files
    subido = files.upload()
    nombre = next(iter(subido))
    Path(nombre).write_bytes(subido[nombre])
    return cargar(nombre)


def exportar_txt(exp, ronda):
    # Hoja de corte en texto plano: lo que necesita quien construye.
    sel = exp[exp["ronda"] == ronda]
    ruta = Path(f"disenos_{EQUIPO}_ronda_{ronda}.txt")
    lineas = [f"Equipo: {EQUIPO}   Ronda: {ronda}", "",
              f"{'id':>4} {'origen':>7} {'a (cm)':>8} {'b (cm)':>8} {'c (cm)':>8}   tira de papel",
              "-" * 62]
    for _, r in sel.iterrows():
        lineas.append(f"{int(r.id):>4} {r.origen:>7} {r.a_cm:>8.1f} {r.b_cm:>8.1f} {r.c_cm:>8.1f}"
                      f"   {2*r.b_cm:.1f} cm x {r.a_cm + CUELLO + r.c_cm:.1f} cm")
    lineas += ["", f"Cuello: {CUELLO} cm. Cortes laterales de b/2 bajo el cuello. Pie: {PIE} cm + clip."]
    ruta.write_text("\n".join(lineas), encoding="utf-8")
    print("\n".join(lineas))
    print(f"\n📝 Exportado: {ruta.resolve()}")


def pendientes(exp):
    return exp[exp["tiempo_s"].isna()]


def medidos(exp, con_deriva=False):
    m = exp[exp["tiempo_s"].notna()]
    return m[m["deriva_cm"].notna()] if con_deriva else m


def registrar(exp, id, tiempos, derivas=None, notas=""):
    i = exp.index[exp["id"] == id]
    if len(i) == 0:
        raise ValueError(f"No existe el diseño {id}")
    i = i[0]
    t = list(tiempos) + [np.nan] * (3 - len(tiempos))
    exp.loc[i, ["t1", "t2", "t3"]] = t[:3]
    exp.loc[i, "tiempo_s"] = round(float(np.nanmean(tiempos)), 3)
    if derivas is not None:
        d = list(derivas) + [np.nan] * (3 - len(derivas))
        exp.loc[i, ["d1", "d2", "d3"]] = d[:3]
        exp.loc[i, "deriva_cm"] = round(float(np.nanmean(derivas)), 1)
    if notas:
        exp.loc[i, "notas"] = notas
    print(f"✅ Diseño {id}: tiempo medio = {exp.loc[i, 'tiempo_s']:.2f} s"
          + (f", deriva media = {exp.loc[i, 'deriva_cm']:.0f} cm" if derivas is not None else ""))
    guardar(exp)


def mostrar(exp):
    cols = ["id", "ronda", "origen"] + VARS + ["tiempo_s", "deriva_cm", "notas"]
    if "b_cm" not in VARS:
        cols = [c for c in cols if c != "b_cm"]
    t = exp[cols].copy()
    if t["tiempo_s"].notna().any():
        t["mejor"] = np.where(t["tiempo_s"] == t["tiempo_s"].max(), "★", "")
    try:
        display(t.style.hide(axis="index").format(precision=2, na_rep="—"))
    except Exception:
        print(t.to_string(index=False))
    print(f"Medidos: {exp['tiempo_s'].notna().sum()} de {len(exp)}   ·   presupuesto: {PRESUPUESTO}")


def datos_entrenamiento(exp, salida="tiempo_s"):
    m = medidos(exp, con_deriva=(salida == "deriva_cm"))
    return a_unitario(m[VARS].to_numpy()), m[salida].to_numpy(float)


def todos_los_disenos():
    ejes = [np.arange(lo, hi + 1e-9, PASO) for lo, hi in zip(LIM_INF, LIM_SUP)]
    return np.array(np.meshgrid(*ejes, indexing="ij")).reshape(D, -1).T


def candidatos(exp):
    # Todos los diseños construibles (paso 0.5 cm) que el equipo aún no ha probado.
    X = todos_los_disenos()
    hechos = {tuple(np.round(r, 2)) for r in exp[VARS].to_numpy(float)}
    X = np.array([x for x in X if tuple(np.round(x, 2)) not in hechos])
    return X, a_unitario(X)


# --- Gráficas ------------------------------------------------------------------
def distancia_minima(U):
    # Menor distancia entre dos puntos del diseño (en [0,1]^D): entre más grande, mejor repartido.
    U = np.asarray(U, float)
    return min(np.linalg.norm(U[i] - U[k]) for i in range(len(U)) for k in range(i + 1, len(U)))


def _pares():
    return [(0, 1)] if D == 2 else [(0, 2), (0, 1), (1, 2)]


def _ejes_franjas(ax, n, i, j, etiquetas=True):
    for k in range(n + 1):
        ax.axhline(k / n, color=GRIS, lw=0.6); ax.axvline(k / n, color=GRIS, lw=0.6)
    centros = (np.arange(n) + 0.5) / n
    ax.set_xticks(centros); ax.set_yticks(centros)
    ax.set_xticklabels(range(n), fontsize=7); ax.set_yticklabels(range(n), fontsize=7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    if etiquetas:
        ax.set_xlabel(f"franja de {NOMBRE[VARS[i]]}"); ax.set_ylabel(f"franja de {NOMBRE[VARS[j]]}")


def dibujar_rejilla(n):
    # Muestra cómo queda dividido el espacio y a qué centímetros corresponde cada franja.
    pares = _pares()
    fig, axs = plt.subplots(1, len(pares), figsize=(4.6 * len(pares), 4.4))
    for ax, (i, j) in zip(np.atleast_1d(axs), pares):
        _ejes_franjas(ax, n, i, j)
        ax.set_title(f"{n} × {n} celdas")
    plt.tight_layout(); plt.show()
    for v, lo, hi in zip(VARS, LIM_INF, LIM_SUP):
        bordes = np.linspace(lo, hi, n + 1)
        print(f"{NOMBRE[v]:<20}: " + "  ".join(f"[{k}] {bordes[k]:.1f}–{bordes[k+1]:.1f}" for k in range(n)))
    ancho = (LIM_SUP - LIM_INF) / n
    if (ancho < PASO).any():
        print(f"⚠️ Algunas franjas miden menos de {PASO} cm: al redondear para construir, dos helicópteros "
              "podrían caer en la misma franja. Usen menos helicópteros o rangos más amplios.")


def verificar_lhs(U):
    U = np.asarray(U, float); n = len(U)
    if U.ndim != 2 or U.shape[1] != D:
        print(f"❌ U debe tener forma (n, {D}) y tiene forma {U.shape}"); return False
    ok = True
    if (U < 0).any() or (U >= 1).any():
        print("❌ Todos los valores de U deben estar en [0, 1)"); ok = False
    for j, v in enumerate(VARS):
        franjas = np.sort(np.floor(U[:, j] * n).astype(int))
        bien = np.array_equal(franjas, np.arange(n))
        print(f"{'✅' if bien else '❌'} {NOMBRE[v]}: franjas ocupadas {franjas.tolist()}"
              + ("" if bien else f"   ← cada franja 0..{n-1} debe aparecer exactamente una vez"))
        ok = ok and bien
    print(f"Distancia mínima entre helicópteros (escala [0,1]): {distancia_minima(U):.3f}")
    return ok


def probar_mi_hipercubo(funcion):
    # Prueba automática de la Opción A con varios tamaños y semillas.
    for n, d, s in [(5, D, 1), (8, D, 2), (10, 3, 3), (4, 1, 4)]:
        try:
            U = np.asarray(funcion(n, d, s), float)
        except Exception as err:
            print(f"❌ mi_hipercubo({n}, {d}, {s}) produjo un error: {err}"); return False
        if U.shape != (n, d):
            print(f"❌ Con n={n}, d={d} la forma debe ser {(n, d)} y es {U.shape}"); return False
        if (U < 0).any() or (U >= 1).any():
            print(f"❌ Con n={n}: hay valores fuera de [0, 1). ¿Dividieron entre n?"); return False
        for j in range(d):
            franjas = np.sort(np.floor(U[:, j] * n).astype(int))
            if not np.array_equal(franjas, np.arange(n)):
                print(f"❌ Con n={n}, columna {j}: las franjas ocupadas son {franjas.tolist()}; "
                      f"cada franja 0..{n-1} debe tener exactamente un punto. ¿Usaron una permutación?")
                return False
    U1, U2 = np.asarray(funcion(6, D, 1)), np.asarray(funcion(6, D, 2))
    if np.allclose(U1, U2):
        print("❌ Con semillas distintas da el mismo diseño: ¿usaron el generador rng?"); return False
    if not np.allclose(U1, np.asarray(funcion(6, D, 1))):
        print("⚠️ Con la misma semilla da diseños distintos: usen siempre rng (no np.random directamente).")
    print("✅ ¡Su función genera hipercubos latinos válidos!")
    return True


def construir_paso_a_paso(U):
    # Dibuja el hipercubo agregando un helicóptero a la vez, en cada proyección (filas).
    n = len(U); pares = _pares()
    pasos = list(range(n)) if n <= 8 else sorted(set(np.linspace(0, n - 1, 8).round().astype(int)))
    fig, axs = plt.subplots(len(pares), len(pasos), figsize=(2.5 * len(pasos), 2.6 * len(pares)), squeeze=False)
    for f, (i, j) in enumerate(pares):
        for c, k in enumerate(pasos):
            ax = axs[f, c]
            _ejes_franjas(ax, n, i, j, etiquetas=False)
            for q in range(k + 1):
                fx, fy = np.floor(U[q, i] * n) / n, np.floor(U[q, j] * n) / n
                ax.axvspan(fx, fx + 1 / n, color=TEAL, alpha=0.12, lw=0)
                ax.axhspan(fy, fy + 1 / n, color=TEAL, alpha=0.12, lw=0)
                ax.plot(U[q, i], U[q, j], "o", color=ROJO if q == k else VERDE, ms=7, mec="white")
            if f == 0:
                ax.set_title(f"helicóptero {k + 1}", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{VARS[j]} vs {VARS[i]}", fontsize=8)
    fig.suptitle("Construcción paso a paso (en rojo, el último helicóptero; sombreado: fila y columna ocupadas)",
                 weight="bold")
    plt.tight_layout(); plt.show()


def graficar_lhs(U):
    # El hipercubo terminado en cada proyección.
    n = len(U); pares = _pares()
    fig, axs = plt.subplots(1, len(pares), figsize=(4.8 * len(pares), 4.6))
    for ax, (i, j) in zip(np.atleast_1d(axs), pares):
        _ejes_franjas(ax, n, i, j)
        ax.plot(U[:, i], U[:, j], "o", color=VERDE, ms=10, mec="white")
        for q in range(n):
            ax.annotate(str(q + 1), (U[q, i], U[q, j]), xytext=(6, 6), textcoords="offset points", weight="bold")
        ax.set_title(f"Su hipercubo latino · d_min = {distancia_minima(U[:, [i, j]]):.3f}")
    plt.tight_layout(); plt.show()


def comparar_con_azar(U, intentos=2000):
    # ¿Qué tan bien repartido está su diseño frente a hipercubos latinos generados al azar (del mismo tipo)?
    U = np.asarray(U, float); n = len(U); rng = np.random.default_rng(0)
    centrado = np.allclose((U * n) % 1, 0.5)
    d = []
    for _ in range(intentos):
        P = np.column_stack([rng.permutation(n) for _ in VARS])
        d.append(distancia_minima((P + (0.5 if centrado else rng.random(P.shape))) / n))
    d = np.array(d); suyo = distancia_minima(U)
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(d, bins=30, color=GRIS, alpha=0.7)
    ax.axvline(suyo, color=ROJO, lw=2.5, label=f"su diseño: {suyo:.3f}")
    ax.axvline(d.max(), color=VERDE, lw=1.5, ls="--", label=f"mejor de {intentos} al azar: {d.max():.3f}")
    ax.set_xlabel("distancia mínima entre helicópteros (escala [0,1])"); ax.set_yticks([])
    ax.set_title("Su diseño frente a hipercubos latinos al azar"); ax.legend(); plt.tight_layout(); plt.show()
    print(f"Su diseño está mejor repartido que el {100 * (d < suyo).mean():.0f} % de los hipercubos al azar.")


def revisar_redondeo(X):
    # Tras redondear a 0.5 cm, ¿cada helicóptero sigue en una franja distinta?
    n = len(X); ok = True
    for j, v in enumerate(VARS):
        franjas = np.clip(np.floor((X[:, j] - LIM_INF[j]) / (LIM_SUP[j] - LIM_INF[j]) * n), 0, n - 1).astype(int)
        if len(set(franjas)) < n:
            print(f"⚠️ {NOMBRE[v]}: al redondear, dos helicópteros quedaron en la misma franja ({sorted(franjas.tolist())}).")
            ok = False
    if len({tuple(x) for x in X}) < n:
        print("⚠️ Hay helicópteros repetidos después de redondear."); ok = False
    print("✅ El redondeo conserva el hipercubo latino." if ok else
          "   Pueden seguir, o probar otra SEMILLA / menos helicópteros / rangos más amplios.")


def graficar_disenos(X):
    # Los helicópteros en centímetros, ya redondeados.
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    if "b_cm" in VARS:
        sc = ax.scatter(X[:, 0], X[:, -1], c=X[:, VARS.index("b_cm")], cmap="viridis", s=120, marker="s",
                        edgecolors="white")
        plt.colorbar(sc, ax=ax, label="ancho del aspa b (cm)")
    else:
        ax.plot(X[:, 0], X[:, -1], "s", color=VERDE, ms=10, mec="white")
    for k, x in enumerate(X):
        ax.annotate(str(k + 1), x[[0, -1]], xytext=(6, 6), textcoords="offset points", color=TINTA, weight="bold")
    ax.set_xlim(LIM_INF[0], LIM_SUP[0]); ax.set_ylim(LIM_INF[-1], LIM_SUP[-1])
    ax.set_xlabel("largo del aspa a (cm)"); ax.set_ylabel("largo del cuerpo c (cm)")
    ax.set_title(f"Diseño inicial en centímetros (redondeado a {PASO} cm)"); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.show()


# --- Ayudas para la sección 3 (solo gráficas y formato; los cálculos están en las celdas) ---
class FaltanDatos(Exception):
    pass


def requiere_datos(exp, minimo):
    n = len(medidos(exp))
    if n < minimo:
        raise FaltanDatos(f"⏳ Esta celda necesita al menos {minimo} helicóptero(s) medido(s) (tienen {n}). "
                          "Vuelvan a la sección 2.")


def _fijos(exp):
    # Valores de las otras variables en los cortes: los del mejor diseño medido (o el centro del rango).
    m = medidos(exp)
    if len(m):
        b = m.loc[m["tiempo_s"].idxmax()]
        return {v: float(b[v]) for v in VARS}
    return {v: (lo + hi) / 2 for v, lo, hi in zip(VARS, LIM_INF, LIM_SUP)}


def definir_corte(exp, variable="a_cm", n=150):
    # Un corte 1D del espacio: varía 'variable' y deja fijas las demás.
    fijos = _fijos(exp)
    j = VARS.index(variable)
    x = np.linspace(LIM_INF[j], LIM_SUP[j], n)
    X = np.tile([fijos[v] for v in VARS], (n, 1)).astype(float)
    X[:, j] = x
    texto = ", ".join(f"{v[0]} = {fijos[v]:.1f} cm" for v in VARS if v != variable)
    return {"X": X, "x": x, "var": variable, "j": j, "texto": texto}


def rejilla_2d(exp, n=30):
    # Rejilla en (a, c); si b es variable, se fija en el b del mejor diseño.
    ga = np.linspace(LIM_INF[0], LIM_SUP[0], n); gc = np.linspace(LIM_INF[-1], LIM_SUP[-1], n)
    AA, CC = np.meshgrid(ga, gc)
    fijos = _fijos(exp)
    cols = {"a_cm": AA.ravel(), "c_cm": CC.ravel()}
    if "b_cm" in VARS:
        cols["b_cm"] = np.full(AA.size, fijos["b_cm"])
    return AA, CC, np.column_stack([cols[v] for v in VARS])


def graficar_kernels():
    r = np.linspace(-3 * ELL["a_cm"], 3 * ELL["a_cm"], 300)
    X0 = np.zeros((1, D)); Xr = np.zeros((len(r), D)); Xr[:, 0] = r
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for tipo, c in zip(["rbf", "matern52", "matern32", "matern12"], [VERDE, TEAL, NARANJA, "#532D87"]):
        k = kernel(Xr, X0, tipo=tipo)[:, 0]
        ax.plot(r, k, color=c, lw=3.2 if tipo == KERNEL else 1.2, alpha=1 if tipo == KERNEL else 0.6,
                label=tipo + ("  ← elegido" if tipo == KERNEL else ""))
    ax.axvline(ELL["a_cm"], color=GRIS, ls=":"); ax.axvline(-ELL["a_cm"], color=GRIS, ls=":")
    ax.set_xlabel("diferencia en el largo del aspa  a − a′  (cm)"); ax.set_ylabel("k(x, x′)  [s²]")
    ax.set_title("Covarianza entre dos diseños según su distancia (líneas punteadas: ±ℓ)")
    ax.legend(); ax.grid(alpha=0.3); plt.tight_layout(); plt.show()


def _datos_en_corte(ax, corte, exp):
    # Dibuja los helicópteros medidos; más opacos cuanto más cerca están del corte.
    m = medidos(exp)
    if not len(m):
        return
    otros = [v for v in VARS if v != corte["var"]]
    fijos = _fijos(exp)
    dist = np.sqrt(sum(((m[v] - fijos[v]) / ELL[v]) ** 2 for v in otros)) if otros else np.zeros(len(m))
    alfa = np.clip(np.exp(-0.5 * dist.to_numpy() ** 2), 0.15, 1)
    for (_, r), a_ in zip(m.iterrows(), alfa):
        ax.plot(r[corte["var"]], r["tiempo_s"], "o", color=TINTA, ms=7, mec="white", alpha=a_, zorder=6)


def comparar_prior_posterior(corte, F_prior, F_post, m, mu_post, cov_post, exp):
    sd_prior = SIGMA_F
    sd_post = np.sqrt(np.maximum(np.diag(cov_post), 0))
    x = corte["x"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, F, mu, sd, t in [(axs[0], F_prior, np.full_like(x, m), np.full_like(x, sd_prior), "PRIOR: antes de ver los datos"),
                             (axs[1], F_post, mu_post, sd_post, "POSTERIOR: después de ver sus helicópteros")]:
        ax.fill_between(x, mu - 2 * sd, mu + 2 * sd, color=TEAL, alpha=0.22, lw=0, label="μ ± 2σ")
        for k in range(F.shape[1]):
            ax.plot(x, F[:, k], lw=1.1, alpha=0.85, color=plt.cm.tab10(k))
        ax.plot(x, mu, color=VERDE, lw=2.6, label="media μ")
        ax.set_title(t); ax.set_xlabel(f"{NOMBRE[corte['var']]} (cm)"); ax.grid(alpha=0.3)
    _datos_en_corte(axs[1], corte, exp)
    axs[0].set_ylabel("tiempo de vuelo (s)"); axs[0].legend(loc="upper left")
    fig.suptitle(f"Kernel {KERNEL}: funciones muestreadas en el corte  ({corte['texto']})  ·  "
                 "las mismas z en ambos paneles", weight="bold")
    plt.tight_layout(); plt.show()


def ver_prior(corte, F_prior, m, K_ss):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [1, 2.3]})
    x = corte["x"]
    im = axs[0].imshow(K_ss, cmap="Greens", extent=[x[0], x[-1], x[-1], x[0]])
    plt.colorbar(im, ax=axs[0], fraction=0.046); axs[0].set_title("Matriz K del corte  [s²]")
    axs[0].set_xlabel(f"{corte['var']} (cm)"); axs[0].set_ylabel(f"{corte['var']} (cm)")
    axs[1].fill_between(x, m - 2 * SIGMA_F, m + 2 * SIGMA_F, color=TEAL, alpha=0.2, lw=0, label="m ± 2σ_f")
    for k in range(F_prior.shape[1]):
        axs[1].plot(x, F_prior[:, k], lw=1.4, color=plt.cm.tab10(k))
    axs[1].axhline(m, color=VERDE, lw=2.4, label=f"media del prior m = {m:.2f} s")
    axs[1].set_title(f"{F_prior.shape[1]} funciones del prior · kernel {KERNEL}")
    axs[1].set_xlabel(f"{NOMBRE[corte['var']]} (cm)"); axs[1].set_ylabel("tiempo (s)")
    axs[1].legend(loc="upper left"); axs[1].grid(alpha=0.3)
    plt.tight_layout(); plt.show()


def graficar_superficies(Zs, titulos, AA, CC, exp=None, suptitle="", cmap="Greens", comun=True):
    fig, axs = plt.subplots(1, len(Zs), figsize=(4.4 * len(Zs), 3.9))
    axs = np.atleast_1d(axs)
    vmin = min(z.min() for z in Zs) if comun else None
    vmax = max(z.max() for z in Zs) if comun else None
    for ax, Z, t in zip(axs, Zs, titulos):
        im = ax.pcolormesh(AA, CC, Z.reshape(AA.shape), cmap=cmap, shading="auto", vmin=vmin, vmax=vmax)
        plt.colorbar(im, ax=ax, fraction=0.046)
        if exp is not None:
            m = medidos(exp); ax.scatter(m["a_cm"], m["c_cm"], c="white", edgecolors=TINTA, s=30, zorder=5)
        ax.set_title(t, fontsize=10); ax.set_xlabel("a (cm)"); ax.set_ylabel("c (cm)")
    fig.suptitle(suptitle, weight="bold"); plt.tight_layout(); plt.show()


def _tabla(M, filas, cols, dec=3):
    return pd.DataFrame(np.round(M, dec), index=filas, columns=cols)


def explicar_calculos(ids, X, y, m, K, Ky, L, alpha, x_star, k_star, mu_star, var_star, pesos):
    nombres = [f"h{int(i)}" for i in ids]
    print("PASO 1 · Datos  (X en cm, y en s)")
    display(pd.DataFrame(np.c_[X, y], index=nombres, columns=VARS + ["y = tiempo"]).round(3))
    print(f"         media del prior  m = promedio(y) = {m:.3f} s\n")
    print(f"PASO 2 · K = k(X, X)   (matriz {len(y)}×{len(y)}: covarianza entre cada par de helicópteros)")
    display(_tabla(K, nombres, nombres))
    print(f"PASO 3 · K_y = K + σ_n² I   (σ_n² = {SIGMA_N**2:.4f} s² en la diagonal: el ruido de medición)")
    print("PASO 4 · Cholesky: K_y = L Lᵀ   (L triangular inferior; así nunca invertimos K_y directamente)")
    display(_tabla(L, nombres, nombres))
    print("PASO 5 · α = K_y⁻¹ (y − m)   resolviendo  L u = y − m  y luego  Lᵀ α = u")
    display(_tabla(alpha[:, None], nombres, ["α"]))
    print("PASO 6 · k* = k(X, x*)   (covarianza de cada helicóptero con el diseño nuevo x* = "
          + ", ".join(f"{v[0]}={x_star[0, j]:.1f}" for j, v in enumerate(VARS)) + ")")
    display(_tabla(k_star, nombres, ["k*"]))
    print(f"PASO 7 · μ* = m + k*ᵀ α = {m:.3f} + ({(k_star.T @ alpha).item():+.3f}) = {mu_star:.3f} s")
    print(f"PASO 8 · σ*² = k(x*, x*) − vᵀv  con  L v = k*  ->  {SIGMA_F**2:.4f} − {SIGMA_F**2 - var_star:.4f} = "
          f"{var_star:.4f} s²   (σ* = {np.sqrt(max(var_star, 0)):.3f} s)")
    print(f"\n➜ PREDICCIÓN para x*:  {mu_star:.2f} ± {2*np.sqrt(max(var_star,0)):.2f} s  (μ* ± 2σ*)")

    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1, 1, 1.3]})
    for ax, M, t in [(axs[0], K, "K  (paso 2)"), (axs[1], Ky, "K_y = K + σ_n² I  (paso 3)")]:
        im = ax.imshow(M, cmap="Greens", vmin=0); plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_xticks(range(len(y)), nombres, rotation=90, fontsize=7)
        ax.set_yticks(range(len(y)), nombres, fontsize=7); ax.set_title(t)
    colores = [VERDE if w >= 0 else ROJO for w in pesos]
    axs[2].bar(nombres, pesos, color=colores)
    axs[2].set_title("Peso de cada helicóptero en la predicción\nμ* = m + Σ wᵢ (yᵢ − m),   w = K_y⁻¹ k*")
    axs[2].tick_params(axis="x", rotation=90, labelsize=7); axs[2].axhline(0, color=TINTA, lw=0.8)
    axs[2].grid(alpha=0.3, axis="y")
    plt.tight_layout(); plt.show()


def cortes_adquisicion(gp, exp, X_elegidos, mejor, xi, adquisicion=None, n=200):
    # Para cada diseño elegido: un corte 1D por variable que pasa por él.
    # Arriba: tiempo predicho (μ ± 2σ) y datos. Abajo: la EI y sus dos términos.
    m = medidos(exp)
    ls_cm = np.atleast_1d(gp.kernel_.k1.k2.length_scale) * (LIM_SUP - LIM_INF)
    for k, x0 in enumerate(np.atleast_2d(np.asarray(X_elegidos, float))):
        fig, axs = plt.subplots(2, D, figsize=(5.3 * D, 5.6), sharex="col", squeeze=False,
                                gridspec_kw={"height_ratios": [1.6, 1]})
        for j, v in enumerate(VARS):
            xs = np.linspace(LIM_INF[j], LIM_SUP[j], n)
            Xs = np.tile(x0, (n, 1)); Xs[:, j] = xs
            Xsn = a_unitario(Xs)
            mu, sd = gp.predict(Xsn, return_std=True)
            otros = [i for i in range(D) if i != j]
            ax = axs[0, j]
            ax.fill_between(xs, mu - 2 * sd, mu + 2 * sd, color=TEAL, alpha=0.25, lw=0, label="μ ± 2σ")
            ax.plot(xs, mu, color=VERDE, lw=2.2, label="media μ")
            ax.axhline(mejor, color=NARANJA, ls=":", lw=1.6, label=f"t⁺ = {mejor:.2f} s (mejor actual)")
            if len(m):
                P = m[VARS].to_numpy(float)
                dist = (np.sqrt((((P[:, otros] - x0[otros]) / ls_cm[otros]) ** 2).sum(1))
                        if otros else np.zeros(len(P)))
                for p_, t_, a_ in zip(P[:, j], m["tiempo_s"], np.clip(np.exp(-0.5 * dist**2), 0.12, 1)):
                    ax.plot(p_, t_, "o", color=TINTA, ms=7, mec="white", alpha=a_, zorder=5)
            ax.axvline(x0[j], color=ROJO, lw=1.3)
            ax.set_title(f"Corte en {NOMBRE[v]}" + (" (" + ", ".join(f"{VARS[i][0]} = {x0[i]:.1f}" for i in otros) + ")"
                                                     if otros else ""), fontsize=10)
            ax.grid(alpha=0.3)
            ax2 = axs[1, j]
            if adquisicion is None:
                sd_ = np.maximum(sd, 1e-9); z = (mu - mejor - xi) / sd_
                explotar = (mu - mejor - xi) * norm.cdf(z)
                explorar = sd_ * norm.pdf(z)
                curva = explotar + explorar
                ax2.fill_between(xs, 0, curva, color=NARANJA, alpha=0.35, lw=0)
                ax2.plot(xs, curva, color=NARANJA, lw=2.2, label="EI = explotación + exploración")
                ax2.plot(xs, explotar, color=VERDE, ls="--", lw=1.3, label="explotación (μ − t⁺ − ξ)Φ(z)")
                ax2.plot(xs, explorar, color="#532D87", ls="--", lw=1.3, label="exploración σφ(z)")
            else:
                curva = adquisicion(Xsn, mu, sd)
                ax2.fill_between(xs, 0, curva, color=NARANJA, alpha=0.35, lw=0)
                ax2.plot(xs, curva, color=NARANJA, lw=2.2, label="adquisición")
            ax2.axhline(0, color=TINTA, lw=0.6)
            ax2.axvline(x0[j], color=ROJO, lw=1.3)
            ax2.plot(x0[j], np.interp(x0[j], xs, curva), "v", color=ROJO, ms=10, zorder=6)
            ax2.set_xlabel(f"{NOMBRE[v]} (cm)"); ax2.grid(alpha=0.3)
        axs[0, 0].set_ylabel("tiempo de vuelo (s)"); axs[1, 0].set_ylabel("adquisición")
        axs[0, 0].legend(fontsize=8, loc="lower left"); axs[1, 0].legend(fontsize=7.5, loc="upper left")
        fig.suptitle(f"Siguiente diseño {k + 1}: " + ", ".join(f"{v[0]} = {x0[i]:.1f} cm" for i, v in enumerate(VARS))
                     + ("   ·   (elegido tras la penalización local del diseño anterior)" if k > 0 else "")
                     + "\nLínea roja: el diseño elegido. Puntos: helicópteros medidos (más opacos = más cerca del corte)",
                     weight="bold", fontsize=11)
        plt.tight_layout(); plt.show()


def ver_muestras(gp, exp, variable="a_cm", n_muestras=5):
    # En cada ronda: funciones del posterior del GP ajustado (scikit-learn) en un corte.
    if gp is None:
        return
    corte = definir_corte(exp, variable)
    Xn = a_unitario(corte["X"])
    mu, sd = gp.predict(Xn, return_std=True)
    F = gp.sample_y(Xn, n_muestras, random_state=0)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.fill_between(corte["x"], mu - 2 * sd, mu + 2 * sd, color=TEAL, alpha=0.22, lw=0)
    for k in range(n_muestras):
        ax.plot(corte["x"], F[:, k], lw=1, color=plt.cm.tab10(k))
    ax.plot(corte["x"], mu, color=VERDE, lw=2.5)
    ELL_ = {v: l for v, l in zip(VARS, np.atleast_1d(gp.kernel_.k1.k2.length_scale) * (LIM_SUP - LIM_INF))}
    m = medidos(exp); otros = [v for v in VARS if v != variable]; fijos = _fijos(exp)
    dist = np.sqrt(sum(((m[v] - fijos[v]) / ELL_[v]) ** 2 for v in otros)) if otros else np.zeros(len(m))
    for (_, r), a_ in zip(m.iterrows(), np.clip(np.exp(-0.5 * np.asarray(dist) ** 2), 0.15, 1)):
        ax.plot(r[variable], r["tiempo_s"], "o", color=TINTA, ms=7, mec="white", alpha=a_)
    ax.set_xlabel(f"{NOMBRE[variable]} (cm)"); ax.set_ylabel("tiempo (s)"); ax.grid(alpha=0.3)
    ax.set_title(f"Funciones del posterior (corte: {corte['texto']})"); plt.tight_layout(); plt.show()


def _rejilla_corte(exp):
    # Rejilla 2D en (a, c); si b es variable, se fija en el b del mejor diseño medido.
    ga = np.linspace(LIM_INF[0], LIM_SUP[0], 90); gc = np.linspace(LIM_INF[-1], LIM_SUP[-1], 90)
    AA, CC = np.meshgrid(ga, gc)
    cols = {"a_cm": AA.ravel(), "c_cm": CC.ravel()}
    b_corte = None
    if "b_cm" in VARS:
        m = medidos(exp)
        b_corte = float(m.loc[m["tiempo_s"].idxmax(), "b_cm"]) if len(m) else sum(VARIABLES["b_cm"]) / 2
        cols["b_cm"] = np.full(AA.size, b_corte)
    P = np.column_stack([cols[v] for v in VARS])
    return AA, CC, a_unitario(P), b_corte


def _puntos(ax, exp, siguientes=None):
    m = medidos(exp)
    for org, mk in (("LHS", "s"), ("BO", "o"), ("manual", "^")):
        s = m[m["origen"] == org]
        if len(s) or org != "manual":
            ax.scatter(s["a_cm"], s["c_cm"], marker=mk, c="white", edgecolors=TINTA, s=45, label=org, zorder=4)
    if len(m):
        b = m.loc[m["tiempo_s"].idxmax()]
        ax.scatter(b["a_cm"], b["c_cm"], marker="*", c=NARANJA, edgecolors=TINTA, s=260, zorder=5, label="mejor")
    if siguientes is not None:
        for k, x in enumerate(np.atleast_2d(siguientes)):
            d = dict(zip(VARS, x))
            ax.scatter(d["a_cm"], d["c_cm"], marker="X", c=ROJO, edgecolors="white", s=180, zorder=6,
                       label="siguiente" if k == 0 else None)
    ax.set_xlabel("largo del aspa a (cm)"); ax.set_ylabel("largo del cuerpo c (cm)")


def mapas(paneles, exp, siguientes=None, titulo=""):
    # paneles: lista de (Z sobre la rejilla, título, colormap)
    AA, CC, _, b_corte = _rejilla_corte(exp)
    fig, axs = plt.subplots(1, len(paneles), figsize=(5.4 * len(paneles), 4.4))
    axs = np.atleast_1d(axs)
    for ax, (Z, t, cm) in zip(axs, paneles):
        im = ax.pcolormesh(AA, CC, Z.reshape(AA.shape), cmap=cm, shading="auto")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        _puntos(ax, exp, siguientes)
        ax.set_title(t)
    axs[0].legend(loc="lower right", fontsize=8)
    if b_corte is not None:
        titulo += f"   (corte con b = {b_corte:.1f} cm)"
    fig.suptitle(titulo, weight="bold"); plt.tight_layout(); plt.show()


def progreso(exp):
    m = medidos(exp).sort_values("id")
    n = np.arange(1, len(m) + 1)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(n, m["tiempo_s"].cummax(), color=VERDE, lw=2.5, label="mejor hasta ahora")
    for org, c, mk in (("LHS", GRIS, "s"), ("BO", TEAL, "o"), ("manual", NARANJA, "^")):
        s = m["origen"].to_numpy() == org
        if s.any() or org != "manual":
            ax.scatter(n[s], m["tiempo_s"].to_numpy()[s], c=c, marker=mk, s=40, label=org, zorder=3)
    ax.axvline((m["origen"] == "LHS").sum() + 0.5, color=TINTA, ls=":", lw=1)
    ax.set_xlabel("helicópteros medidos"); ax.set_ylabel("tiempo de vuelo (s)")
    ax.set_title(f"Progreso de {EQUIPO}"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.show()


# --- Plantillas imprimibles 1:1 ---------------------------------------------------
def _dibujar(ax, x0, y0, a, b, c, etiqueta):
    W, H = 2 * b, a + CUELLO + c
    corte = dict(color="black", lw=1.1)
    pl = dict(color=VERDE, lw=1.0, ls=(0, (4, 3)))
    yr, yc = y0 - a, y0 - a - CUELLO
    ax.plot([x0, x0 + W, x0 + W, x0, x0], [y0, y0, y0 - H, y0 - H, y0], **corte)
    ax.plot([x0 + b, x0 + b], [y0, yr], **corte)
    ax.plot([x0, x0 + b / 2], [yc, yc], **corte); ax.plot([x0 + W - b / 2, x0 + W], [yc, yc], **corte)
    ax.plot([x0, x0 + W], [yr, yr], **pl)
    ax.plot([x0 + b / 2] * 2, [yc, y0 - H], **pl); ax.plot([x0 + W - b / 2] * 2, [yc, y0 - H], **pl)
    ax.plot([x0 + b / 2, x0 + W - b / 2], [y0 - H + PIE] * 2, **pl)
    s = dict(ha="center", va="center", fontsize=7)
    ax.text(x0 + b / 2, y0 - a / 2, "ASPA A\ndoblar hacia\nadelante", **s)
    ax.text(x0 + 1.5 * b, y0 - a / 2, "ASPA B\ndoblar hacia\natrás", **s)
    ax.text(x0 + b, yr - CUELLO / 2, "cuello", **s)
    ax.text(x0 + b, yc - c / 2, "cuerpo\n(laterales\nhacia adentro)", **s)
    ax.text(x0 + b, y0 - H + PIE / 2, "clip", **s)
    ax.text(x0, y0 + 0.9, etiqueta, fontsize=9, weight="bold", color=VERDE)
    ax.text(x0, y0 + 0.3, f"a = {a:.1f}   b = {b:.1f}   c = {c:.1f} cm", fontsize=7.5)


def _pdf_plantillas(tabla, ruta, titulo, papel=(21.59, 27.94), ver=True, bajar=None):
    # Genera el PDF imprimible (1:1, hoja carta) para las filas de 'tabla' (columnas a_cm, b_cm, c_cm, id),
    # muestra una vista previa en el notebook y, en Colab, lo descarga para imprimir.
    import io, base64
    from IPython.display import HTML
    bajar = globals().get("DESCARGAR_AUTOMATICO", True) if bajar is None else bajar
    pw, ph = papel
    previas = []
    with PdfPages(ruta) as pdf:
        i = 0
        while i < len(tabla):
            fig = plt.figure(figsize=(pw / 2.54, ph / 2.54))
            ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, pw); ax.set_ylim(0, ph); ax.axis("off")
            x = 1.0
            while i < len(tabla):
                r = tabla.iloc[i]
                if x + 2 * r.b_cm > pw - 1.0 and x > 1.0:
                    break
                _dibujar(ax, x, ph - 2.6, r.a_cm, r.b_cm, r.c_cm, titulo(r))
                x += 2 * r.b_cm + 1.0; i += 1
            ax.plot([1, 6], [0.9, 0.9], color="black", lw=1.5)
            ax.text(6.3, 0.9, "<- debe medir 5 cm (imprimir al 100 %)", va="center", fontsize=7)
            ax.text(pw - 1, 0.9, "— corte   - - pliegue", ha="right", va="center", fontsize=7, color=VERDE)
            pdf.savefig(fig)
            if ver:
                buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=38); previas.append(base64.b64encode(buf.getvalue()).decode())
            plt.close(fig)
    print(f"🖨️  PDF para imprimir ({len(tabla)} helicóptero(s), {len(previas) or '?'} hoja(s)): {Path(ruta).resolve()}")
    print("    Impriman al 100 % (sin «ajustar a la página»). Sin impresora: dibújenlas con regla usando la hoja de corte.")
    if previas:
        display(HTML("".join(f'<img src="data:image/png;base64,{p}" style="width:230px;margin:4px;border:1px solid #bbb">'
                             for p in previas)))
    if bajar and EN_COLAB:
        descargar(ruta)


def plantillas(exp, ronda, ver=True, bajar=None):
    # PDF de las plantillas de una ronda de sus experimentos.
    sel = exp[exp["ronda"] == ronda]
    if not len(sel):
        print(f"No hay diseños en la ronda {ronda}."); return
    ruta = Path(f"plantillas_{EQUIPO}_ronda_{ronda}.pdf")
    _pdf_plantillas(sel, ruta, lambda r: f"{EQUIPO} · diseño {int(r.id)} · ronda {ronda}", ver=ver, bajar=bajar)
    return ruta


def _leer_disenos(disenos):
    # Acepta: lista de diccionarios [{"a_cm": 9, "c_cm": 8}, ...], lista de tuplas (a, c) o (a, b, c),
    # o un DataFrame con columnas a_cm, c_cm (y b_cm). Devuelve una tabla con a_cm, b_cm, c_cm.
    if isinstance(disenos, pd.DataFrame):
        filas = disenos.to_dict("records")
    elif isinstance(disenos, dict):
        filas = [disenos]
    else:
        filas = []
        for d in disenos:
            if isinstance(d, dict):
                filas.append(d)
            elif len(d) == 2:
                filas.append({"a_cm": d[0], "c_cm": d[1]})
            elif len(d) == 3:
                filas.append({"a_cm": d[0], "b_cm": d[1], "c_cm": d[2]})
            else:
                raise ValueError(f"No entiendo el diseño {d}: usen (a, c), (a, b, c) o un diccionario.")
    t = []
    for k, f in enumerate(filas, 1):
        b = f.get("b_cm", B_FIJO)
        if f.get("a_cm") is None or f.get("c_cm") is None or b is None:
            raise ValueError(f"Al diseño {k} le falta a_cm, c_cm o b_cm (o definan B_FIJO en la sección 0).")
        t.append({"a_cm": float(f["a_cm"]), "b_cm": float(b), "c_cm": float(f["c_cm"])})
    t = pd.DataFrame(t)
    h = CUELLO if CUELLO is not None else 0
    malos = t[(2 * t.b_cm > 19.5) | (t.a_cm + h + t.c_cm > 24.5) | (t[["a_cm", "b_cm", "c_cm"]] <= 0).any(axis=1)]
    if len(malos):
        raise ValueError("Estos diseños no caben en una hoja carta (2b ≤ 19.5 y a + h + c ≤ 24.5 cm):\n"
                         + malos.to_string())
    return t


def imprimir_disenos(disenos, nombre="prototipos", ver=True, bajar=None):
    # PDF imprimible de cualquier lista de diseños (por ejemplo, prototipos). NO los agrega a sus experimentos.
    t = _leer_disenos(disenos)
    t["id"] = range(1, len(t) + 1)
    ruta = Path(f"plantillas_{EQUIPO}_{nombre}.pdf")
    _pdf_plantillas(t, ruta, lambda r: f"{EQUIPO} · {nombre} {int(r.id)}", ver=ver, bajar=bajar)
    return t


def agregar_disenos(exp, disenos, origen="manual"):
    # Agrega a sus experimentos diseños elegidos por ustedes (una ronda nueva) y genera TXT y PDF para imprimir.
    t = _leer_disenos(disenos)
    X = t[VARS].to_numpy(float)
    fuera = [(k + 1, v) for k, x in enumerate(X) for j, v in enumerate(VARS)
             if not (LIM_INF[j] - 1e-9 <= x[j] <= LIM_SUP[j] + 1e-9)]
    if fuera:
        print("⚠️ Algunos valores están fuera de sus RANGOS (el GP los usa igual, pero no sugerirá diseños fuera de ellos): "
              + ", ".join(f"diseño {k}: {v}" for k, v in fuera))
    if len(exp) + len(t) > PRESUPUESTO:
        print(f"⚠️ Con estos diseños superan el PRESUPUESTO de {PRESUPUESTO} helicópteros.")
    ronda = int(exp["ronda"].max()) + 1 if len(exp) else 0
    nuevos = nueva_tabla(X, ronda, origen, exp)
    exp = pd.concat([exp, nuevos], ignore_index=True)
    print(f"Ronda {ronda} ({origen}): " + "; ".join(
        f"diseño {int(r.id)}: " + ", ".join(f"{v[0]}={r[v]:.1f}" for v in VARS) for _, r in nuevos.iterrows()))
    guardar(exp); exportar_txt(exp, ronda); plantillas(exp, ronda)
    return exp


# --- Validar la configuración de la sección 0 y fijar el espacio de diseño ---
_validar_rangos()
VARIABLES = {v: tuple(float(x) for x in RANGOS[v]) for v in ("a_cm", "b_cm", "c_cm") if v in RANGOS}
VARS = list(VARIABLES)
D = len(VARS)
LIM_INF = np.array([VARIABLES[v][0] for v in VARS])
LIM_SUP = np.array([VARIABLES[v][1] for v in VARS])
print(f"Listo. Equipo: {EQUIPO} · variables: {', '.join(NOMBRE[v] for v in VARS)}"
      + ("" if "b_cm" in VARS else f" · b fijo = {B_FIJO} cm")
      + " · rangos: " + ", ".join(f"{v[0]} ∈ [{lo:g}, {hi:g}] cm" for v, (lo, hi) in VARIABLES.items()))
if ARCHIVO.exists():
    print(f"Ya existe {ARCHIVO}: en la sección 1 pueden cargarlo en lugar de crear un diseño nuevo.")
""")

# ---------------------------------------------------------------------------
md(r"""
### 0.1 Imprimir plantillas de diseños que ustedes escriban ✏️
En cualquier momento pueden **escribir diseños y obtener el PDF para imprimir**. Por ejemplo, prototipos de prueba
para decidir sus rangos. Cada diseño puede ir como `(a, c)`, como `(a, b, c)` si `b` es variable, o como diccionario.
El PDF se muestra aquí abajo y se descarga para imprimir.

* `imprimir_disenos([...])`: solo genera el PDF; **no** los agrega a sus experimentos.
* `agregar_disenos(exp, [...])`: los agrega como una **ronda nueva** de sus experimentos (después de la sección 1),
  con su hoja de corte y su PDF. Sirve, por ejemplo, para un helicóptero que quieran probar por intuición.
""")
code(r"""
# ✏️ Quiten el '#' y escriban sus diseños (en cm):
# imprimir_disenos([(8, 7), (11, 6)], nombre="prototipos")
""")

# ---------------------------------------------------------------------------
md(r"""
## 1. Diseño inicial: el hipercubo latino ✏️

Todavía no sabemos nada de la función *tiempo de vuelo*: lo mejor es **repartir** los primeros
helicópteros por todo el espacio que definieron en `RANGOS`. Un **hipercubo latino** (LHS) de $n$ puntos cumple:

> Cada eje se divide en $n$ franjas iguales y **cada franja de cada variable contiene exactamente un punto**.

Es como poner $n$ **torres en un tablero de ajedrez** de $n\times n$ sin que se ataquen. En la escala $[0,1]$:

$$U_{ij} = \frac{\pi_j(i) + u_{ij}}{n},\qquad \pi_j \text{ una permutación aleatoria de } \{0,\dots,n-1\},\quad u_{ij}\sim\mathcal U[0,1)$$

y después se pasa a centímetros con $x_{ij} = \text{mín}_j + U_{ij}\,(\text{máx}_j - \text{mín}_j)$.

Hay **dos caminos**; elijan uno (o hagan los dos y comparen):
* **Opción A:** programar su propia función de hipercubo latino (1.2).
* **Opción B:** usar una función que, con los rangos que ustedes pusieron, les entrega el hipercubo (1.3).

### 1.1 Tamaño del diseño ✏️
* `N0`: cuántos helicópteros tendrá el diseño inicial (y, por lo tanto, cuántas franjas por eje). La regla
  práctica es $N_0\approx 10\,d$, pero el papel y el tiempo cuestan: decidan cuántos pueden construir sin gastar todo el `PRESUPUESTO`.
* `SEMILLA`: un número entero; cada equipo uno distinto.
""")
code(r"""
N0 = None        # ✏️ número de helicópteros del diseño inicial
SEMILLA = None   # ✏️ un número entero

completar(N0=N0, SEMILLA=SEMILLA)
dibujar_rejilla(N0)
""")

md(r"""
### 1.2 Opción A: programen su propio hipercubo latino ✏️
Completen la función. Para **cada columna** $j$ (cada variable):
1. Sorteen en qué franja cae cada punto: una **permutación** aleatoria de $0,1,\dots,n-1$.
   *Pista:* `rng.permutation(n)`.
2. Sorteen **dónde** cae cada punto dentro de su franja: $n$ números aleatorios en $[0,1)$.
   *Pista:* `rng.random(n)`.
3. Combínenlos con la fórmula de arriba y guárdenlo en la columna `U[:, j]`.

La función devuelve una matriz de forma `(n, d)` con valores en $[0,1)$. La celda la **prueba** automáticamente.
""")
code(r"""
def mi_hipercubo(n, d, semilla):
    rng = np.random.default_rng(semilla)
    U = np.zeros((n, d))
    for j in range(d):
        # ✏️ 1) franjas: una permutación aleatoria de 0, 1, ..., n-1
        # ✏️ 2) posiciones: n números aleatorios en [0, 1)
        # ✏️ 3) U[:, j] = ...
        pass
    return U


probar_mi_hipercubo(mi_hipercubo)
""")
md(r"""
<details>
<summary>💡 ¿Atascados? Hagan clic para ver una solución (¡inténtenlo primero!)</summary>

```python
def mi_hipercubo(n, d, semilla):
    rng = np.random.default_rng(semilla)
    U = np.zeros((n, d))
    for j in range(d):
        franjas = rng.permutation(n)        # en qué franja cae cada punto
        posiciones = rng.random(n)          # dónde cae dentro de su franja
        U[:, j] = (franjas + posiciones) / n
    return U
```
</details>
""")

md(r"""
### 1.3 Opción B: una función que usa sus rangos
`hipercubo_latino(n, rangos, semilla)` recibe **sus** `RANGOS` (de la sección 0) y devuelve los $n$ diseños
**en centímetros** y la matriz $U$ en $[0,1]$. Por dentro usa `scipy.stats.qmc.LatinHypercube`, que hace lo mismo que la Opción A.
""")
code(r"""
def hipercubo_latino(n, rangos, semilla=None):
    variables = [v for v in ("a_cm", "b_cm", "c_cm") if v in rangos]
    minimos = np.array([rangos[v][0] for v in variables], float)
    maximos = np.array([rangos[v][1] for v in variables], float)
    U = qmc.LatinHypercube(d=len(variables), seed=semilla).random(n)   # en [0,1)^d
    X = qmc.scale(U, minimos, maximos)                                  # a sus rangos, en cm
    return pd.DataFrame(X, columns=variables, index=pd.RangeIndex(1, n + 1, name="helicóptero")), U


# Pruébenla con SUS rangos:
# disenos, U_b = hipercubo_latino(N0, RANGOS, SEMILLA)
# disenos
""")

md(r"""
### 1.4 Generar su diseño y **verlo** ✏️
Elijan el método. El notebook verifica la regla del LHS y lo dibuja: primero **paso a paso**, un helicóptero a la vez
(fila y columna ocupadas quedan sombreadas), y luego el hipercubo terminado en todas las proyecciones.
""")
code(r"""
METODO = None    # ✏️ "propio" (Opción A) o "biblioteca" (Opción B)

completar(N0=N0, SEMILLA=SEMILLA, METODO=METODO)
if METODO == "propio":
    U = np.asarray(mi_hipercubo(N0, D, SEMILLA), float)
elif METODO == "biblioteca":
    _, U = hipercubo_latino(N0, VARIABLES, SEMILLA)
else:
    raise ConfiguracionIncompleta('METODO debe ser "propio" o "biblioteca"')

print(pd.DataFrame(U.round(3), columns=VARS, index=pd.RangeIndex(1, N0 + 1, name="helicóptero")))
verificar_lhs(U)
construir_paso_a_paso(U)
graficar_lhs(U)
""")

md(r"""
### 1.5 ¿Qué tan bien repartido está?
La **distancia mínima** $d_{\min}$ entre dos helicópteros mide qué tan bien cubre el espacio el diseño.
Si dos quedan muy cerca, uno de ellos aporta poca información nueva. Comparen su diseño con 2000 hipercubos al azar:
""")
code(r"""
comparar_con_azar(U)
""")
md(r"""
**Reto maximin ✏️:** todo hipercubo latino cumple la regla, pero no todos reparten igual de bien.
Escriban un ciclo que pruebe **muchas semillas** con su método, calcule `distancia_minima(U)` para cada una
y se quede con la semilla de **mayor** $d_{\min}$. Luego pongan esa `SEMILLA` en 1.1 y vuelvan a ejecutar 1.4 y 1.5.
""")
code(r"""
# ✏️ Reto maximin: su código aquí

""")
md(r"""
<details>
<summary>💡 Ver una solución</summary>

```python
mejor_semilla, mejor_d = None, -1.0
for s in range(1000):
    U_prueba = mi_hipercubo(N0, D, s)          # o: hipercubo_latino(N0, VARIABLES, s)[1]
    d = distancia_minima(U_prueba)
    if d > mejor_d:
        mejor_semilla, mejor_d = s, d
print(mejor_semilla, mejor_d)
```
</details>

**Para pensar:** ¿por qué un hipercubo con todos los puntos sobre la diagonal cumple la regla y, sin embargo, es un mal diseño?
""")

md(r"""
### 1.6 Pasar a centímetros, redondear y exportar
Escalan $U$ a sus rangos y redondean a 0.5 cm, la precisión con la que se puede cortar. El redondeo elige el múltiplo
de 0.5 cm más cercano **dentro de la misma franja**, para no romper el hipercubo.
""")
code(r"""
X0 = LIM_INF + U * (LIM_SUP - LIM_INF)    # de [0,1] a sus rangos, en cm
X0 = redondear_en_franja(X0)               # al múltiplo de 0.5 cm más cercano dentro de su franja
revisar_redondeo(X0)
graficar_disenos(X0)

exp = nueva_tabla(X0, ronda=0, origen="LHS")
guardar(exp)                 # experimentos_<equipo>.csv  (se abre en Excel / Google Sheets)
exportar_txt(exp, ronda=0)   # disenos_<equipo>_ronda_0.txt  (hoja de corte)
plantillas(exp, ronda=0)     # plantillas_<equipo>_ronda_0.pdf: vista previa aquí y descarga para imprimir

# ¿Se reinició la sesión? En lugar de todo lo anterior, recuperen su trabajo con:
# exp = cargar()             # si usan Drive
# exp = subir_csv()          # si no usan Drive y tienen el CSV descargado
""")

# ---------------------------------------------------------------------------
md(r"""
## 2. Construir, lanzar y registrar ✏️

**Construcción** (con la plantilla o dibujando con regla según la hoja de corte):
1. Recortar el contorno y el corte central entre las aspas.
2. Cortes laterales de $b/2$ bajo el cuello; doblar los laterales del cuerpo hacia adentro.
3. Doblar el pie 1.5 cm y poner el clip. Aspa A hacia adelante, aspa B hacia atrás (90°).

**Medición**
* Un lanzamiento de práctica, luego **3 lanzamientos** desde 2.5 m, con las aspas horizontales y sin impulso.
* ⏱️ tiempo: desde que se suelta hasta que toca el piso. 📏 deriva: distancia desde la marca ✕ del piso.
* Si no gira o cae dando tumbos, regístrenlo igual (y anótenlo en `notas`).

**Registro:** una línea por helicóptero, con los **3 tiempos** (s) y las **3 derivas** (cm).
También pueden editar el CSV en Excel/Sheets y luego ejecutar `exp = cargar()`.
""")
code(r"""
# ✏️ Quiten el '#' y escriban sus mediciones (una línea por helicóptero):
# registrar(exp, 1, tiempos=[2.31, 2.45, 2.38], derivas=[20, 35, 18])
# registrar(exp, 2, tiempos=[1.90, 1.85, 1.97], derivas=[41, 30, 52], notas="giró tarde")

mostrar(exp)
""")

# ---------------------------------------------------------------------------
md(r"""
## 3. El modelo: un Proceso Gaussiano, paso a paso

Un GP es una distribución de probabilidad **sobre funciones**:
$$t(\mathbf{x}) \sim \mathcal{GP}\big(m,\ k(\mathbf{x},\mathbf{x}')\big)$$

* $m$: la **media** (aquí, una constante: el tiempo promedio).
* $k(\mathbf{x},\mathbf{x}')$: el **kernel**, la covarianza entre los tiempos de dos diseños. Si dos helicópteros
  se parecen, sus tiempos también deberían parecerse.

En esta sección **ustedes** eligen el kernel, ven funciones del **prior**, hacen **a mano** los cálculos
con sus datos y ven funciones del **posterior**. Al final comprobamos que scikit-learn hace exactamente lo mismo.

### 3.1 Elegir el kernel ✏️
Con $r = \sqrt{\sum_j \big((x_j - x'_j)/\ell_j\big)^2}$ (distancia medida en longitudes de escala):

| kernel | fórmula $k/\sigma_f^2$ | funciones que produce |
|---|---|---|
| `rbf` | $e^{-r^2/2}$ | muy suaves |
| `matern52` | $(1+\sqrt5 r+\tfrac53 r^2)\,e^{-\sqrt5 r}$ | suaves (la opción por defecto en BO) |
| `matern32` | $(1+\sqrt3 r)\,e^{-\sqrt3 r}$ | algo rugosas |
| `matern12` | $e^{-r}$ | muy rugosas |

**Hiperparámetros**, en unidades físicas:
* $\ell_j$ (cm): cuánto hay que cambiar la variable $j$ para que el tiempo cambie de verdad.
* $\sigma_f$ (s): qué tanto varía típicamente el tiempo entre diseños.
* $\sigma_n$ (s): el ruido de medición (el cronómetro, el aire, la mano…).
""")
code(r"""
KERNEL = "matern52"                              # ✏️ "rbf", "matern52", "matern32" o "matern12"
ELL = {v: 0.35 * (hi - lo) for v, (lo, hi) in VARIABLES.items()}   # ✏️ longitudes de escala (cm)
SIGMA_F = 0.40                                   # ✏️ amplitud de las variaciones del tiempo (s)
SIGMA_N = 0.05                                   # ✏️ ruido de medición (s)


def kernel(XA, XB, tipo=None, ell=None, sigma_f=None):
    tipo = KERNEL if tipo is None else tipo
    ell = ELL if ell is None else ell
    sigma_f = SIGMA_F if sigma_f is None else sigma_f
    l = np.array([ell[v] for v in VARS])
    r = np.sqrt((((XA[:, None, :] - XB[None, :, :]) / l) ** 2).sum(-1))   # distancia en longitudes de escala
    if tipo == "rbf":
        k = np.exp(-0.5 * r**2)
    elif tipo == "matern12":
        k = np.exp(-r)
    elif tipo == "matern32":
        k = (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r)
    elif tipo == "matern52":
        k = (1 + np.sqrt(5) * r + 5 * r**2 / 3) * np.exp(-np.sqrt(5) * r)
    else:
        raise ValueError("KERNEL debe ser 'rbf', 'matern52', 'matern32' o 'matern12'")
    return sigma_f**2 * k


graficar_kernels()
""")

md(r"""
### 3.2 Funciones del **prior** (antes de ver los datos)
Tomamos muchos diseños en un **corte** (varía el largo del aspa $a$ y lo demás queda fijo). Según el GP, sus
tiempos son un vector Gaussiano $\mathbf{f}\sim\mathcal N(m\mathbf 1, \mathbf K)$, con $K_{ij}=k(\mathbf x_i,\mathbf x_j)$.

**¿Cómo se saca una muestra?** Con la factorización de Cholesky $\mathbf K = \mathbf L\mathbf L^\top$ y un vector
$\mathbf z$ de normales estándar independientes:
$$\mathbf f = m + \mathbf L\,\mathbf z \quad\Rightarrow\quad \operatorname{cov}(\mathbf f) = \mathbf L\,\mathbf I\,\mathbf L^\top = \mathbf K. \checkmark$$

Cambien `KERNEL` y `ELL` en 3.1 y vuelvan a ejecutar: ¿cómo cambian las funciones?
""")
code(r"""
corte = definir_corte(exp, "a_cm")      # ✏️ prueben también "c_cm"
Xs = corte["X"]                         # n* diseños del corte (en cm)
m = medidos(exp)["tiempo_s"].mean() if len(medidos(exp)) else 2.3   # media del prior (s)

K_ss = kernel(Xs, Xs)                                     # covarianza entre todos los puntos del corte
L_ss = np.linalg.cholesky(K_ss + 1e-6 * np.eye(len(Xs)))  # K = L Lᵀ  (1e-6: estabilidad numérica)
z = np.random.default_rng(0).standard_normal((len(Xs), 5))  # 5 vectores de normales estándar
F_prior = m + L_ss @ z                                    # 5 funciones del prior

ver_prior(corte, F_prior, m, K_ss)
""")
md(r"""
Lo mismo en las **dos** variables a la vez: cada muestra del prior es una *superficie* de tiempo de vuelo.
""")
code(r"""
AA, CC, Xg = rejilla_2d(exp, n=30)                        # 900 diseños en una rejilla (a, c)
Kg = kernel(Xg, Xg)
Lg = np.linalg.cholesky(Kg + 1e-6 * np.eye(len(Xg)))
zg = np.random.default_rng(1).standard_normal((len(Xg), 3))
Fg_prior = m + Lg @ zg                                    # 3 superficies del prior

graficar_superficies([Fg_prior[:, k] for k in range(3)], [f"muestra {k+1} del prior" for k in range(3)],
                     AA, CC, suptitle=f"Superficies del prior · kernel {KERNEL}")
""")

md(r"""
### 3.3 Los cálculos, paso a paso, con **sus** helicópteros
Ahora condicionamos en los datos $\mathcal D = \{(\mathbf x_i, y_i)\}_{i=1}^n$. Para un diseño nuevo $\mathbf x^*$:

$$\mu^* = m + \mathbf k_*^\top(\mathbf K+\sigma_n^2\mathbf I)^{-1}(\mathbf y - m),\qquad
\sigma^{*2} = k(\mathbf x^*,\mathbf x^*) - \mathbf k_*^\top(\mathbf K+\sigma_n^2\mathbf I)^{-1}\mathbf k_*$$

Nunca se invierte la matriz: se usa Cholesky, que es más estable y más rápido. Elijan un diseño nuevo ✏️ y sigan los 8 pasos.
""")
code(r"""
requiere_datos(exp, 1)
datos = medidos(exp)
X = datos[VARS].to_numpy(float)          # PASO 1: entradas (n × D), en cm
y = datos["tiempo_s"].to_numpy(float)    #         salidas (n), en s
n = len(y)
m = y.mean()                             #         media del prior

K = kernel(X, X)                                          # PASO 2: covarianza entre helicópteros (n × n)
Ky = K + SIGMA_N**2 * np.eye(n)                           # PASO 3: + ruido en la diagonal
L = np.linalg.cholesky(Ky)                                # PASO 4: Ky = L Lᵀ
alpha = np.linalg.solve(L.T, np.linalg.solve(L, y - m))   # PASO 5: α = Ky⁻¹ (y − m)

DISENO_NUEVO = {v: (lo + hi) / 2 for v, (lo, hi) in VARIABLES.items()}   # ✏️ el diseño x* (por defecto, el centro)
x_star = np.array([[DISENO_NUEVO[v] for v in VARS]])

k_star = kernel(X, x_star)                                # PASO 6: covarianza datos–x*  (n × 1)
mu_star = m + (k_star.T @ alpha).item()                   # PASO 7: media predicha
v = np.linalg.solve(L, k_star)
var_star = (kernel(x_star, x_star) - v.T @ v).item()      # PASO 8: varianza predicha
pesos = np.linalg.solve(Ky, k_star).ravel()               # w = Ky⁻¹ k*  ->  μ* = m + Σ wᵢ (yᵢ − m)

explicar_calculos(datos["id"], X, y, m, K, Ky, L, alpha, x_star, k_star, mu_star, var_star, pesos)
""")
md(r"""
**Para pensar:** ¿qué helicópteros pesan más en la predicción de $\mathbf x^*$? ¿Son los más cercanos?
Pongan `DISENO_NUEVO` muy lejos de todos sus helicópteros: ¿qué pasa con $\mu^*$ y con $\sigma^*$?
""")

md(r"""
### 3.4 Funciones del **posterior** (después de ver los datos)
Aplicamos las mismas fórmulas a **todos** los puntos del corte a la vez y obtenemos una media $\boldsymbol\mu$ y una
covarianza $\boldsymbol\Sigma$. Las muestras se sacan igual que antes: $\mathbf f = \boldsymbol\mu + \mathbf L_{\text{post}}\mathbf z$.

Usamos **los mismos** $\mathbf z$ del prior: así ven cómo *cada* función del prior se "dobla" para pasar por sus datos.
""")
code(r"""
def posterior_gp(X, y, X_nuevos, m):
    Ky = kernel(X, X) + SIGMA_N**2 * np.eye(len(y))
    L = np.linalg.cholesky(Ky)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y - m))
    K_s = kernel(X, X_nuevos)                       # covarianza datos–nuevos
    media = m + K_s.T @ alpha                       # μ = m + K_sᵀ α
    V = np.linalg.solve(L, K_s)
    cov = kernel(X_nuevos, X_nuevos) - V.T @ V      # Σ = K_ss − K_sᵀ Ky⁻¹ K_s
    return media, cov


requiere_datos(exp, 1)
mu_post, cov_post = posterior_gp(X, y, Xs, m)
L_post = np.linalg.cholesky(cov_post + 1e-6 * np.eye(len(Xs)))
F_post = mu_post[:, None] + L_post @ z                  # ¡las mismas z que en el prior!

comparar_prior_posterior(corte, F_prior, F_post, m, mu_post, cov_post, exp)
""")
code(r"""
# Y en 2D: media, incertidumbre y superficies del posterior
mu_g, cov_g = posterior_gp(X, y, Xg, m)
Fg_post = mu_g[:, None] + np.linalg.cholesky(cov_g + 1e-6 * np.eye(len(Xg))) @ zg
graficar_superficies([mu_g, Fg_post[:, 0], Fg_post[:, 1]], ["media μ", "muestra 1 del posterior", "muestra 2 del posterior"],
                     AA, CC, exp=exp, suptitle="Posterior en (a, c) · puntos = sus helicópteros")
graficar_superficies([2 * np.sqrt(np.maximum(np.diag(cov_g), 0))], ["incertidumbre 2σ (s)"], AA, CC, exp=exp,
                     cmap="Purples", suptitle="¿Dónde sigue sin saber el GP?")
""")

md(r"""
### 3.5 ¿Qué tan buenos son sus hiperparámetros? La verosimilitud marginal
¿Qué valores de $\ell,\sigma_f,\sigma_n$ explican mejor los datos? Se mide con la **verosimilitud marginal**,
que se calcula con lo mismo de 3.3:

$$\log p(\mathbf y) = \underbrace{-\tfrac12(\mathbf y-m)^\top\boldsymbol\alpha}_{\text{ajuste a los datos}}
\;\underbrace{-\textstyle\sum_i \log L_{ii}}_{\text{penaliza la complejidad}} \;-\; \tfrac n2\log 2\pi$$

Aprender los hiperparámetros es **maximizar** esta cantidad.
""")
code(r"""
def log_verosimilitud(X, y, m, ell, sigma_f, sigma_n):
    Ky = kernel(X, X, ell=ell, sigma_f=sigma_f) + sigma_n**2 * np.eye(len(y))
    L = np.linalg.cholesky(Ky)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y - m))
    ajuste = -0.5 * (y - m) @ alpha
    complejidad = -np.log(np.diag(L)).sum()
    return ajuste + complejidad - 0.5 * len(y) * np.log(2 * np.pi), ajuste, complejidad


requiere_datos(exp, 3)
lml, aj, cp = log_verosimilitud(X, y, m, ELL, SIGMA_F, SIGMA_N)
print(f"Sus hiperparámetros:  log p(y) = {lml:.2f}   (ajuste {aj:.2f}, complejidad {cp:.2f})")


# Aprender: maximizar log p(y) sobre log(ℓ), log(σ_f), log(σ_n)
def objetivo(theta):
    ell = dict(zip(VARS, np.exp(theta[:D])))
    try:
        return -log_verosimilitud(X, y, m, ell, np.exp(theta[D]), np.exp(theta[D + 1]))[0]
    except np.linalg.LinAlgError:
        return 1e10


cotas = [(np.log(0.3), np.log(30))] * D + [(np.log(0.02), np.log(3)), (np.log(0.005), np.log(1))]
inicio = np.log([ELL[v] for v in VARS] + [SIGMA_F, SIGMA_N])
res = minimize(objetivo, inicio, method="L-BFGS-B", bounds=cotas)
ELL_ML = dict(zip(VARS, np.exp(res.x[:D]))); SF_ML, SN_ML = np.exp(res.x[D:])

display(pd.DataFrame({"sus valores": [ELL[v] for v in VARS] + [SIGMA_F, SIGMA_N, lml],
                      "máxima verosimilitud": [ELL_ML[v] for v in VARS] + [SF_ML, SN_ML, -res.fun]},
                     index=[f"ℓ {v} (cm)" for v in VARS] + ["σ_f (s)", "σ_n (s)", "log p(y)"]).round(3))

# Curva: log p(y) en función de ℓ del aspa (lo demás en el óptimo)
ls = np.logspace(np.log10(0.3), np.log10(30), 80)
curva = np.array([log_verosimilitud(X, y, m, {**ELL_ML, "a_cm": l}, SF_ML, SN_ML) for l in ls])
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.plot(ls, curva[:, 0], color=VERDE, lw=2.5, label="log p(y)")
ax.plot(ls, curva[:, 1], color=NARANJA, lw=1.3, ls="--", label="ajuste")
ax.plot(ls, curva[:, 2], color="#532D87", lw=1.3, ls="--", label="complejidad")
ax.axvline(ELL_ML["a_cm"], color=ROJO, ls=":"); ax.set_xscale("log")
ax.set_ylim(curva[:, 0].max() - 25, max(curva[:, 2].max(), curva[:, 0].max()) + 3)
ax.set_xlabel("ℓ del largo del aspa (cm)"); ax.set_title("El equilibrio entre ajuste y complejidad")
ax.legend(); ax.grid(alpha=0.3); plt.tight_layout(); plt.show()

# ✏️ Para usar los valores aprendidos, quiten el '#' y vuelvan a ejecutar 3.2 → 3.4:
# ELL, SIGMA_F, SIGMA_N = ELL_ML, SF_ML, SN_ML
""")

md(r"""
### 3.6 El GP que usará la Optimización Bayesiana (scikit-learn)
`GaussianProcessRegressor` hace **los mismos cálculos** de 3.3 y aprende los hiperparámetros como en 3.5.
Internamente escala las entradas a $[0,1]$ y estandariza los tiempos, pero el modelo es el mismo.
Usa el `KERNEL` que eligieron en 3.1. Abajo lo **comprobamos** contra sus cálculos a mano.
""")
code(r"""
def ajustar_gp(exp):
    Xn, y_ = datos_entrenamiento(exp)
    if len(y_) < 3:
        print(f"⏳ Necesitan al menos 3 helicópteros medidos (tienen {len(y_)}). Vayan a la sección 2.")
        return None
    if KERNEL == "rbf":
        base = RBF(length_scale=[0.3] * D, length_scale_bounds=(0.05, 5.0))
    else:
        nu = {"matern12": 0.5, "matern32": 1.5, "matern52": 2.5}[KERNEL]
        base = Matern(length_scale=[0.3] * D, length_scale_bounds=(0.05, 5.0), nu=nu)
    k = ConstantKernel(1.0, (1e-2, 1e2)) * base + WhiteKernel(noise_level=0.05, noise_level_bounds=(5e-3, 1.0))
    gp = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=10, random_state=0)
    gp.fit(Xn, y_)
    return gp


def describir_gp(gp):
    k = gp.kernel_
    ls_ = np.atleast_1d(k.k1.k2.length_scale) * (LIM_SUP - LIM_INF)    # de [0,1] a cm
    print(f"Hiperparámetros aprendidos por scikit-learn (kernel {KERNEL}):")
    for v_, l_ in zip(VARS, ls_):
        print(f"  ℓ de {NOMBRE[v_]:<20}: {l_:6.1f} cm")
    print(f"  σ_f                          : {np.sqrt(k.k1.k1.constant_value) * gp._y_train_std:6.2f} s")
    print(f"  σ_n (ruido de medición)      : {np.sqrt(k.k2.noise_level) * gp._y_train_std:6.2f} s")


gp = ajustar_gp(exp)
if gp is not None:
    describir_gp(gp)
    # Comprobación: con los hiperparámetros de scikit-learn, sus fórmulas de 3.3 dan la misma predicción
    kk = gp.kernel_
    ELL_sk = dict(zip(VARS, np.atleast_1d(kk.k1.k2.length_scale) * (LIM_SUP - LIM_INF)))
    SF_sk = np.sqrt(kk.k1.k1.constant_value) * gp._y_train_std
    SN_sk = np.sqrt(kk.k2.noise_level) * gp._y_train_std
    copia = (ELL, SIGMA_F, SIGMA_N)
    ELL, SIGMA_F, SIGMA_N = ELL_sk, SF_sk, SN_sk
    mu_mano, cov_mano = posterior_gp(X, y, x_star, y.mean())
    ELL, SIGMA_F, SIGMA_N = copia
    mu_sk, sd_sk = gp.predict(a_unitario(x_star), return_std=True)
    print(f"\nComprobación en x* = {DISENO_NUEVO}:")
    print(f"  media  · a mano: {mu_mano[0]:.4f} s   · scikit-learn: {mu_sk[0]:.4f} s")
    print(f"  varianza · a mano: {cov_mano[0, 0]:.5f} + σ_n² = {cov_mano[0, 0] + SN_sk**2:.5f} s²"
          f"   · scikit-learn: {sd_sk[0]**2:.5f} s²   (scikit-learn incluye el ruido σ_n²)")
    _, _, G, _ = _rejilla_corte(exp)
    mu, sd = gp.predict(G, return_std=True)
    mapas([(mu, "Tiempo predicho μ(x) [s]", "Greens"), (2 * sd, "Incertidumbre 2σ(x) [s]", "Purples")],
          exp, titulo=f"GP de scikit-learn con {len(medidos(exp))} helicópteros")
""")
md(r"""
**Para pensar**
* Una longitud de escala **grande** (comparada con el rango de la variable) significa que el tiempo cambia *lentamente* con esa variable. ¿Cuál variable importa más?
* ¿El $\sigma_n$ aprendido se parece a la variación real entre sus 3 lanzamientos?
* ¿Los hiperparámetros que eligieron a mano en 3.1 se parecen a los aprendidos?
""")

# ---------------------------------------------------------------------------
md(r"""
## 4. Decidir el siguiente diseño: mejora esperada (EI)

Con el GP, para cada diseño construible aún no probado calculamos cuánto **esperamos mejorar**
el mejor tiempo actual $t^+$:

$$\mathrm{EI}(\mathbf{x}) = (\mu - t^+ - \xi)\,\Phi(z) + \sigma\,\phi(z), \qquad z=\frac{\mu-t^+-\xi}{\sigma}$$

El primer término premia diseños con **media alta** (explotar), y el segundo diseños con **incertidumbre alta** (explorar).
`XI` ($\xi$) ajusta el balance: más grande → más exploración.

`N_POR_RONDA` es cuántos helicópteros construyen en paralelo por ronda. Con más de uno,
se usa **penalización local** para que no salgan diseños casi iguales.

**Qué van a ver:**
1. **Mapas** de la media, la incertidumbre y la adquisición en el plano $(a, c)$, con los diseños elegidos (✕).
2. **Cortes por variable**: para cada diseño elegido, una columna por parámetro. Arriba, el tiempo predicho
   ($\mu \pm 2\sigma$) cuando solo cambia esa variable. Abajo, la **EI separada en sus dos términos**:
   * <span style="color:#026937">**explotación**</span> $(\mu - t^+ - \xi)\,\Phi(z)$: grande donde la media supera al mejor actual;
   * <span style="color:#532D87">**exploración**</span> $\sigma\,\phi(z)$: grande donde el GP no sabe.

   La línea roja marca el valor elegido: si cae donde domina la curva verde, el GP está **explotando**;
   si cae donde domina la morada, está **explorando**.

   *Nota:* la línea roja puede quedar un poco corrida respecto al pico de la curva, porque solo se consideran
   diseños **construibles** (cada 0.5 cm) y que **no** hayan probado antes. Con `N_POR_RONDA > 1`, el segundo
   diseño se elige después de "apagar" la EI alrededor del primero.
""")
code(r"""
XI = 0.01          # ✏️ balance exploración/explotación (prueben 0.0, 0.01, 0.3)
N_POR_RONDA = 2    # ✏️ helicópteros que construyen en paralelo en cada ronda


def mejora_esperada(mu, sd, mejor, xi=0.01):
    sd = np.maximum(sd, 1e-9)
    z = (mu - mejor - xi) / sd
    return (mu - mejor - xi) * norm.cdf(z) + sd * norm.pdf(z)


def proponer(gp, exp, n=1, xi=0.01, adquisicion=None, simulacro=False):
    if gp is None:
        return exp
    if len(pendientes(exp)):
        print(f"⚠️ Hay diseños sin medir (ids {pendientes(exp)['id'].tolist()}): regístrenlos primero.")
        return exp
    restantes = PRESUPUESTO - len(exp)
    if restantes <= 0:
        print("🏁 Se agotó el presupuesto. Vayan a la sección 6."); return exp
    n = min(n, restantes)
    Xc, Xcn = candidatos(exp)
    mu, sd = gp.predict(Xcn, return_std=True)
    mejor = medidos(exp)["tiempo_s"].max()
    acq = mejora_esperada(mu, sd, mejor, xi) if adquisicion is None else adquisicion(Xcn, mu, sd)
    ls = np.atleast_1d(gp.kernel_.k1.k2.length_scale)
    elegidos, a = [], acq.copy()
    for _ in range(n):                                   # penalización local para lotes
        j = int(np.argmax(a)); elegidos.append(j)
        a = a * (1 - np.exp(-0.5 * (((Xcn - Xcn[j]) / ls) ** 2).sum(1) / 0.25))
    ronda = int(exp["ronda"].max()) + 1
    nuevos = nueva_tabla(Xc[elegidos], ronda, "BO", exp)
    print(("SIMULACRO (no se guarda) · " if simulacro else "") + f"Ronda {ronda} · mejor tiempo actual t+ = {mejor:.2f} s")
    for j, (_, r) in zip(elegidos, nuevos.iterrows()):
        print(f"  ➜ diseño {int(r.id)}: " + ", ".join(f"{v[0]} = {r[v]:.1f} cm" for v in VARS)
              + f"   (GP predice {mu[j]:.2f} ± {2*sd[j]:.2f} s, EI = {acq[j]:.4f})")
    if not simulacro:
        exp = pd.concat([exp, nuevos], ignore_index=True)
        guardar(exp); exportar_txt(exp, ronda); plantillas(exp, ronda)
    # mapas en el corte 2D
    _, _, G, _ = _rejilla_corte(exp)
    mug, sdg = gp.predict(G, return_std=True)
    acqg = mejora_esperada(mug, sdg, mejor, xi) if adquisicion is None else adquisicion(G, mug, sdg)
    mapas([(mug, "Tiempo predicho μ(x) [s]", "Greens"), (2 * sdg, "Incertidumbre 2σ(x) [s]", "Purples"),
           (acqg, "Adquisición", "Oranges")], exp, siguientes=Xc[elegidos],
          titulo=f"Ronda {ronda}: siguiente(s) diseño(s)")
    # cortes 1D por cada variable: ¿por qué se eligió este diseño?
    cortes_adquisicion(gp, exp, Xc[elegidos], mejor, xi, adquisicion)
    return exp


exp = proponer(gp, exp, n=N_POR_RONDA, xi=XI)
""")
md(r"""
**Para pensar**
* En los cortes, ¿el diseño elegido cayó donde domina la **explotación** o la **exploración**?
* ¿En cuál variable la incertidumbre es mayor? ¿Coincide con donde tienen menos helicópteros?
* ¿Qué cambia si $\xi$ es grande? Pruébenlo **sin guardar** con un simulacro:
  `proponer(gp, exp.iloc[:-N_POR_RONDA], n=1, xi=0.3, simulacro=True)`
  (`exp.iloc[:-N_POR_RONDA]` quita los diseños recién agregados, solo para comparar).
""")

# ---------------------------------------------------------------------------
md(r"""
## 5. 🔁 Repetir: el ciclo de la Optimización Bayesiana

Por cada ronda:
1. **Construyan y lancen** los diseños nuevos (están en la hoja de corte y en el PDF de la ronda).
2. **Registren** los resultados en la celda de abajo.
3. **Ejecuten** la celda: el GP se re-ajusta con *todos* los datos y propone la siguiente ronda.

Sigan hasta agotar el `PRESUPUESTO` o hasta que la EI sea casi cero en todas partes (el GP ya no espera mejorar).

Cada ronda genera su **PDF para imprimir** (vista previa y descarga automática). ¿Quieren probar además un diseño
propio? Agréguenlo con `exp = agregar_disenos(exp, [(a, c)])`: sale su PDF y el GP lo usará en cuanto lo registren.
""")
code(r"""
# ✏️ 1) Registren aquí los resultados de la ronda actual:
# registrar(exp, 6, tiempos=[2.50, 2.61, 2.47], derivas=[25, 30, 22])
# registrar(exp, 7, tiempos=[2.12, 2.20, 2.05], derivas=[40, 38, 47])

# 2) Ajustar el GP con todos los datos y 3) proponer la siguiente ronda
gp = ajustar_gp(exp)
if gp is not None:
    describir_gp(gp)
    ver_muestras(gp, exp)          # funciones del posterior en esta ronda
exp = proponer(gp, exp, n=N_POR_RONDA, xi=XI)
mostrar(exp)
""")

# ---------------------------------------------------------------------------
md(r"""
## 6. Progreso y recomendación final

Con ruido, el **mejor tiempo observado** puede ser un lanzamiento con suerte. El GP también nos da el
diseño con la **mayor media predicha** entre los probados, que es una recomendación más robusta.
Construyan una **copia nueva** del diseño recomendado y lánzenla 3 veces para confirmar.
""")
code(r"""
progreso(exp)

m = medidos(exp)
if len(m):
    mejor_obs = m.loc[m["tiempo_s"].idxmax()]
    print("Mejor observado :", ", ".join(f"{v[0]} = {mejor_obs[v]:.1f} cm" for v in VARS),
          f"-> {mejor_obs.tiempo_s:.2f} s (diseño {int(mejor_obs.id)})")
    gp = ajustar_gp(exp)
    if gp is not None:
        mu_m = gp.predict(a_unitario(m[VARS].to_numpy()))
        rec = m.iloc[int(np.argmax(mu_m))]
        print("Recomendado (GP):", ", ".join(f"{v[0]} = {rec[v]:.1f} cm" for v in VARS),
              f"-> el GP predice {mu_m.max():.2f} s (diseño {int(rec.id)})")
""")

# ---------------------------------------------------------------------------
md(r"""
## 7. ★ Reto avanzado: GP multisalida con restricción de deriva

Nuevo objetivo: **máximo tiempo**, pero con **deriva ≤ `DERIVA_MAX`** cm.

Tiempo y deriva dependen del mismo diseño y están correlacionados. Un **GP multisalida** con el
*Modelo de Corregionalización Intrínseca* (ICM) los modela juntos:

$$\operatorname{cov}\big(f_i(\mathbf{x}), f_j(\mathbf{x}')\big) = B_{ij}\,k(\mathbf{x},\mathbf{x}'),\qquad \mathbf{B} = \mathbf{w}\mathbf{w}^\top + \operatorname{diag}(\boldsymbol\kappa)$$

y la adquisición combina la mejora esperada con la probabilidad de cumplir la restricción:

$$\alpha(\mathbf{x}) = \mathrm{EI}(\mathbf{x})\times P\big[\text{deriva}(\mathbf{x}) \le \tau\big] = \mathrm{EI}(\mathbf{x})\,\Phi\!\Big(\frac{\tau-\mu_d(\mathbf{x})}{\sigma_d(\mathbf{x})}\Big)$$

scikit-learn no trae el ICM, así que aquí está implementado en ~40 líneas de numpy.
""")
code(r"""
DERIVA_MAX = 35.0   # ✏️ restricción de deriva (cm)


def k_matern52(A, B, ls):
    d = np.sqrt(np.maximum(((A[:, None, :] - B[None, :, :]) / ls) ** 2, 0).sum(-1))
    s = np.sqrt(5) * d
    return (1 + s + s**2 / 3) * np.exp(-s)


class ICM:
    # GP multisalida: salida 0 = tiempo, salida 1 = deriva (cada una estandarizada).
    def _unpack(self, th):
        D_ = self.D
        return (np.exp(th[:D_]), th[D_:D_ + 2], np.exp(th[D_ + 2:D_ + 4]),
                np.exp(th[D_ + 4:D_ + 6]), th[D_ + 6:D_ + 8])        # ls, w, kappa, ruido, medias

    def _K(self, th):
        ls, w, kap, sn, _ = self._unpack(th)
        B = np.outer(w, w) + np.diag(kap)
        return B[np.ix_(self.t, self.t)] * k_matern52(self.X, self.X, ls) + np.diag(sn[self.t] ** 2 + 1e-8)

    def _nlml(self, th):
        try:
            c = cho_factor(self._K(th), lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        r = self.y - self._unpack(th)[4][self.t]
        return 0.5 * r @ cho_solve(c, r) + np.log(np.diag(c[0])).sum()

    def fit(self, Xn, tiempos, derivas, reinicios=8, semilla=0):
        n, self.D = Xn.shape
        self.X = np.vstack([Xn, Xn]); self.t = np.r_[np.zeros(n, int), np.ones(n, int)]
        Y = [np.asarray(tiempos, float), np.asarray(derivas, float)]
        self.m = np.array([y.mean() for y in Y]); self.s = np.array([y.std() or 1.0 for y in Y])
        self.y = np.r_[(Y[0] - self.m[0]) / self.s[0], (Y[1] - self.m[1]) / self.s[1]]
        rng = np.random.default_rng(semilla)
        cotas = [(np.log(0.05), np.log(3))] * self.D + [(-3, 3)] * 2 + [(np.log(1e-4), np.log(5))] * 2 \
                + [(np.log(1e-2), np.log(0.7))] * 2 + [(-3, 3)] * 2
        mejor = None
        for _ in range(reinicios):
            th0 = np.r_[np.log(rng.uniform(0.2, 1.0, self.D)), rng.normal(0, 1, 2),
                        np.log(rng.uniform(0.01, 0.3, 2)), np.log(rng.uniform(0.05, 0.3, 2)), 0, 0]
            r = minimize(self._nlml, th0, method="L-BFGS-B", bounds=cotas)
            mejor = r if mejor is None or r.fun < mejor.fun else mejor
        self.th = mejor.x
        self.ls, w, kap, self.sn, self.mu0 = self._unpack(self.th)
        self.B = np.outer(w, w) + np.diag(kap)
        self.L = cho_factor(self._K(self.th), lower=True)
        self.alpha = cho_solve(self.L, self.y - self.mu0[self.t])
        return self

    def predict(self, Xs, salida):
        Ks = self.B[salida, self.t][:, None] * k_matern52(self.X, Xs, self.ls)
        mu = self.mu0[salida] + Ks.T @ self.alpha
        var = self.B[salida, salida] - np.einsum("ij,ij->j", Ks, cho_solve(self.L, Ks))
        return mu * self.s[salida] + self.m[salida], np.sqrt(np.maximum(var, 1e-12)) * self.s[salida]

    def correlacion(self):
        d = np.sqrt(np.diag(self.B)); return self.B[0, 1] / (d[0] * d[1])


def proponer_con_restriccion(exp, deriva_max=DERIVA_MAX, n=1, xi=0.01):
    m = medidos(exp, con_deriva=True)
    if len(m) < 4:
        print("⏳ Necesitan al menos 4 helicópteros con tiempo y deriva registrados."); return exp
    icm = ICM().fit(a_unitario(m[VARS].to_numpy()), m["tiempo_s"], m["deriva_cm"])
    print(f"Correlación tiempo–deriva aprendida por el ICM: {icm.correlacion():+.2f}")
    factibles = m[m["deriva_cm"] <= deriva_max]
    t_mas = factibles["tiempo_s"].max() if len(factibles) else None

    def adq(Xn, mu_ignorado, sd_ignorado):
        mt, st = icm.predict(Xn, 0); md_, sd_ = icm.predict(Xn, 1)
        pf = norm.cdf((deriva_max - md_) / sd_)
        return pf if t_mas is None else mejora_esperada(mt, st, t_mas, xi) * pf

    # mapa de la deriva predicha
    AA, CC, G, _ = _rejilla_corte(exp)
    mdg, _ = icm.predict(G, 1)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    im = ax.pcolormesh(AA, CC, mdg.reshape(AA.shape), cmap="Reds", shading="auto"); plt.colorbar(im, ax=ax)
    ax.contour(AA, CC, mdg.reshape(AA.shape), levels=[deriva_max], colors=TINTA, linewidths=2)
    _puntos(ax, exp); ax.set_title(f"Deriva predicha [cm] — línea: {deriva_max:g} cm"); plt.show()

    class _GPtiempo:                      # adaptador para reutilizar proponer()
        kernel_ = type("k", (), {"k1": type("k1", (), {"k2": type("k2", (), {"length_scale": icm.ls})})})

        @staticmethod
        def predict(Xn, return_std=False):
            mu, sd = icm.predict(Xn, 0)
            return (mu, sd) if return_std else mu
    return proponer(_GPtiempo, exp, n=n, xi=xi, adquisicion=adq)


# Para usarlo en lugar de la sección 5 (después de registrar los resultados):
# exp = proponer_con_restriccion(exp, DERIVA_MAX, n=N_POR_RONDA)
""")

# ---------------------------------------------------------------------------
md(r"""
## 8. Entregar

Descarguen su CSV y envíenlo (o cópienlo a la carpeta compartida del taller en Drive) para comparar los resultados de todos los equipos.
Si usaron Drive, ya está en `Mi unidad/taller_helicopteros/experimentos_<equipo>.csv`.
""")
code(r"""
guardar(exp)
descargar()      # en Colab descarga el archivo; en Jupyter local muestra la ruta
""")
md(r"""
---
### Referencias
* C. E. Rasmussen & C. K. I. Williams (2006). *Gaussian Processes for Machine Learning*. [gaussianprocess.org/gpml](http://gaussianprocess.org/gpml)
* R. Garnett (2023). *Bayesian Optimization*. [bayesoptbook.com](https://bayesoptbook.com)
* M. A. Álvarez, L. Rosasco & N. D. Lawrence (2012). Kernels for vector-valued functions: a review.
* M. D. McKay, R. J. Beckman & W. J. Conover (1979). *Technometrics* 21(2).
* G. E. P. Box (1992). Teaching engineers experimental design with a paper helicopter. *Quality Engineering* 4(3).
* Gaussian Process Summer School 2024: [gpss.cc/gpss24/program](https://gpss.cc/gpss24/program)

""")

nb = nbf.v4.new_notebook()
for k, c in enumerate(cells):
    c["id"] = f"celda-{k:03d}"
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
OUT.write_text(nbf.writes(nb), encoding="utf-8")
print("Notebook:", OUT)
print("Enlace a Colab:", ENLACE_COLAB or "(sin remote de GitHub: no se agrega)")
