# Taller: Optimización Bayesiana con Procesos Gaussianos

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/craljimenez/Diseno_Experimentos_BayesOpt/blob/main/actividad/taller_helicopteros_BO.ipynb)

Diseño de experimentos (hipercubo latino), Procesos Gaussianos, GPs multisalida y
Optimización Bayesiana, con una actividad práctica: **optimizar helicópteros de papel**.

Cristian Alfonso Jiménez Castaño, MSc · Hernán Felipe García Arias, PhD
Facultad de Ingeniería · Universidad de Antioquia

## Contenido

```
slides/
  taller_bo.tex / .pdf                Presentación Beamer 16:9 (XeLaTeX)
  fig/                                Logos institucionales
  fig/gen/                            Figuras y cuadros de animación (generados por codigo/make_figures.py)
actividad/
  taller_helicopteros_BO.ipynb        Notebook de cada equipo (Google Colab)
  guia_actividad.tex / .pdf           Guía para los participantes
codigo/
  gplib.py                            GP, GP multisalida (ICM), adquisiciones y LHS en numpy/scipy
  make_figures.py                     Regenera las figuras de la presentación
  construir_notebook.py               Genera actividad/taller_helicopteros_BO.ipynb
  helicoptero_bo.py                   Alternativa de grupo único (un solo ciclo desde la terminal)
  requirements.txt
```

El notebook se genera desde `codigo/construir_notebook.py`: para cambiarlo, editen el script y
vuelvan a ejecutarlo (no el `.ipynb` directamente). Si el repositorio tiene un remote de GitHub,
el script agrega al notebook el botón **Abrir en Colab**.

## Compilar

```bash
python3 -m pip install -r codigo/requirements.txt
cd codigo
python3 make_figures.py                       # todas las figuras (~2 min); o un grupo: make_figures.py bo
python3 construir_notebook.py                 # notebook de los equipos
cd ../slides    && latexmk -xelatex taller_bo.tex
cd ../actividad && latexmk -xelatex guia_actividad.tex
```

Requiere XeLaTeX (TeX Live) y las fuentes **Lato** (texto; paquete `fonts-lato`) y
**Alegreya** (títulos; incluida en TeX Live).

## La presentación

Las animaciones (construcción del LHS, condicionamiento de la Gaussiana, de vectores a funciones,
posterior del GP punto a punto, LMC, transferencia entre salidas, iteraciones de BO, BO con
restricción y BO del helicóptero en 2D) son secuencias de *overlays*: se avanza cuadro a cuadro
con la flecha derecha y funcionan en cualquier visor de PDF. Las láminas marcadas *SIMULADO*
ilustran con un simulador sintético; no son datos reales.

## La actividad: cada equipo en Google Colab

1. Compartir el enlace **[Abrir en Colab](https://colab.research.google.com/github/craljimenez/Diseno_Experimentos_BayesOpt/blob/main/actividad/taller_helicopteros_BO.ipynb)** y `actividad/guia_actividad.pdf`.
   Los participantes no instalan nada: el notebook usa solo paquetes que trae Colab.
   En Colab: *Archivo → Guardar una copia en Drive* para trabajar sobre su propia copia.
2. Cada equipo, con mediciones reales:
   - define su espacio de diseño (variables, rangos y alto del cuello);
   - programa su propia función de hipercubo latino (o usa una que recibe sus rangos), la ve
     construirse y la exporta a CSV, hoja de corte (TXT) y plantillas imprimibles (PDF 1:1);
   - construye, lanza y registra cada helicóptero (tiempo y deriva);
   - elige el kernel, ve funciones del prior, hace a mano los cálculos del GP con sus datos
     y ve funciones del posterior;
   - usa la mejora esperada para decidir los siguientes diseños, y repite hasta su presupuesto;
   - reto opcional: GP multisalida (ICM) con restricción de deriva.
3. Con `USAR_DRIVE = True`, los archivos de cada equipo quedan en `Mi unidad/taller_helicopteros/`.
4. Al final, cada equipo entrega su CSV (`experimentos_<equipo>.csv`) para comparar resultados.

## Alternativa de grupo único (terminal)

Si no hay computadores para todos los equipos, `codigo/helicoptero_bo.py` lleva un solo ciclo
para todo el grupo. Sus datos, plantillas y figuras se guardan en `actividad/datos/`,
`actividad/plantillas/` y `actividad/figs/` (ignorados por git).

```bash
cd codigo
python3 helicoptero_bo.py iniciar --equipos 5 --por-equipo 2     # ronda 0: LHS maximin
python3 helicoptero_bo.py plantillas --ronda 0                   # imprimir al 100 %
python3 helicoptero_bo.py registrar 3 --tiempos 2.4 2.5 2.3 --derivas 22 30 18
python3 helicoptero_bo.py estado                                 # mapas para proyectar
python3 helicoptero_bo.py sugerir                                # siguiente ronda
python3 helicoptero_bo.py sugerir --deriva-max 35                # reto: GP multisalida + restricción
```

## Referencias principales

- Rasmussen & Williams (2006). *Gaussian Processes for Machine Learning*. gaussianprocess.org/gpml
- Garnett (2023). *Bayesian Optimization*. bayesoptbook.com
- Álvarez, Rosasco & Lawrence (2012). Kernels for vector-valued functions: a review.
- McKay, Beckman & Conover (1979). *Technometrics* 21(2).
- Box (1992). Teaching engineers experimental design with a paper helicopter. *Quality Engineering* 4(3).
- Gaussian Process Summer School 2024: gpss.cc/gpss24/program
