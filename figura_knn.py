"""
figura_knn.py
-------------
Genera la figura "Representación del funcionamiento del algoritmo KNN" usando
TU modelo entrenado (modelo/modelo.pkl) y TUS imágenes de entrenamiento.

  Izquierda: cada punto es una imagen de entrenamiento (17 características
             reducidas a 2 dimensiones con PCA para poder dibujarlas).
             La estrella es la imagen nueva y las líneas la unen con sus
             k vecinos más cercanos.
  Derecha:   la votación de esos k vecinos y la clase resultante.

Requiere haber ejecutado antes:  python entrenar.py

Ejecutar:
    python figura_knn.py                                  (usa una imagen de prueba)
    python figura_knn.py dataset_esqueletos/riesgo/X.jpg  (usa la imagen que elijas)
La figura se guarda en figuras/figura4_knn.png
"""
import os
import sys

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from sklearn.decomposition import PCA

from caracteristicas import ETIQUETAS, NOMBRES_CARACTERISTICAS, extraer_caracteristicas

os.chdir(os.path.dirname(os.path.abspath(__file__)))
for archivo in ["modelo/modelo.pkl", "modelo/tabla_caracteristicas.csv",
                "modelo/vecinos_entrenamiento.csv"]:
    if not os.path.exists(archivo):
        sys.exit(f"Falta {archivo}. Ejecuta primero:  python entrenar.py")
os.makedirs("figuras", exist_ok=True)

modelo = joblib.load("modelo/modelo.pkl")
escala, knn = modelo.named_steps["escala"], modelo.named_steps["knn"]
tabla = pd.read_csv("modelo/tabla_caracteristicas.csv")
entrenamiento = pd.read_csv("modelo/vecinos_entrenamiento.csv")   # mismo orden que el KNN

# Datos de entrenamiento, en el mismo orden que el KNN los guardó
tabla_idx = tabla.set_index("archivo")
X_ent = tabla_idx.loc[entrenamiento["archivo"], NOMBRES_CARACTERISTICAS].values
y_ent = entrenamiento["clase"].values

# ---------------------------------------------------------------------------
# Imagen nueva: la que se pase como argumento, o una del conjunto de prueba
# ---------------------------------------------------------------------------
if len(sys.argv) > 1:
    ruta = sys.argv[1]
    img = cv2.imdecode(np.fromfile(ruta, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"No se pudo leer la imagen: {ruta}")
    car = extraer_caracteristicas(img)
    if car is None:
        sys.exit("No se encontró un esqueleto en la imagen.")
    x_nueva = np.array([car[n] for n in NOMBRES_CARACTERISTICAS])
    nombre, clase_real = os.path.basename(ruta), None
else:
    prueba = tabla[~tabla["archivo"].isin(entrenamiento["archivo"])]
    if prueba.empty:
        sys.exit("No hay imágenes de prueba. Pasa una imagen como argumento.")
    # Para explicar el método, se elige una imagen de prueba bien clasificada (de
    # preferencia de la clase riesgo) cuya votación sea mixta, cerca de 75 % / 25 %:
    # así se ve que votan vecinos de ambas clases y gana la mayoría.
    Xp = prueba[NOMBRES_CARACTERISTICAS].values
    acierto = modelo.predict(Xp) == prueba["clase"].values
    seguridad = modelo.predict_proba(Xp).max(axis=1)
    orden = np.lexsort((np.abs(seguridad - 0.75), -(prueba["clase"].values == 1).astype(int),
                        -acierto.astype(int)))
    fila = prueba.iloc[orden[0]]
    x_nueva = fila[NOMBRES_CARACTERISTICAS].values.astype(float)
    nombre, clase_real = fila["archivo"], int(fila["clase"])

# ---------------------------------------------------------------------------
# Lo que hace el KNN: escalar, medir distancias en las 17 dimensiones, votar
# ---------------------------------------------------------------------------
Z_ent = escala.transform(X_ent)
z_nueva = escala.transform(x_nueva.reshape(1, -1))
distancias, indices = knn.kneighbors(z_nueva)
distancias, indices = distancias[0], indices[0]
k = knn.n_neighbors
pred = int(modelo.predict(x_nueva.reshape(1, -1))[0])
prob = modelo.predict_proba(x_nueva.reshape(1, -1))[0]
votos = [int((y_ent[indices] == c).sum()) for c in (0, 1)]

# Solo para dibujar: reducir las 17 dimensiones a 2 con PCA
pca = PCA(n_components=2).fit(Z_ent)
P_ent = pca.transform(Z_ent)
p_nueva = pca.transform(z_nueva)[0]
var = pca.explained_variance_ratio_.sum()

VERDE, ROJO, AZUL = "#2f855a", "#c53030", "#1a365d"
COLOR = {0: VERDE, 1: ROJO}

fig = plt.figure(figsize=(15, 6.6))
grid = fig.add_gridspec(1, 2, width_ratios=[2.15, 1], wspace=0.18)
ax = fig.add_subplot(grid[0])
axv = fig.add_subplot(grid[1])

# --- Panel izquierdo: espacio de características ---
for c in (0, 1):
    m = y_ent == c
    ax.scatter(P_ent[m, 0], P_ent[m, 1], s=34, c=COLOR[c], alpha=0.28,
               edgecolors="none", label=f"Entrenamiento: {ETIQUETAS[c].lower()}")
for i in indices:                                   # líneas a los k vecinos
    ax.plot([p_nueva[0], P_ent[i, 0]], [p_nueva[1], P_ent[i, 1]],
            color="#4a5568", lw=1.3, ls="--", zorder=2)
ax.scatter(P_ent[indices, 0], P_ent[indices, 1], s=120, c=[COLOR[c] for c in y_ent[indices]],
           edgecolors="black", linewidths=1.6, zorder=3)
ax.scatter([], [], s=120, c="white", edgecolors="black", linewidths=1.6,
           label=f"Los {k} vecinos más cercanos\n(borde negro, color = su clase)")
ax.scatter(*p_nueva, s=520, marker="*", c="#f6ad55", edgecolors="black", linewidths=1.4,
           zorder=4, label="Imagen nueva")
ax.set_xlabel("Componente principal 1", fontsize=12)
ax.set_ylabel("Componente principal 2", fontsize=12)
ax.set_title("1) Se buscan las imágenes de entrenamiento más parecidas", fontsize=14,
             fontweight="bold", loc="left")
ax.legend(loc="best", fontsize=10.5, framealpha=0.95)
ax.grid(alpha=0.25)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

# --- Panel derecho: votación ---
barras = axv.bar(["Sin riesgo", "Riesgo"], votos, color=[VERDE, ROJO], width=0.6)
for b, v in zip(barras, votos):
    axv.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v} voto{'s' if v != 1 else ''}",
             ha="center", va="bottom", fontsize=13, fontweight="bold")
axv.set_ylim(0, k + 1.6)
axv.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
axv.set_ylabel("Número de vecinos", fontsize=12)
axv.set_title(f"2) Votan los k = {k} vecinos", fontsize=14, fontweight="bold", loc="left")
for s in ("top", "right"):
    axv.spines[s].set_visible(False)
texto = f"Resultado: {ETIQUETAS[pred]}\n({prob[pred]:.0%} de los votos"
texto += ", ponderados por cercanía)" if knn.weights == "distance" else ")"
axv.text(0.5, 0.95, texto, transform=axv.transAxes, ha="center", va="top", fontsize=13.5,
         fontweight="bold", color="white",
         bbox=dict(boxstyle="round,pad=0.5", fc=COLOR[pred], ec="none"))

nota = (f"Imagen nueva: {nombre}"
        + (f" (etiqueta real: {ETIQUETAS[clase_real]})" if clase_real is not None else "")
        + f".  Distancia {knn.metric}, calculada sobre las 17 características escaladas. "
        f"El gráfico las reduce a 2 dimensiones con PCA ({var:.0%} de la variación),\n"
        "por eso algunos vecinos pueden verse más lejos en el dibujo de lo que están en realidad.")
fig.text(0.07, -0.03, nota, fontsize=10, color="#4a5568", ha="left", va="top")

fig.savefig("figuras/figura4_knn.png", dpi=200, bbox_inches="tight", facecolor="white")
print("Figura guardada en figuras/figura4_knn.png")
print(f"Imagen nueva: {nombre} | Predicción: {ETIQUETAS[pred]} | Votos (sin riesgo, riesgo): {votos}")
print("Vecinos:")
for d, i in zip(distancias, indices):
    print(f"  {entrenamiento.loc[i, 'archivo']:<45} {ETIQUETAS[y_ent[i]]:<11} distancia {d:.3f}")
