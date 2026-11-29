"""
figuras_informe.py
------------------
Genera, a partir de UNA imagen real del dataset, dos figuras para el informe:

  figura2_procesamiento.png : (a) imagen original, (b) máscara del esqueleto
                              (píxeles con brillo > 40), (c) rectángulo delimitador,
                              centro de masa y eje principal (PCA).
  figura3_cuadricula.png    : rectángulo dividido en 3 × 3 con el porcentaje de
                              píxeles del esqueleto en cada zona.

Usa exactamente los mismos cálculos que caracteristicas.py.

Ejecutar:
    python figuras_informe.py dataset_esqueletos/riesgo/NOMBRE_DE_TU_IMAGEN.jpg
Las figuras se guardan en la carpeta figuras/.
"""
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from caracteristicas import UMBRAL_FONDO, extraer_caracteristicas

os.chdir(os.path.dirname(os.path.abspath(__file__)))
if len(sys.argv) < 2:
    sys.exit("Uso: python figuras_informe.py RUTA_DE_UNA_IMAGEN")
ruta = sys.argv[1]
img = cv2.imdecode(np.fromfile(ruta, dtype=np.uint8), cv2.IMREAD_COLOR)
if img is None:
    sys.exit(f"No se pudo leer la imagen: {ruta}")
car = extraer_caracteristicas(img)
if car is None:
    sys.exit("No se encontró un esqueleto en la imagen (¿es una imagen del dataset?).")
os.makedirs("figuras", exist_ok=True)

# Mismos pasos que caracteristicas.py
mascara = img.max(axis=2) > UMBRAL_FONDO
ys, xs = np.nonzero(mascara)
x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
ancho, alto = x1 - x0 + 1, y1 - y0 + 1
cx, cy = xs.mean(), ys.mean()
valores, vectores = np.linalg.eigh(np.cov(np.stack([xs - cx, ys - cy])))
eje = vectores[:, -1]
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

AZUL, NARANJA, ROJO = "#3b82f6", "#f59e0b", "#ef4444"

# ---------------------------------------------------------------------------
# Figura 2: original · máscara · rectángulo + centro + eje
# ---------------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(15, 5.6))
axs[0].imshow(rgb)
axs[0].set_title("(a) Imagen original del dataset", fontsize=13)

axs[1].imshow(mascara, cmap="gray")
axs[1].set_title(f"(b) Máscara: brillo > {UMBRAL_FONDO}\n"
                 f"{len(xs)} píxeles de esqueleto ({mascara.mean():.1%} de la imagen)",
                 fontsize=13)

axs[2].imshow(mascara, cmap="gray")
axs[2].add_patch(Rectangle((x0 - 0.5, y0 - 0.5), ancho, alto, fill=False,
                           ec=AZUL, lw=2.5, label=f"Rectángulo {ancho} × {alto} px"))
largo = 0.45 * max(ancho, alto)
axs[2].plot([cx - eje[0] * largo, cx + eje[0] * largo],
            [cy - eje[1] * largo, cy + eje[1] * largo],
            color=NARANJA, lw=2.5, ls="--",
            label=f"Eje principal (PCA): {car['angulo_eje']:.1f}°")
axs[2].plot(cx, cy, "o", ms=11, mfc=ROJO, mec="white", mew=2, label="Centro de masa")
axs[2].set_title("(c) Rectángulo delimitador, centro\nde masa y eje principal", fontsize=13)
axs[2].legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), fontsize=10.5,
              frameon=False, ncol=1)
for ax in axs:
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig("figuras/figura2_procesamiento.png", dpi=200, bbox_inches="tight",
            facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figura 3: cuadrícula 3 × 3 con los porcentajes de cada zona
# ---------------------------------------------------------------------------
margen = int(0.06 * max(ancho, alto))
ya, yb = max(y0 - margen, 0), min(y1 + margen, img.shape[0] - 1)
xa, xb = max(x0 - margen, 0), min(x1 + margen, img.shape[1] - 1)
fig, ax = plt.subplots(figsize=(6.4, 6.4 * (yb - ya) / max(xb - xa, 1) + 0.6))
ax.imshow(rgb[ya:yb + 1, xa:xb + 1], extent=(xa - 0.5, xb + 0.5, yb + 0.5, ya - 0.5))
ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), ancho, alto, fill=False, ec="white", lw=2))
for k in (1, 2):                      # líneas internas, solo dentro del rectángulo
    xv, yh = x0 - 0.5 + k * ancho / 3, y0 - 0.5 + k * alto / 3
    ax.plot([xv, xv], [y0 - 0.5, y1 + 0.5], color="white", lw=1.5, ls="--")
    ax.plot([x0 - 0.5, x1 + 0.5], [yh, yh], color="white", lw=1.5, ls="--")
ax.set_xlim(xa - 0.5, xb + 0.5); ax.set_ylim(yb + 0.5, ya - 0.5)
for f in range(3):
    for c in range(3):
        v = car[f"densidad_f{f}_c{c}"]
        ax.text(x0 - 0.5 + (c + 0.5) * ancho / 3, y0 - 0.5 + (f + 0.5) * alto / 3,
                f"{v:.0%}", ha="center", va="center", fontsize=16, fontweight="bold",
                color="white",
                bbox=dict(boxstyle="round,pad=0.25", fc="#1e3a8a", ec="none", alpha=0.85))
ax.set_xticks([x0 - 0.5 + (c + 0.5) * ancho / 3 for c in range(3)])
ax.set_xticklabels(["izquierda", "centro", "derecha"], fontsize=11)
ax.set_yticks([y0 - 0.5 + (f + 0.5) * alto / 3 for f in range(3)])
ax.set_yticklabels(["superior", "central", "inferior"], fontsize=11)
ax.tick_params(length=0)
ax.set_title("Porcentaje de píxeles del esqueleto en cada zona", fontsize=13)
fig.savefig("figuras/figura3_cuadricula.png", dpi=200, bbox_inches="tight",
            facecolor="white")
plt.close(fig)

print("Figuras guardadas en figuras/: figura2_procesamiento.png y figura3_cuadricula.png")
print("Valores de esta imagen:")
for k, v in car.items():
    print(f"  {k:22s} {v:.3f}")
