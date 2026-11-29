"""
caracteristicas.py
------------------
Convierte una imagen de esqueleto (líneas/puntos claros sobre fondo negro)
en una lista de números fáciles de interpretar.

NO se detecta ninguna persona: la imagen YA ES el esqueleto.
Solo se aíslan los píxeles del esqueleto (todo lo que no es fondo negro)
y se miden sus propiedades geométricas.
"""
import os
import re

import cv2
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Configuración
# ----------------------------------------------------------------------------
UMBRAL_FONDO = 40      # un píxel con brillo > 40 (de 255) se considera esqueleto
MIN_PIXELES = 50       # menos píxeles que esto = imagen vacía / sin esqueleto
# Un esqueleto ocupa muy poco de la imagen (en el dataset, entre ~2% y ~4% de los píxeles);
# una foto real ocupa casi todo. Si la fracción supera este valor, no es un esqueleto.
MAX_FRACCION_ESQUELETO = 0.30
EXTENSIONES = (".jpg", ".jpeg", ".png", ".bmp")

# Etiquetas numéricas: 0 = sin_riesgo, 1 = riesgo
CLASES = ["sin_riesgo", "riesgo"]
ETIQUETAS = {0: "SIN RIESGO", 1: "RIESGO"}

# Nombre de cada característica (el orden es fijo: el modelo lo necesita así)
NOMBRES_CARACTERISTICAS = (
    ["ratio_ancho_alto", "centro_x", "centro_y",
     "dispersion_x", "dispersion_y", "relacion_dispersion",
     "angulo_eje", "relleno"]
    + [f"densidad_f{f}_c{c}" for f in range(3) for c in range(3)]
)

# Explicación en español de cada característica (se muestra en la web)
DESCRIPCIONES = {
    "ratio_ancho_alto": "Ancho / alto del esqueleto. Erguido ≈ bajo; agachado o inclinado ≈ alto.",
    "centro_x": "Posición horizontal del centro de masa (0 = izquierda, 1 = derecha del esqueleto).",
    "centro_y": "Posición vertical del centro de masa (0 = arriba, 1 = abajo). Si baja, el cuerpo se encoge.",
    "dispersion_x": "Cuánto se extienden los puntos en horizontal (relativo al ancho).",
    "dispersion_y": "Cuánto se extienden los puntos en vertical (relativo al alto).",
    "relacion_dispersion": "Dispersión horizontal / vertical. Valores altos = postura 'aplastada' o abierta.",
    "angulo_eje": "Ángulo del eje principal respecto a la vertical (0° = recto, 90° = horizontal).",
    "relleno": "Fracción de la caja del esqueleto ocupada por píxeles del esqueleto.",
}
for _f in range(3):
    for _c in range(3):
        _zona_v = ["superior", "central", "inferior"][_f]
        _zona_h = ["izquierda", "centro", "derecha"][_c]
        DESCRIPCIONES[f"densidad_f{_f}_c{_c}"] = (
            f"Porcentaje de píxeles en la zona {_zona_v}-{_zona_h} del esqueleto."
        )


# ----------------------------------------------------------------------------
# Extracción de características de UNA imagen
# ----------------------------------------------------------------------------
def extraer_caracteristicas(img_bgr):
    """Recibe una imagen BGR de OpenCV. Devuelve un diccionario con las
    características, o None si no se encuentra esqueleto."""

    # 1) Aislar el esqueleto: todo lo que no sea (casi) negro.
    #    Se usa el canal más brillante para que sirvan líneas de cualquier color.
    brillo = img_bgr.max(axis=2)
    mascara = brillo > UMBRAL_FONDO
    ys, xs = np.nonzero(mascara)             # coordenadas de los píxeles del esqueleto
    if len(xs) < MIN_PIXELES or mascara.mean() > MAX_FRACCION_ESQUELETO:
        return None                          # vacía, o demasiado "llena": no es un esqueleto

    # 2) Caja que rodea al esqueleto. Medir todo RELATIVO a esta caja hace que
    #    el resultado no dependa del tamaño de la imagen ni de dónde esté dibujado.
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    ancho = float(x1 - x0 + 1)
    alto = float(y1 - y0 + 1)

    # 3) Proporción ancho / alto
    ratio_ancho_alto = ancho / alto

    # 4) Centro de masa dentro de la caja (valores entre 0 y 1)
    centro_x = (xs.mean() - x0) / ancho
    centro_y = (ys.mean() - y0) / alto

    # 5) Dispersión de los puntos (desviación estándar relativa a la caja)
    dispersion_x = xs.std() / ancho
    dispersion_y = ys.std() / alto
    relacion_dispersion = xs.std() / (ys.std() + 1e-9)

    # 6) Ángulo del eje principal (dirección en la que más se extiende el cuerpo)
    coords = np.stack([xs - xs.mean(), ys - ys.mean()])       # 2 x N
    valores, vectores = np.linalg.eigh(np.cov(coords))         # eigh ordena de menor a mayor
    eje = vectores[:, -1]                                      # eje con mayor varianza
    angulo_eje = float(np.degrees(np.arccos(np.clip(abs(eje[1]), 0, 1))))  # 0° = vertical

    # 7) Relleno de la caja
    relleno = len(xs) / (ancho * alto)

    # 8) Distribución de densidad: caja dividida en rejilla 3x3,
    #    porcentaje de píxeles del esqueleto en cada zona
    hist, _, _ = np.histogram2d(
        ys, xs, bins=[3, 3], range=[[y0, y1 + 1], [x0, x1 + 1]]
    )
    hist = hist / hist.sum()

    car = {
        "ratio_ancho_alto": ratio_ancho_alto,
        "centro_x": centro_x,
        "centro_y": centro_y,
        "dispersion_x": dispersion_x,
        "dispersion_y": dispersion_y,
        "relacion_dispersion": relacion_dispersion,
        "angulo_eje": angulo_eje,
        "relleno": relleno,
    }
    for f in range(3):
        for c in range(3):
            car[f"densidad_f{f}_c{c}"] = float(hist[f, c])
    return car


# ----------------------------------------------------------------------------
# Agrupar copias de una misma pose original
# ----------------------------------------------------------------------------
def grupo_desde_nombre(nombre_archivo):
    """Devuelve un identificador de 'pose original'.
    Las copias aumentadas (volteadas, rotadas...) comparten el mismo grupo y así
    NO quedan repartidas entre entrenamiento y prueba.

    Roboflow nombra las copias como  <original>_jpg.rf.<código>.jpg
    → todo lo que está antes de '.rf.' identifica la imagen original.
    Si tus copias usan otro patrón de nombres, ajusta esta función.
    """
    base = os.path.splitext(nombre_archivo)[0]
    base = base.split(".rf.")[0]
    base = re.sub(r"(_aug\d*|_flip\w*|_rot\w*|_copy\d*)$", "", base, flags=re.IGNORECASE)
    return base


# ----------------------------------------------------------------------------
# Leer toda la carpeta del dataset
# ----------------------------------------------------------------------------
def cargar_dataset(carpeta):
    """Lee carpeta/sin_riesgo y carpeta/riesgo.
    Devuelve un DataFrame: archivo, clase (0/1), grupo y todas las características."""
    filas = []
    for etiqueta, nombre_clase in enumerate(CLASES):          # 0 -> sin_riesgo, 1 -> riesgo
        ruta_clase = os.path.join(carpeta, nombre_clase)
        if not os.path.isdir(ruta_clase):
            raise FileNotFoundError(f"No existe la carpeta: {ruta_clase}")
        for nombre in sorted(os.listdir(ruta_clase)):
            if not nombre.lower().endswith(EXTENSIONES):
                continue
            img = cv2.imread(os.path.join(ruta_clase, nombre))
            if img is None:
                print(f"⚠ No se pudo leer {nombre_clase}/{nombre}")
                continue
            car = extraer_caracteristicas(img)
            if car is None:
                print(f"⚠ Imagen sin esqueleto visible: {nombre_clase}/{nombre}")
                continue
            filas.append({
                "archivo": f"{nombre_clase}/{nombre}",
                "clase": etiqueta,
                "grupo": f"{nombre_clase}/{grupo_desde_nombre(nombre)}",   # la clase evita mezclar nombres repetidos
                **car,
            })
    return pd.DataFrame(filas)
