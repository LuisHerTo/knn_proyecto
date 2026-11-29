"""
foto_a_esqueleto.py  (modo OPCIONAL)
------------------------------------
Convierte una fotografía normal de un trabajador en una imagen de esqueleto
sobre fondo negro, para enviarla al mismo flujo de predicción.

El dibujo IMITA EL ESTILO DE TU DATASET (medido en tus imágenes de ejemplo):
  - lienzo cuadrado de 640 x 640 px
  - líneas verdes (trazo de ~7 px) y puntos naranjas de ~9 px de radio con borde blanco
  - esqueleto de ~80% del alto del lienzo
  - todos los puntos se dibujan, pero las líneas solo entre puntos visibles
    (en tu dataset, los miembros ocultos aparecen como puntos sueltos)
Así las medidas de caracteristicas.py (relleno, densidades...) se parecen a las del entrenamiento.

Requiere mediapipe (pip install mediapipe==0.10.14).
"""
import cv2
import numpy as np

# ----------------------------------------------------------------------------
# Ajustes de estilo: si cambias el dibujo de tu dataset, cambia solo estos valores
# ----------------------------------------------------------------------------
LADO = 640                       # tamaño del lienzo cuadrado
MARGEN = 0.10                    # 10% de margen por lado -> el esqueleto ocupa ~80%
GROSOR_LINEA = 5                 # px (calibrado: el trazo resultante mide ~7 px, como tu dataset)
RADIO_PUNTO = 8                  # px (con el borde blanco, ~9 px de radio, como tu dataset)
COLOR_LINEA = (0, 255, 0)        # BGR: verde
COLOR_PUNTO = (0, 140, 255)      # BGR: naranja
COLOR_BORDE = (255, 255, 255)    # BGR: borde blanco de los puntos
UMBRAL_VISIBILIDAD = 0.5         # bajo este valor, el punto se considera oculto

# Pon True SOLO si tu dataset se exportó con "Resize: Stretch to 640x640" en Roboflow
# y las fotos originales no eran cuadradas (las proporciones del cuerpo quedaron deformadas).
ESTIRAR_FOTO = False


def dibujar_esqueleto(xy, visibilidad, conexiones, ancho_foto, alto_foto,
                      estirar=ESTIRAR_FOTO):
    """Dibuja el esqueleto en un lienzo negro con el estilo del dataset.

    xy          : lista de (x, y) normalizados (0 a 1) respecto a la foto, uno por punto
    visibilidad : lista con la visibilidad (0 a 1) de cada punto
    conexiones  : lista de pares (i, j) de puntos que se unen con una línea
    Devuelve una imagen BGR de LADO x LADO, o None si hay muy pocos puntos visibles.
    """
    xy = np.asarray(xy, dtype=float)
    visibles = np.asarray(visibilidad, dtype=float) >= UMBRAL_VISIBILIDAD
    if visibles.sum() < 2:
        return None

    if estirar:
        # La foto completa se estira al cuadrado, igual que "Stretch" en Roboflow
        pts = xy * LADO
    else:
        # Se conserva la proporción real del cuerpo y se escala el esqueleto
        # para que ocupe ~80% del lienzo (según los puntos visibles)
        pts = xy * np.array([ancho_foto, alto_foto], dtype=float)
        vis_pts = pts[visibles]
        minimo, maximo = vis_pts.min(axis=0), vis_pts.max(axis=0)
        tamano = max(float((maximo - minimo).max()), 1e-6)
        escala = LADO * (1 - 2 * MARGEN) / tamano
        pts = (pts - (minimo + maximo) / 2) * escala + LADO / 2

    pts = np.round(pts).astype(int)
    lienzo = np.zeros((LADO, LADO, 3), dtype=np.uint8)       # fondo negro (0, 0, 0)

    # 1) Líneas (solo entre puntos visibles); se dibujan primero, debajo de los puntos
    for a, b in conexiones:
        if visibles[a] and visibles[b]:
            cv2.line(lienzo, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]),
                     COLOR_LINEA, GROSOR_LINEA)

    # 2) Puntos (todos los que caigan dentro del lienzo, visibles u ocultos)
    for x, y in pts:
        if 0 <= x < LADO and 0 <= y < LADO:
            cv2.circle(lienzo, (int(x), int(y)), RADIO_PUNTO + 1, COLOR_BORDE, -1)
            cv2.circle(lienzo, (int(x), int(y)), RADIO_PUNTO, COLOR_PUNTO, -1)
    return lienzo


def foto_a_esqueleto(img_bgr):
    """Devuelve la imagen de esqueleto (BGR, fondo negro) o None si no hay persona."""
    import mediapipe as mp   # se importa aquí: si no está instalado, solo falla este modo

    mp_pose = mp.solutions.pose

    alto, ancho = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)           # MediaPipe usa RGB

    # model_complexity=2 y min_detection_confidence=0.3 hacen la detección más tolerante
    # (más lenta). Si no los necesitas, usa model_complexity=1 y quita el segundo parámetro.
    with mp_pose.Pose(static_image_mode=True, model_complexity=2,
                      min_detection_confidence=0.3) as pose:
        resultado = pose.process(rgb)

    if not resultado.pose_landmarks:
        return None

    puntos = resultado.pose_landmarks.landmark               # los 33 puntos del cuerpo
    xy = [(p.x, p.y) for p in puntos]
    visibilidad = [p.visibility for p in puntos]
    conexiones = [tuple(c) for c in mp_pose.POSE_CONNECTIONS]

    return dibujar_esqueleto(xy, visibilidad, conexiones, ancho, alto)
