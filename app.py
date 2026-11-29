"""
app.py - Interfaz web con Streamlit (en español)
Ejecutar:  streamlit run app.py
"""
import base64
import json
import os

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from caracteristicas import (DESCRIPCIONES, ETIQUETAS, NOMBRES_CARACTERISTICAS,
                             extraer_caracteristicas)

# Trabajar siempre desde la carpeta del proyecto, aunque el comando se lance desde otra:
# así modelo/ y dataset_esqueletos/ se encuentran siempre en el mismo sitio.
os.chdir(os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(page_title="Posturas de riesgo", layout="wide")
st.title("🦺 Clasificación de posturas laborales a partir de esqueletos")


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------
@st.cache_resource
def cargar_modelo():
    if os.path.exists("modelo/modelo.pkl"):
        return joblib.load("modelo/modelo.pkl")
    return None


def imagen_html(img_rgb, width=None, caption=None):
    """Muestra una imagen incrustada en la página (PNG en base64).

    No usa st.image: en algunas versiones recientes de Streamlit el servidor falla
    al enviar imágenes al navegador ("Expected ASGI message 'http.response.start'")
    y aparecen como imagen rota. Incrustada en el HTML no depende de ese envío.
    """
    ok, png = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        st.warning("No se pudo preparar la imagen para mostrarla.")
        return
    b64 = base64.b64encode(png.tobytes()).decode("ascii")
    estilo = f"width:{width}px;max-width:100%;" if width else "max-width:100%;"
    pie = (f'<div style="font-size:0.85rem;opacity:0.7;text-align:center">{caption}</div>'
           if caption else "")
    st.markdown(f'<div><img src="data:image/png;base64,{b64}" style="{estilo}">{pie}</div>',
                unsafe_allow_html=True)


def mostrar_imagen(ruta, width=None):
    """Muestra una imagen de modelo/ o avisa qué falta (en vez de no mostrar nada).

    La imagen se abre aquí y se entrega a Streamlit ya cargada (como matriz de
    píxeles). Así Streamlit no tiene que servir el archivo desde su ruta, que en
    algunos equipos Windows / OneDrive aparece como imagen rota en el navegador.
    """
    if not os.path.exists(ruta):
        script = "comparar_modelos.py" if ("comparacion" in ruta or "mejor" in ruta) else "entrenar.py"
        st.warning(f"No se encontró **{ruta}**. Ejecuta  `python {script}`  y recarga la página.")
        return
    if os.path.getsize(ruta) == 0:
        st.warning(f"**{ruta}** está vacío (0 bytes). Si la carpeta está en OneDrive, "
                   "márcala como 'Mantener siempre en este dispositivo' y vuelve a entrenar.")
        return
    img = cv2.imdecode(np.fromfile(ruta, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.warning(f"No se pudo abrir **{ruta}**. Vuelve a ejecutar el script que la genera.")
        return
    imagen_html(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), width=width)


@st.cache_data
def cargar_vecinos():
    """Lista de imágenes de entrenamiento, en el mismo orden que usa el KNN."""
    if os.path.exists("modelo/vecinos_entrenamiento.csv"):
        return pd.read_csv("modelo/vecinos_entrenamiento.csv")
    return None


def leer_imagen(archivo):
    """Convierte el archivo subido en una imagen de OpenCV (BGR)."""
    # getvalue() devuelve siempre el archivo completo, aunque Streamlit vuelva a
    # ejecutar la página (read() dejaría el puntero al final y daría bytes vacíos).
    datos = np.frombuffer(archivo.getvalue(), np.uint8)
    if datos.size == 0:
        return None
    return cv2.imdecode(datos, cv2.IMREAD_COLOR)


def vecinos_cercanos(modelo, x):
    """Devuelve los k vecinos de entrenamiento que decidieron esta predicción."""
    escala, knn = modelo.named_steps["escala"], modelo.named_steps["knn"]
    distancias, indices = knn.kneighbors(escala.transform(x.reshape(1, -1)))
    info = cargar_vecinos()
    filas = []
    for d, i in zip(distancias[0], indices[0]):
        clase = int(knn._y[i]) if info is None else int(info.loc[i, "clase"])
        filas.append({
            "Imagen de entrenamiento": "—" if info is None else info.loc[i, "archivo"],
            "Clase": ETIQUETAS[clase],
            "Distancia": round(float(d), 3),
        })
    return pd.DataFrame(filas)


def clasificar_y_mostrar(modelo, img_esqueleto):
    """Extrae características, predice y muestra el resultado."""
    if img_esqueleto is None:        # archivo dañado o que OpenCV no puede leer
        st.warning("No se pudo leer la imagen. Prueba con otro archivo .jpg o .png.")
        return
    car = extraer_caracteristicas(img_esqueleto)
    if car is None:
        st.warning("No se encontró un esqueleto en la imagen. Esta pestaña espera un esqueleto "
                   "(líneas claras sobre fondo negro). Si es una foto real, usa la pestaña "
                   "'Foto normal'.")
        return

    x = np.array([car[n] for n in NOMBRES_CARACTERISTICAS])
    pred = int(modelo.predict(x.reshape(1, -1))[0])
    prob = float(modelo.predict_proba(x.reshape(1, -1))[0][pred])

    col1, col2 = st.columns(2)
    with col1:
        imagen_html(cv2.cvtColor(img_esqueleto, cv2.COLOR_BGR2RGB),
                    width=420, caption="Esqueleto analizado")
    with col2:
        if pred == 1:
            st.error(f"### 🔴 {ETIQUETAS[pred]}")
        else:
            st.success(f"### 🟢 {ETIQUETAS[pred]}")
        knn = modelo.named_steps["knn"]
        voto = "ponderado por cercanía" if knn.weights == "distance" else "un voto por vecino"
        st.caption(f"Votos de los {knn.n_neighbors} vecinos más cercanos a favor de "
                   f"esta clase: {prob:.0%} ({voto})")

        st.markdown("**¿Por qué esta decisión?** (imágenes de entrenamiento más parecidas)")
        st.dataframe(vecinos_cercanos(modelo, x), hide_index=True, width="stretch")
        st.caption("Distancia calculada sobre las características estandarizadas: "
                   "cuanto más pequeña, más se parece la postura.")

    st.subheader("Valores geométricos extraídos")
    tabla = pd.DataFrame({
        "Característica": NOMBRES_CARACTERISTICAS,
        "Valor": [round(car[n], 3) for n in NOMBRES_CARACTERISTICAS],
        "Qué significa": [DESCRIPCIONES[n] for n in NOMBRES_CARACTERISTICAS],
    })
    st.dataframe(tabla, hide_index=True, width="stretch")


# ----------------------------------------------------------------------------
# Programa principal
# ----------------------------------------------------------------------------
modelo = cargar_modelo()
if modelo is None:
    st.error("Todavía no hay modelo entrenado. Ejecuta primero:  python entrenar.py")
    st.stop()
if not hasattr(modelo, "named_steps") or "knn" not in modelo.named_steps:
    st.error("modelo/modelo.pkl es de una versión anterior (árbol de decisión). "
             "Vuelve a ejecutar  python entrenar.py  para generar el modelo KNN.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(["🖼️ Clasificar esqueleto", "📊 Validación del modelo",
                                      "📷 Foto normal (opcional)", "🏆 Comparación de modelos"])

# --- Pestaña 1: esqueleto -> clasificación ---
with tab1:
    archivo = st.file_uploader("Sube una imagen de esqueleto (fondo negro)",
                               type=["jpg", "jpeg", "png"], key="esqueleto")
    if archivo:
        clasificar_y_mostrar(modelo, leer_imagen(archivo))

# --- Pestaña 2: validación con matriz de confusión ---
with tab2:
    if not os.path.exists("modelo/metricas.json"):
        st.info("Ejecuta  `python entrenar.py`  para generar la validación.")
    else:
        with open("modelo/metricas.json", encoding="utf-8") as f:
            m = json.load(f)
        if m.get("modelo") != "KNN" or "matriz_cv" not in m:
            st.warning("Los resultados guardados son de una versión anterior. "
                       "Ejecuta  `python entrenar.py`  y recarga la página.")
        else:
            p = m["parametros"]
            st.markdown(f"**Modelo:** K vecinos más cercanos (KNN) con **k = {p['n_neighbors']}**")

            opcion = st.radio(
                "¿Con qué imágenes quieres ver la validación?",
                ["Datos nunca vistos (prueba)", "Datos de entrenamiento (validación cruzada)"],
                horizontal=True,
            )
            if opcion.startswith("Datos nunca"):
                mt, ruta = m["matriz"], "modelo/matriz_confusion.png"
                nota = (f"{m['n_prueba']} imágenes que el modelo **nunca vio** al entrenar. "
                        "Es la validación final del modelo.")
            else:
                mt, ruta = m["matriz_cv"], "modelo/matriz_confusion_cv.png"
                nota = (f"{m['n_entrenamiento']} imágenes de entrenamiento. Cada una fue "
                        "predicha por un modelo que **no la había visto** (validación cruzada).")
            st.caption(nota)

            # Métricas calculadas desde las celdas de la matriz elegida
            vn, fp, fn, vp = mt["VN"], mt["FP"], mt["FN"], mt["VP"]
            dividir = lambda a, b: a / b if b else 0.0
            exactitud = dividir(vp + vn, vn + fp + fn + vp)
            precision = dividir(vp, vp + fp)
            sensibilidad = dividir(vp, vp + fn)
            especificidad = dividir(vn, vn + fp)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Exactitud", f"{exactitud:.1%}", help="Aciertos sobre el total.")
            c2.metric("Precisión (riesgo)", f"{precision:.1%}",
                      help="Cuando dice RIESGO, cuántas veces acierta.")
            c3.metric("Sensibilidad (riesgo)", f"{sensibilidad:.1%}",
                      help="De todos los riesgos reales, cuántos detectó.")
            c4.metric("Especificidad", f"{especificidad:.1%}",
                      help="De todas las posturas seguras, cuántas reconoció.")

            izq, der = st.columns([1, 1])
            with izq:
                mostrar_imagen(ruta, width=430)
            with der:
                st.markdown(
                    f"✅ **Verdaderos negativos: {vn}**  \nSin riesgo, y el modelo acertó.\n\n"
                    f"⚠️ **Falsos positivos: {fp}**  \nSin riesgo, pero el modelo dijo *riesgo*.\n\n"
                    f"❌ **Falsos negativos: {fn}**  \nHabía riesgo y el modelo **no lo vio** "
                    f"(el error más grave en seguridad laboral).\n\n"
                    f"✅ **Verdaderos positivos: {vp}**  \nRiesgo, y el modelo acertó."
                )

            with st.expander("¿Cómo se calculan estas métricas?"):
                st.markdown(
                    f"| Métrica | Fórmula | Cálculo |\n|---|---|---|\n"
                    f"| Exactitud | (VP + VN) / total | ({vp} + {vn}) / {vn + fp + fn + vp} "
                    f"= **{exactitud:.1%}** |\n"
                    f"| Precisión | VP / (VP + FP) | {vp} / {vp + fp} = **{precision:.1%}** |\n"
                    f"| Sensibilidad | VP / (VP + FN) | {vp} / {vp + fn} = **{sensibilidad:.1%}** |\n"
                    f"| Especificidad | VN / (VN + FP) | {vn} / {vn + fp} = **{especificidad:.1%}** |"
                )

# --- Pestaña 3: foto normal -> esqueleto -> clasificación ---
with tab3:
    st.write("Sube una fotografía de un trabajador. Se extrae su esqueleto con MediaPipe, "
             "se dibuja sobre fondo negro y se clasifica con el mismo modelo.")
    st.info("Limitación: el dibujo del esqueleto imita el estilo del dataset, pero este modo "
            "no está validado con fotos reales (la matriz de confusión solo mide esqueletos "
            "del dataset), así que su resultado es orientativo.")
    foto = st.file_uploader("Sube una foto", type=["jpg", "jpeg", "png"], key="foto")
    if foto:
        try:
            from foto_a_esqueleto import foto_a_esqueleto
            img = leer_imagen(foto)
            esqueleto = foto_a_esqueleto(img)
            if esqueleto is None:
                st.warning("No se detectó ninguna persona en la foto.")
            else:
                clasificar_y_mostrar(modelo, esqueleto)
        except ImportError:
            st.error("Este modo necesita MediaPipe:  pip install mediapipe==0.10.14")

with tab4:
    if not os.path.exists("modelo/comparacion_modelos.csv"):
        st.info("Ejecuta  `python comparar_modelos.py`  para generar la comparación.")
    else:
        tabla_cmp = pd.read_csv("modelo/comparacion_modelos.csv")
        ganador = None
        if os.path.exists("modelo/mejor_modelo.json"):
            with open("modelo/mejor_modelo.json", encoding="utf-8") as f:
                ganador = json.load(f)["nombre"]

        st.write("Los 6 modelos usan **las mismas imágenes y la misma división** que el KNN. "
                 "🏆 = mejor F1 en validación cruzada · ⭐ = modelo usado en esta página (KNN).")

        def nombre_con_marca(nombre):
            marcas = ("🏆 " if nombre == ganador else "") + ("⭐ " if "KNN" in nombre else "")
            return marcas + nombre

        # --- Tabla 1: validación cruzada (dentro del entrenamiento) ---
        st.subheader("1. Validación cruzada (imágenes de entrenamiento)")
        st.caption("El entrenamiento se divide en 5 partes; cada parte la predice un modelo "
                   "entrenado con las otras 4. Se muestra el promedio ± la variación entre partes. "
                   "Con esta tabla se elige el mejor modelo.")
        metricas_cv = [("Exactitud", "cv_exactitud"), ("Precisión", "cv_precision"),
                       ("Sensibilidad", "cv_recall"), ("F1", "cv_f1")]
        tabla_cv = pd.DataFrame({"Modelo": tabla_cmp["modelo"].map(nombre_con_marca)})
        for titulo, col in metricas_cv:
            if f"{col}_desv" in tabla_cmp:       # promedio ± variación entre las 5 partes
                tabla_cv[titulo] = [f"{v:.1%} ± {d:.1%}"
                                    for v, d in zip(tabla_cmp[col], tabla_cmp[f"{col}_desv"])]
            else:                                # CSV antiguo sin desviaciones
                tabla_cv[titulo] = tabla_cmp[col].map("{:.1%}".format)
        st.dataframe(tabla_cv, hide_index=True, width="stretch")

        # --- Tabla 2: datos nunca vistos (conjunto de prueba) ---
        st.subheader("2. Datos nunca vistos (conjunto de prueba)")
        st.caption("Imágenes que ningún modelo vio al entrenar. Se usan una sola vez, "
                   "solo para reportar cómo rinde cada modelo con imágenes nuevas.")
        tabla_prueba = pd.DataFrame({
            "Modelo": tabla_cmp["modelo"].map(nombre_con_marca),
            "Exactitud": tabla_cmp["prueba_exactitud"].map("{:.1%}".format),
            "Precisión": tabla_cmp["prueba_precision"].map("{:.1%}".format),
            "Sensibilidad": tabla_cmp["prueba_recall"].map("{:.1%}".format),
            "F1": tabla_cmp["prueba_f1"].map("{:.1%}".format),
        })
        st.dataframe(tabla_prueba, hide_index=True, width="stretch")

        st.caption("Con pocas imágenes, diferencias pequeñas entre modelos suelen ser ruido. "
                   "Usamos KNN en la página porque cada decisión se puede explicar mostrando "
                   "las imágenes de entrenamiento más parecidas.")