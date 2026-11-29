"""
comparar_modelos.py  (COMPLEMENTO de entrenar.py)
-------------------------------------------------
Compara varios modelos de clasificación con las MISMAS imágenes y la MISMA
división entrenamiento/prueba que usa entrenar.py, y elige el mejor.

Cómo se hace una comparación justa:
  1) La división entrenamiento/prueba es idéntica a la de entrenar.py
     (misma semilla, copias de una misma pose siempre juntas).
  2) El modelo ganador se ELIGE solo con validación cruzada dentro del
     entrenamiento. El conjunto de prueba NO participa en la elección.
  3) La prueba se usa una sola vez, para REPORTAR cómo rinde cada modelo.

Ejecutar (después de tener el dataset listo):  python comparar_modelos.py
Genera en modelo/:
  comparacion_modelos.csv, comparacion_modelos.png,
  matriz_confusion_mejor.png, mejor_modelo.pkl
(NO modifica modelo.pkl: KNN sigue siendo el modelo de validación de la web.)

Requiere haber ejecutado antes  python entrenar.py : la fila "K vecinos (KNN)" usa
EXACTAMENTE los hiperparámetros elegidos allí, para que la comparación coincida
con las métricas de la web.
"""
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")                      # guardar gráficos sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from caracteristicas import CLASES, NOMBRES_CARACTERISTICAS, cargar_dataset

CARPETA_DATASET = "dataset_esqueletos"
SEMILLA = 42
# Métrica con la que se elige al ganador. Opciones: "f1", "recall", "accuracy", "precision".
# "f1" equilibra falsas alarmas y riesgos no detectados. Si te importa más no dejar
# pasar ningún riesgo, cámbiala a "recall".
CRITERIO = "f1"
# Trabajar siempre desde la carpeta del proyecto, aunque el comando se lance desde otra:
# así modelo/ y dataset_esqueletos/ se encuentran siempre en el mismo sitio.
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("modelo", exist_ok=True)

# Hiperparámetros del KNN elegidos por entrenar.py (el mismo modelo que usa la web)
if not os.path.exists("modelo/metricas.json"):
    raise SystemExit("Primero ejecuta  python entrenar.py  (genera modelo/metricas.json).")
with open("modelo/metricas.json", encoding="utf-8") as f:
    PARAMS_KNN = json.load(f)["parametros"]
print("KNN con los parámetros de entrenar.py:", PARAMS_KNN)

# ----------------------------------------------------------------------------
# 1) Datos y división (IDÉNTICA a entrenar.py)
# ----------------------------------------------------------------------------
df = cargar_dataset(CARPETA_DATASET)
X = df[NOMBRES_CARACTERISTICAS].values
y = df["clase"].values
grupos = df["grupo"].values
print(f"Imágenes válidas: {len(df)} | Poses originales distintas: {df['grupo'].nunique()}")

divisor = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEMILLA)
idx_ent, idx_prueba = next(divisor.split(X, y, groups=grupos))
X_ent, y_ent, g_ent = X[idx_ent], y[idx_ent], grupos[idx_ent]
X_prueba, y_prueba = X[idx_prueba], y[idx_prueba]
assert not set(grupos[idx_ent]) & set(grupos[idx_prueba]), "¡Fuga de datos entre train y test!"
print(f"Entrenamiento: {len(X_ent)} | Prueba: {len(X_prueba)}\n")

# ----------------------------------------------------------------------------
# 2) Modelos a comparar (de más simple a más complejo)
#    Los que miden distancias o usan pesos (logística, KNN, SVM) necesitan que
#    las medidas estén en la misma escala: por eso llevan StandardScaler.
# ----------------------------------------------------------------------------
MODELOS = {
    "Árbol de decisión": DecisionTreeClassifier(
        max_depth=3, class_weight="balanced", random_state=SEMILLA),
    "Regresión logística": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
    "K vecinos (KNN)": make_pipeline(
        StandardScaler(), KNeighborsClassifier(**PARAMS_KNN)),
    "SVM (kernel RBF)": make_pipeline(
        StandardScaler(), SVC(kernel="rbf", class_weight="balanced", random_state=SEMILLA)),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=5, class_weight="balanced", random_state=SEMILLA),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100, max_depth=2, random_state=SEMILLA),
}

# ----------------------------------------------------------------------------
# 3) Validación cruzada SOLO dentro del entrenamiento (agrupada por pose)
# ----------------------------------------------------------------------------
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
METRICAS = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
}  # "riesgo" (1) es la clase positiva

filas = []
for nombre, modelo in MODELOS.items():
    print(f"Evaluando: {nombre} ...")
    cvres = cross_validate(modelo, X_ent, y_ent, groups=g_ent, cv=cv,
                           scoring=METRICAS, n_jobs=1)

    # Ya elegido el criterio con validación cruzada, entrenamos con TODO el
    # entrenamiento y medimos en la prueba (se mira una sola vez).
    modelo.fit(X_ent, y_ent)
    pred = modelo.predict(X_prueba)

    filas.append({
        "modelo": nombre,
        "cv_exactitud": cvres["test_accuracy"].mean(),
        "cv_precision": cvres["test_precision"].mean(),
        "cv_recall": cvres["test_recall"].mean(),
        "cv_f1": cvres["test_f1"].mean(),
        **{f"cv_{'exactitud' if k == 'accuracy' else k}_desv": cvres[f"test_{k}"].std()
           for k in METRICAS},
        "prueba_exactitud": accuracy_score(y_prueba, pred),
        "prueba_precision": precision_score(y_prueba, pred, zero_division=0),
        "prueba_recall": recall_score(y_prueba, pred, zero_division=0),
        "prueba_f1": f1_score(y_prueba, pred, zero_division=0),
        "entrenamiento_exactitud": accuracy_score(y_ent, modelo.predict(X_ent)),
    })

tabla = pd.DataFrame(filas)

# ----------------------------------------------------------------------------
# 4) Elegir al ganador SOLO por el puntaje de validación cruzada.
#    Si hay empate, gana el más simple (el que aparece antes en MODELOS).
# ----------------------------------------------------------------------------
col_criterio = f"cv_{'exactitud' if CRITERIO == 'accuracy' else CRITERIO}"
col_desv = f"{col_criterio}_desv"
mejor_puntaje = tabla[col_criterio].max()
mejor_idx = int(np.argmax(np.isclose(tabla[col_criterio].values, mejor_puntaje)))
mejor_nombre = tabla.loc[mejor_idx, "modelo"]
tabla["elegido"] = tabla["modelo"] == mejor_nombre
tabla.round(4).to_csv("modelo/comparacion_modelos.csv", index=False)

print("\n" + "=" * 78)
print(f"{'Modelo':<22}{'CV ' + CRITERIO:>10}{'±':>7}{'Prueba exact.':>15}{'Prueba recall':>15}")
print("-" * 78)
for _, f in tabla.iterrows():
    marca = "  ← MEJOR" if f["elegido"] else ""
    print(f"{f['modelo']:<22}{f[col_criterio]:>10.3f}{f[col_desv]:>7.3f}"
          f"{f['prueba_exactitud']:>15.3f}{f['prueba_recall']:>15.3f}{marca}")
print("=" * 78)
print(f"Criterio de elección: mayor {CRITERIO} en validación cruzada (dentro del entrenamiento).")

# Aviso de sobreajuste
for _, f in tabla.iterrows():
    if f["entrenamiento_exactitud"] - f["prueba_exactitud"] > 0.15:
        print(f"⚠ {f['modelo']}: rinde mucho mejor en entrenamiento "
              f"({f['entrenamiento_exactitud']:.2f}) que en prueba ({f['prueba_exactitud']:.2f}): posible sobreajuste.")

# Aviso de diferencias pequeñas (con pocos datos suelen ser ruido)
orden = tabla.sort_values(col_criterio, ascending=False)
if len(orden) > 1:
    dif = orden.iloc[0][col_criterio] - orden.iloc[1][col_criterio]
    if dif < max(0.03, orden.iloc[0][col_desv]):
        print("ℹ La ventaja del mejor sobre el segundo es muy pequeña (menor que la variación entre "
              "particiones): no se puede afirmar que uno sea realmente mejor. En ese caso conviene "
              "preferir el modelo más simple/explicable.")

# ----------------------------------------------------------------------------
# 5) Gráfico comparativo, matriz del mejor y guardado
# ----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 4.8))
pos = np.arange(len(tabla))
ancho = 0.38
ax.bar(pos - ancho / 2, tabla["cv_f1"], ancho, yerr=tabla["cv_f1_desv"],
       capsize=3, label="Validación cruzada (entrenamiento)", color="#2b6cb0")
ax.bar(pos + ancho / 2, tabla["prueba_f1"], ancho,
       label="Conjunto de prueba", color="#dd8452")
ax.set_xticks(pos)
ax.set_xticklabels(tabla["modelo"], rotation=20, ha="right")
ax.set_ylim(0, 1.2)                        # espacio arriba para la leyenda
ax.set_ylabel("F1 (clase riesgo)")
ax.set_title("Comparación de modelos")
ax.legend(loc="upper center", ncol=2)
fig.savefig("modelo/comparacion_modelos.png", dpi=150, bbox_inches="tight")
plt.close(fig)

mejor_modelo = MODELOS[mejor_nombre]            # ya está entrenado con todo el entrenamiento
cm = confusion_matrix(y_prueba, mejor_modelo.predict(X_prueba), labels=[0, 1])
fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay(cm, display_labels=CLASES).plot(
    ax=ax, cmap="Blues", values_format="d", colorbar=False)
ax.set_xlabel("Predicción del modelo")
ax.set_ylabel("Etiqueta real")
ax.set_title(f"Matriz de confusión: {mejor_nombre}")
fig.savefig("modelo/matriz_confusion_mejor.png", dpi=150, bbox_inches="tight")
plt.close(fig)

joblib.dump(mejor_modelo, "modelo/mejor_modelo.pkl")
with open("modelo/mejor_modelo.json", "w", encoding="utf-8") as f:
    json.dump({"nombre": mejor_nombre, "criterio": CRITERIO,
               "puntaje_cv": float(mejor_puntaje)}, f, indent=2, ensure_ascii=False)

print(f"\nMejor modelo según el criterio: {mejor_nombre}")
print("Archivos guardados en modelo/ (comparacion_modelos.csv/.png, matriz_confusion_mejor.png, mejor_modelo.pkl)")
