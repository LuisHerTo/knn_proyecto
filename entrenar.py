"""
entrenar.py
-----------
1) Lee las imágenes de esqueletos y calcula la tabla de características.
2) Verifica el balance y agrupa copias de una misma pose.
3) Divide en entrenamiento / prueba SIN separar copias de la misma pose.
4) Entrena un modelo K vecinos más cercanos (KNN). Los hiperparámetros
   (k, tipo de voto y distancia) se eligen con validación cruzada agrupada
   SOLO dentro del entrenamiento.
5) Evalúa en el conjunto de prueba y guarda TODOS los resultados:
   métricas, matriz de confusión, curva ROC, curva de k, importancia por
   permutación y los vecinos de entrenamiento (para explicar cada decisión).

Ejecutar:  python entrenar.py
"""
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")                      # guardar gráficos sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold,
                                     cross_val_predict, cross_validate)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from caracteristicas import CLASES, NOMBRES_CARACTERISTICAS, cargar_dataset

CARPETA_DATASET = "dataset_esqueletos"
SEMILLA = 42
# Trabajar siempre desde la carpeta del proyecto, aunque el comando se lance desde otra:
# así modelo/ y dataset_esqueletos/ se encuentran siempre en el mismo sitio.
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("modelo", exist_ok=True)

# ----------------------------------------------------------------------------
# 1) Cargar datos y construir la tabla numérica
# ----------------------------------------------------------------------------
df = cargar_dataset(CARPETA_DATASET)
df.to_csv("modelo/tabla_caracteristicas.csv", index=False)
print(f"Imágenes válidas: {len(df)}")

# ----------------------------------------------------------------------------
# 2) Balance de clases y grupos (copias de una misma pose)
# ----------------------------------------------------------------------------
conteo = df["clase"].value_counts().sort_index()
print("\nBalance de clases:")
for i, nombre in enumerate(CLASES):
    print(f"  {nombre}: {conteo.get(i, 0)}")

n_grupos = df["grupo"].nunique()
print(f"\nPoses originales distintas (grupos): {n_grupos} de {len(df)} imágenes")
if n_grupos == len(df):
    print("ℹ Cada imagen es su propio grupo: no se detectaron copias por nombre.\n"
          "  Si tienes imágenes aumentadas, revisa grupo_desde_nombre() en caracteristicas.py.")

X = df[NOMBRES_CARACTERISTICAS].values
y = df["clase"].values
grupos = df["grupo"].values
archivos = df["archivo"].values

# ----------------------------------------------------------------------------
# 3) División entrenamiento / prueba (~75% / 25%)
#    StratifiedGroupKFold: mantiene la proporción de clases Y mantiene todas
#    las copias de una misma pose en el mismo lado.
# ----------------------------------------------------------------------------
divisor = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEMILLA)
idx_ent, idx_prueba = next(divisor.split(X, y, groups=grupos))
X_ent, y_ent, g_ent = X[idx_ent], y[idx_ent], grupos[idx_ent]
X_prueba, y_prueba = X[idx_prueba], y[idx_prueba]

# Comprobación: ningún grupo aparece en ambos conjuntos
assert not set(grupos[idx_ent]) & set(grupos[idx_prueba]), "¡Fuga de datos entre train y test!"
print(f"\nEntrenamiento: {len(X_ent)} imágenes | Prueba: {len(X_prueba)} imágenes")

# ----------------------------------------------------------------------------
# 4) Modelo: KNN. Mide distancias, así que las características se llevan a la
#    misma escala con StandardScaler (si no, "angulo_eje", que llega a 90,
#    dominaría a las densidades, que valen entre 0 y 1).
#    k, tipo de voto y distancia se eligen con validación cruzada agrupada
#    SOLO dentro del entrenamiento (la prueba no se toca).
# ----------------------------------------------------------------------------
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
tuberia = Pipeline([("escala", StandardScaler()), ("knn", KNeighborsClassifier())])

# k no puede ser mayor que las imágenes de un pliegue de entrenamiento
k_max = int(len(X_ent) * 0.8) - 1
valores_k = [k for k in [1, 3, 5, 7, 9, 11, 15, 21] if k <= k_max]

busqueda = GridSearchCV(
    tuberia,
    param_grid={
        "knn__n_neighbors": valores_k,
        "knn__weights": ["uniform", "distance"],     # todos votan igual / los cercanos pesan más
        "knn__metric": ["euclidean", "manhattan"],
    },
    cv=cv,
    scoring="f1",
)
busqueda.fit(X_ent, y_ent, groups=g_ent)
modelo = busqueda.best_estimator_
mejores = {k.replace("knn__", ""): v for k, v in busqueda.best_params_.items()}
print("Mejores parámetros:", mejores)

# Resultados de validación cruzada del modelo elegido (todas las métricas, media ± desv.)
METRICAS_CV = {"exactitud": "accuracy", "precision": "precision", "recall": "recall",
               "f1": "f1", "exactitud_balanceada": "balanced_accuracy", "auc_roc": "roc_auc"}
cvres = cross_validate(modelo, X_ent, y_ent, groups=g_ent, cv=cv, scoring=METRICAS_CV)
resultados_cv = {
    nombre: {"media": float(cvres[f"test_{nombre}"].mean()),
             "desv": float(cvres[f"test_{nombre}"].std())}
    for nombre in METRICAS_CV
}

# Matriz de confusión de la validación cruzada: cada imagen de entrenamiento se
# predice UNA vez, con un modelo que no la vio (ni a sus copias). Junta los 5 pliegues.
y_pred_cv = cross_val_predict(modelo, X_ent, y_ent, groups=g_ent, cv=cv)
cm_cv = confusion_matrix(y_ent, y_pred_cv, labels=[0, 1])

# Todas las combinaciones probadas, ordenadas de mejor a peor
res = pd.DataFrame(busqueda.cv_results_)
tabla_busqueda = pd.DataFrame({
    "k": res["param_knn__n_neighbors"],
    "voto": res["param_knn__weights"],
    "distancia": res["param_knn__metric"],
    "f1_cv": res["mean_test_score"].round(4),
    "desv": res["std_test_score"].round(4),
}).sort_values("f1_cv", ascending=False)
tabla_busqueda.to_csv("modelo/busqueda_knn.csv", index=False)

# ----------------------------------------------------------------------------
# 5) Evaluación en el conjunto de prueba (datos que el modelo nunca vio)
#    "riesgo" (1) es la clase positiva.
# ----------------------------------------------------------------------------
y_pred = modelo.predict(X_prueba)
y_prob = modelo.predict_proba(X_prueba)[:, 1]

exactitud = accuracy_score(y_prueba, y_pred)
precision = precision_score(y_prueba, y_pred, zero_division=0)
recall = recall_score(y_prueba, y_pred, zero_division=0)
f1 = f1_score(y_prueba, y_pred, zero_division=0)
exactitud_bal = balanced_accuracy_score(y_prueba, y_pred)
auc = roc_auc_score(y_prueba, y_prob) if len(set(y_prueba)) == 2 else float("nan")
exactitud_ent = accuracy_score(y_ent, modelo.predict(X_ent))

cm = confusion_matrix(y_prueba, y_pred, labels=[0, 1])
vn, fp, fn, vp = (int(v) for v in cm.ravel())
especificidad = vn / (vn + fp) if (vn + fp) else 0.0
vpn = vn / (vn + fn) if (vn + fn) else 0.0          # valor predictivo negativo

reporte = classification_report(y_prueba, y_pred, labels=[0, 1],
                                target_names=CLASES, zero_division=0, digits=3)

print("\n" + "=" * 60)
print("VALIDACIÓN CRUZADA (dentro del entrenamiento, modelo elegido)")
for nombre, r in resultados_cv.items():
    print(f"  {nombre:<22}{r['media']:.3f} ± {r['desv']:.3f}")
print("\nCONJUNTO DE PRUEBA (nunca visto)")
print(f"  Exactitud en entrenamiento: {exactitud_ent:.3f}")
print(f"  Exactitud en prueba:        {exactitud:.3f}")
print(f"  Exactitud balanceada:       {exactitud_bal:.3f}")
print(f"  Precisión (riesgo):         {precision:.3f}")
print(f"  Sensibilidad/Recall:        {recall:.3f}")
print(f"  Especificidad:              {especificidad:.3f}")
print(f"  Valor predictivo negativo:  {vpn:.3f}")
print(f"  F1 (riesgo):                {f1:.3f}")
print(f"  AUC-ROC:                    {auc:.3f}")
print("\nMATRIZ DE CONFUSIÓN (prueba)")
print(f"                      Predicho sin_riesgo   Predicho riesgo")
print(f"  Real sin_riesgo     VN = {vn:<16}  FP = {fp}")
print(f"  Real riesgo         FN = {fn:<16}  VP = {vp}")
print("\nMétricas calculadas desde la matriz:")
print(f"  Exactitud     = (VP+VN)/total = ({vp}+{vn})/{vp+vn+fp+fn} = {exactitud:.3f}")
print(f"  Precisión     = VP/(VP+FP)    = {vp}/{vp+fp} = {precision:.3f}")
print(f"  Sensibilidad  = VP/(VP+FN)    = {vp}/{vp+fn} = {recall:.3f}")
print(f"  Especificidad = VN/(VN+FP)    = {vn}/{vn+fp} = {especificidad:.3f}")
print(f"  F1            = 2·P·S/(P+S)   = {f1:.3f}")
cv_vn, cv_fp, cv_fn, cv_vp = (int(v) for v in cm_cv.ravel())
print(f"\nMATRIZ DE CONFUSIÓN (validación cruzada)\n  VN={cv_vn}  FP={cv_fp}\n  FN={cv_fn}  VP={cv_vp}")
print("\nReporte por clase:\n" + reporte)
if mejores["n_neighbors"] == 1 or mejores["weights"] == "distance":
    print("ℹ Con k=1 o voto por distancia, KNN siempre acierta en entrenamiento "
          "(cada imagen es su propio vecino). Por eso la exactitud de entrenamiento no "
          "indica sobreajuste aquí: fíjate en la validación cruzada y en la prueba.")
elif exactitud_ent - exactitud > 0.15:
    print("⚠ Mucha diferencia entre entrenamiento y prueba: posible sobreajuste.")

# ----------------------------------------------------------------------------
# 6) Gráficos
# ----------------------------------------------------------------------------
# 6a) Matrices de confusión 2x2: cada celda muestra cantidad, nombre y % de su fila
#     (el % de fila dice, de las imágenes de esa clase real, cuántas cayeron ahí).
def dibujar_matriz(matriz, titulo, archivo):
    nombres_celda = [["VN", "FP"], ["FN", "VP"]]
    fila_total = matriz.sum(axis=1, keepdims=True)
    pct = np.divide(matriz, fila_total, out=np.zeros_like(matriz, dtype=float),
                    where=fila_total > 0)
    fig, ax = plt.subplots(figsize=(5.2, 4.7))
    disp = ConfusionMatrixDisplay(matriz, display_labels=CLASES)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, include_values=False)
    umbral = matriz.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{nombres_celda[i][j]}\n{matriz[i, j]}\n({pct[i, j]:.0%})",
                    ha="center", va="center", fontsize=12,
                    color="white" if matriz[i, j] > umbral else "black")
    ax.set_xlabel("Predicción del modelo")
    ax.set_ylabel("Etiqueta real")
    ax.set_title(titulo)
    fig.savefig(archivo, dpi=150, bbox_inches="tight")
    plt.close(fig)


dibujar_matriz(cm, f"Matriz de confusión KNN (k={mejores['n_neighbors']})\n"
                   f"Conjunto de prueba ({len(y_prueba)} imágenes nunca vistas)",
               "modelo/matriz_confusion.png")
dibujar_matriz(cm_cv, f"Matriz de confusión KNN (k={mejores['n_neighbors']})\n"
                      f"Validación cruzada ({len(y_ent)} imágenes de entrenamiento)",
               "modelo/matriz_confusion_cv.png")

# 6b) Curva ROC en prueba
if len(set(y_prueba)) == 2:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    tfp, tvp, _ = roc_curve(y_prueba, y_prob)
    ax.plot(tfp, tvp, color="#2b6cb0", lw=2, label=f"KNN (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Azar")
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Tasa de verdaderos positivos (sensibilidad)")
    ax.set_title("Curva ROC (conjunto de prueba)")
    ax.legend(loc="lower right")
    fig.savefig("modelo/curva_roc.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

# 6c) F1 de validación cruzada según k (con el voto y la distancia elegidos)
sub = tabla_busqueda[(tabla_busqueda["voto"] == mejores["weights"])
                     & (tabla_busqueda["distancia"] == mejores["metric"])].sort_values("k")
fig, ax = plt.subplots(figsize=(6, 4))
ax.errorbar(sub["k"].astype(int), sub["f1_cv"], yerr=sub["desv"], marker="o",
            capsize=3, color="#2b6cb0")
ax.axvline(mejores["n_neighbors"], ls="--", color="#dd8452",
           label=f"k elegido = {mejores['n_neighbors']}")
ax.set_xlabel("k (número de vecinos)")
ax.set_ylabel("F1 en validación cruzada")
ax.set_title(f"Elección de k (voto={mejores['weights']}, distancia={mejores['metric']})")
ax.set_ylim(0, 1.05)
ax.legend()
fig.savefig("modelo/curva_k.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 6d) Importancia por permutación: KNN no tiene importancias propias. Se mide
#     cuánto baja el F1 en prueba al desordenar cada característica.
perm = permutation_importance(modelo, X_prueba, y_prueba, scoring="f1",
                              n_repeats=30, random_state=SEMILLA)
imp = perm.importances_mean
orden = np.argsort(imp)[::-1][:8]
fig, ax = plt.subplots(figsize=(6, 4))
ax.barh([NOMBRES_CARACTERISTICAS[i] for i in orden][::-1], imp[orden][::-1],
        xerr=perm.importances_std[orden][::-1], color="#2b6cb0", capsize=2)
ax.set_xlabel("Caída del F1 al desordenar la característica")
ax.set_title("Características más importantes (permutación)")
fig.savefig("modelo/importancia.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------------
# 7) Guardar modelo, vecinos de referencia y métricas
# ----------------------------------------------------------------------------
joblib.dump(modelo, "modelo/modelo.pkl")

# Imágenes de entrenamiento (en el mismo orden que usa el KNN): la web las usa
# para mostrar qué vecinos decidieron cada predicción.
pd.DataFrame({"archivo": archivos[idx_ent], "clase": y_ent}).to_csv(
    "modelo/vecinos_entrenamiento.csv", index=False)

with open("modelo/reporte_clasificacion.txt", "w", encoding="utf-8") as f:
    f.write(reporte)

with open("modelo/metricas.json", "w", encoding="utf-8") as f:
    json.dump({
        "modelo": "KNN",
        "exactitud": exactitud, "precision": precision, "recall": recall, "f1": f1,
        "especificidad": especificidad, "vpn": vpn,
        "exactitud_balanceada": exactitud_bal, "auc_roc": auc,
        "exactitud_entrenamiento": exactitud_ent,
        "validacion_cruzada": resultados_cv,
        "n_entrenamiento": int(len(X_ent)), "n_prueba": int(len(X_prueba)),
        "n_grupos": int(n_grupos),
        "matriz": {"VN": vn, "FP": fp, "FN": fn, "VP": vp},
        "matriz_cv": {"VN": cv_vn, "FP": cv_fp, "FN": cv_fn, "VP": cv_vp},
        "parametros": mejores,
        "importancia_permutacion": {NOMBRES_CARACTERISTICAS[i]: float(imp[i])
                                    for i in np.argsort(imp)[::-1]},
    }, f, indent=2, ensure_ascii=False)

print("\nTop 5 combinaciones probadas (validación cruzada):")
print(tabla_busqueda.head(5).to_string(index=False))
print("\nArchivos guardados en la carpeta modelo/")
