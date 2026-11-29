# Clasificación de posturas laborales con KNN

Aplicación web que clasifica imágenes de esqueletos en **RIESGO** o **SIN RIESGO** con un modelo K vecinos más cercanos (KNN).
Esta guía explica cómo ejecutar el proyecto.

---

## 1. Requisitos

- **Python 3.10, 3.11 o 3.12** ([descargar](https://www.python.org/downloads/)).
  En Windows, durante la instalación marca la casilla **"Add Python to PATH"**.

> ⚠️ Con Python 3.13 o superior falla la instalación de MediaPipe. En ese caso, borra la línea
> `mediapipe==0.10.14` del archivo `requirements.txt`: todo funciona igual, excepto la pestaña "Foto normal".

---

## 2. Descargar el proyecto

**Opción A, sin Git:** pulsa el botón verde **Code → Download ZIP**, descomprime el archivo
y abre una terminal dentro de la carpeta descomprimida.

**Opción B, con Git:**
```bash
git clone https://github.com/USUARIO/knn_proyecto.git
cd knn_proyecto
```

---

## 3. Instalar las librerías (solo la primera vez)

**Windows (PowerShell):**
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

El entorno está activo cuando la línea de la terminal empieza con `(venv)`.

> Si PowerShell muestra un error de "ejecución de scripts deshabilitada", ejecuta
> `Set-ExecutionPolicy -Scope Process Bypass` y vuelve a ejecutar `venv\Scripts\activate`.

---

## 4. Ejecutar la aplicación

El modelo ya viene entrenado en la carpeta `modelo/`, así que basta con:

```bash
streamlit run app.py
```

Se abre el navegador en `http://localhost:8501`. Para detener la aplicación, pulsa `Ctrl + C` en la terminal.

| Pestaña | Qué hacer |
|---|---|
| 🖼️ Clasificar esqueleto | Sube una imagen de la carpeta `dataset_esqueletos/` y verás si es RIESGO o SIN RIESGO, junto con las imágenes más parecidas que decidieron el resultado. |
| 📊 Validación del modelo | Revisa la matriz de confusión con datos nunca vistos o con validación cruzada. |
| 📷 Foto normal | Sube una foto real de una persona (modo experimental). |
| 🏆 Comparación de modelos | Revisa las tablas comparativas de los 6 modelos. |

> Cada vez que abras una terminal nueva, activa primero el entorno
> (`venv\Scripts\activate` en Windows o `source venv/bin/activate` en macOS/Linux).

---

## 5. (Opcional) Volver a entrenar el modelo

```bash
python entrenar.py            # entrena y valida el KNN (puede tardar varios minutos)
python comparar_modelos.py    # compara el KNN con otros 5 modelos
streamlit run app.py          # abre la aplicación con el modelo nuevo
```

Ejecuta los comandos en ese orden: `comparar_modelos.py` y `app.py` usan lo que genera `entrenar.py`.

---

## 6. (Opcional) Generar las figuras del informe

```bash
python figura_knn.py
python figuras_informe.py "dataset_esqueletos/riesgo/NOMBRE_DE_UNA_IMAGEN.jpg"
```

Las figuras se guardan en la carpeta `figuras/`.

---

## 7. Problemas frecuentes

| Problema | Solución |
|---|---|
| `python` no se reconoce como comando | Reinstala Python marcando "Add Python to PATH", o usa `py` en lugar de `python`. |
| Falla `pip install` en `mediapipe` | Tu versión de Python es 3.13 o superior: borra esa línea de `requirements.txt` (ver sección 1). |
| `ModuleNotFoundError` al ejecutar | El entorno no está activo: actívalo como en la sección 3. |
| La web dice "Todavía no hay modelo entrenado" | Falta la carpeta `modelo/`: ejecuta `python entrenar.py`. |
| El puerto 8501 está ocupado | Ejecuta `streamlit run app.py --server.port 8502`. |
