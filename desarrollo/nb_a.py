CELLS_A = [
("md", r"""# ¿Cuánto dinero hay en la foto?
## Conteo del monto en un grupo de monedas: enfoque clásico vs. aprendizaje profundo

## 1. Título, integrantes y objetivo
**Curso:** Procesamiento de Imágenes 2026-2 · Trabajo final
**Alternativa del enunciado:** 14 — Conteo de piezas pequeñas sobre una mesa
**Tarea principal:** conteo (el monto total de la foto). La detección de cada moneda es un paso intermedio.

**Integrantes:**
- [Integrante 1]
- [Integrante 2]
- [Integrante 3]
- [Integrante 4]

### Objetivo
Comparar, sobre **la misma tarea y el mismo conjunto de prueba**, una solución clásica (normalización de iluminación + transformada de Hough + características de color y tamaño + SVM) y una solución profunda (detector **YOLO11n** preentrenado y ajustado con *fine-tuning*) para calcular **cuánto dinero hay en una foto con varias monedas**. La comparación considera calidad de resultados, costo computacional, cantidad de datos necesaria y comportamiento en distintas condiciones (monedas separadas, en contacto, iluminación alterada y ruido/desenfoque), para concluir **cuándo conviene cada enfoque**."""),

("md", r"""### Mapa del notebook frente a la rúbrica

| Sección | Contenido | Criterio de la rúbrica |
|---|---|---|
| Inicio | Instrucciones de ejecución, dependencias, datos, pesos y versiones | Notebook: organización, ejecución y reproducibilidad |
| 2 | Problema, utilidad, procedencia de los datos, ejemplos y dificultades | Definición del problema y dataset |
| 3 | Particiones por bloque de captura, verificación de fuga, *augmentation* solo en entrenamiento | Validez de la comparación |
| 4 | Enfoque clásico: qué información usa, cómo se eligieron los parámetros, cuándo debería funcionar | Implementación clásica |
| 5 | Enfoque profundo: justificación del modelo, preprocesamiento, configuración y entrenamiento | Implementación profunda |
| 6 | Mismas métricas y mismo conjunto de prueba, 4 condiciones + control, tiempo, recursos y datos | Comparación experimental y condiciones |
| 7 | Aciertos y errores, Grad-CAM, espacio de características, sesgos | Explicabilidad y análisis crítico |
| 8 | Conclusiones, limitaciones, recomendación y referencias | Defensa de conclusiones |"""),

("md", r"""## Instrucciones de ejecución, dependencias, datos y pesos

**Hardware:** la celda de configuración imprime el hardware usado (CPU, GPU y RAM). El notebook detecta solo si hay una GPU NVIDIA: si la hay, YOLO se entrena e infiere en ella; si no, en CPU. El desarrollo inicial se hizo en una laptop sin GPU, donde YOLO tardaba ~8 min por época; con GPU, el entrenamiento completo baja a minutos.

1. **Dependencias** (también en `requirements.txt`):
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install torch torchvision          # con GPU NVIDIA: la versión CUDA (ver pytorch.org); sin GPU: --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```
2. **Datos:** la celda de la sección 2 descarga automáticamente el dataset *Brazilian Coins* (versión 2, con anotaciones) desde Kaggle (~1 GB) y extrae solo la carpeta `COCO_labelme_regression`. También puede descargarse a mano desde https://www.kaggle.com/datasets/lgmoneda/br-coins y descomprimirse en `data/raw/`.
3. **Pesos:** `pesos/yolo11n_monedas_best.pt` (YOLO entrenado con todo el conjunto de entrenamiento), `pesos/yolo11n_monedas_10pct_best.pt` (YOLO entrenado con el 10 %) y `pesos/clasico_svm.joblib` (clasificador del método clásico). Los registros de entrenamiento están en `runs/`.
4. **Modo automático (por defecto, `ENTRENAR_YOLO = None`):** si en `pesos/` faltan los pesos de YOLO, el notebook entrena los dos modelos (100 % y 10 % de los datos) y los guarda; si ya están, los carga y solo reproduce la evaluación (~10 min). El método clásico se reentrena siempre porque tarda pocos minutos.
5. **Forzar el reentrenamiento:** `ENTRENAR_YOLO = True` (≈3 h en CPU; minutos con GPU). `ENTRENAR_YOLO = False` exige que los pesos existan.
6. Las figuras principales se guardan también en `figuras/`. La partición usada queda en `particiones.csv`."""),

("code", r"""# ---- Configuración general --------------------------------------------------------------
ENTRENAR_YOLO = None           # None: entrena solo si faltan los pesos · True: reentrena · False: carga los pesos guardados

import os, sys, json, math, time, glob, zlib, shutil, platform, warnings, subprocess, collections
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import matplotlib
import matplotlib.pyplot as plt
import torch, torchvision, sklearn, skimage, joblib, psutil
import ultralytics
from ultralytics import YOLO
warnings.filterwarnings("ignore", category=FutureWarning)

DISPOSITIVO = 0 if torch.cuda.is_available() else "cpu"     # YOLO usa la primera GPU NVIDIA si existe

BASE = Path.cwd()
DATA_RAW = BASE / "data" / "raw"
CARPETA_IMGS = DATA_RAW / "COCO_labelme_regression" / "regression"
YOLO_DIR = BASE / "data" / "yolo"
PESOS = BASE / "pesos"; RUNS = BASE / "runs"; FIGS = BASE / "figuras"
for p in (PESOS, RUNS, FIGS):
    p.mkdir(parents=True, exist_ok=True)

SEMILLA = 0
np.random.seed(SEMILLA); torch.manual_seed(SEMILLA)
pd.set_option("display.precision", 3); pd.set_option("display.width", 140)
plt.rcParams.update({"figure.dpi": 100, "axes.grid": False, "font.size": 10})

def guardar_fig(nombre):
    plt.savefig(FIGS / f"{nombre}.png", dpi=130, bbox_inches="tight")

print("Python", platform.python_version(), "|", platform.platform())
print("CPU:", platform.processor() or "-", "| núcleos lógicos:", os.cpu_count(),
      "| RAM total: %.1f GB" % (psutil.virtual_memory().total / 1e9))
print("GPU CUDA disponible:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "YOLO correrá en CPU")
for m in (np, pd, cv2, sklearn, skimage, torch, torchvision, ultralytics, matplotlib):
    print(f"  {m.__name__:<12} {m.__version__}")"""),

("md", r"""## 2. Problema y dataset

### 2.1 Problema y utilidad
Contar monedas a mano es lento y propenso a errores (cajas, alcancías, puntos de venta). Además, un sistema que diga el monto de un grupo de monedas puede **ayudar a personas con discapacidad visual**, que es justamente la motivación del autor del dataset. El sistema recibe una foto cenital de varias monedas sobre una mesa y debe devolver la lista de monedas con su valor y el **monto total**, por ejemplo *“6 monedas, R$ 1,05”*.

**Resultado esperado:** el monto exacto en la mayoría de las fotos y, cuando falle, un error pequeño y explicable (por ejemplo, confundir una moneda de 5 centavos con una de 50).

### 2.2 Procedencia de los datos
- **Dataset:** *Brazilian Coins* (Luis Moneda, 2016), versión 2 con anotaciones de David Yonekura y Elloá Guedes (2020), publicada en Kaggle (`lgmoneda/br-coins`) y en IEEE DataPort como *Brazilian Coin Detection Dataset* (DOI 10.21227/kj4c-y809). Licencia **CC BY-NC-SA 4.0** (uso no comercial, compatible con un trabajo académico).
- **Captura:** fotos de 640×480 px tomadas con celular desde una estructura fija, sobre fondo claro, con la distancia y la iluminación aproximadamente constantes (según el autor, la iluminación es lo que más varía).
- **Categorías:** 5 denominaciones de la segunda familia del real: 5, 10, 25 y 50 centavos y 1 real.
- **Anotaciones:** un JSON de *labelme* por imagen. Cada moneda es un **círculo** (centro + punto del borde) o, si está cortada, un **polígono**. También hay polígonos con la etiqueta `finger` (dedos del fotógrafo). El valor total de la foto está en el nombre del archivo: `90_1477854720.jpg` = 90 centavos, tomada en el instante Unix 1477854720.

Usamos la carpeta `COCO_labelme_regression`, que contiene las 6.021 imágenes (con una y con varias monedas) y sus anotaciones."""),

("code", r"""# ---- Descarga de los datos (solo si no están) ------------------------------------------
URL_KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/lgmoneda/br-coins"
if not CARPETA_IMGS.exists():
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_RAW / "br-coins.zip"
    if not zip_path.exists():
        print("Descargando ~1 GB desde Kaggle...")
        subprocess.run(["curl", "-L", "--fail", "-o", str(zip_path), URL_KAGGLE], check=True)
    import zipfile
    with zipfile.ZipFile(zip_path) as z:
        miembros = [m for m in z.namelist() if m.startswith("COCO_labelme_regression/")]
        z.extractall(DATA_RAW, members=miembros)
n_jpg = len(list(CARPETA_IMGS.glob("*.jpg"))); n_json = len(list(CARPETA_IMGS.glob("*.json")))
print(f"Imágenes: {n_jpg} | anotaciones labelme: {n_json}")"""),

("code", r"""# ---- Lectura de anotaciones -------------------------------------------------------------
VALORES = [5, 10, 25, 50, 100]                 # centavos; el índice es el id de clase
NOMBRES = ["5c", "10c", "25c", "50c", "1R"]
VAL2ID = {v: i for i, v in enumerate(VALORES)}
COLORES = ["#c8553d", "#d4a017", "#7d5ba6", "#6c757d", "#2a9d8f"]   # uno por clase (figuras)
MARGEN_CONTACTO = 2.0                           # px: dos monedas "se tocan" si d < r1 + r2 + margen

def leer_anotacion(json_path):
    # Cada moneda: (clase, cx, cy, r, x0, y0, x1, y1, tipo_de_forma)
    j = json.load(open(json_path))
    base = Path(json_path).stem
    valor, ts = map(int, base.split("_"))
    monedas, n_dedos = [], 0
    for s in j["shapes"]:
        p = np.asarray(s["points"], float)
        if not s["label"].isdigit():              # 'finger'
            n_dedos += 1
            continue
        cid = VAL2ID[int(s["label"])]
        if s["shape_type"] == "circle":
            (cx, cy), r = p[0], float(np.linalg.norm(p[1] - p[0]))
            x0, y0, x1, y1 = cx - r, cy - r, cx + r, cy + r
        else:                                       # moneda parcial (polígono)
            x0, y0 = p.min(0); x1, y1 = p.max(0)
            cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2
        W, H = j["imageWidth"], j["imageHeight"]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        monedas.append((cid, float(cx), float(cy), float(r), float(x0), float(y0), float(x1), float(y1), s["shape_type"]))
    return dict(nombre=base, valor=valor, ts=ts, monedas=monedas, n_dedos=n_dedos, tam=(j["imageWidth"], j["imageHeight"]))

def hay_contacto(monedas, margen=MARGEN_CONTACTO):
    for a in range(len(monedas)):
        for b in range(a + 1, len(monedas)):
            if math.hypot(monedas[a][1] - monedas[b][1], monedas[a][2] - monedas[b][2]) < monedas[a][3] + monedas[b][3] + margen:
                return True
    return False

anots = [leer_anotacion(f) for f in sorted(CARPETA_IMGS.glob("*.json"))]
GT = {a["nombre"]: a["monedas"] for a in anots}
df = pd.DataFrame([dict(nombre=a["nombre"], valor=a["valor"], ts=a["ts"], n_monedas=len(a["monedas"]),
                        n_dedos=a["n_dedos"], contacto=hay_contacto(a["monedas"]),
                        parcial=any(m[8] != "circle" for m in a["monedas"]),
                        suma_etiquetas=sum(VALORES[m[0]] for m in a["monedas"])) for a in anots])
df["tipo"] = np.where(df.n_monedas == 1, "una", "varias")
df = df.sort_values("ts").reset_index(drop=True)

# Control de calidad: el valor del nombre del archivo debe coincidir con la suma de las etiquetas
inconsistentes = df[df.valor != df.suma_etiquetas]
print("Imágenes:", len(df), "| monedas anotadas:", int(df.n_monedas.sum()))
print("Imágenes cuyo valor no coincide con la suma de sus etiquetas:", len(inconsistentes))
print("Tamaños de imagen (ancho, alto):", dict(collections.Counter(a["tam"] for a in anots)))"""),

("code", r"""# ---- Estadísticas del dataset -----------------------------------------------------------
todas = [(m[0], m[3], m[8]) for n in df.nombre for m in GT[n]]
clases = np.array([t[0] for t in todas]); radios = np.array([t[1] for t in todas]); formas = [t[2] for t in todas]
resumen_clases = pd.DataFrame({
    "monedas": [int((clases == c).sum()) for c in range(5)],
    "radio medio (px)": [radios[clases == c].mean() for c in range(5)],
    "desv. radio (px)": [radios[clases == c].std() for c in range(5)],
    "diámetro real (mm)": [22, 20, 25, 23, 27]}, index=NOMBRES)
display(resumen_clases)
print("Formas:", collections.Counter(formas), "| imágenes con dedos:", int((df.n_dedos > 0).sum()),
      "| imágenes con monedas cortadas:", int(df.parcial.sum()))
print("Imágenes con una moneda:", int((df.tipo == 'una').sum()), "| con varias:", int((df.tipo == 'varias').sum()),
      "| con monedas en contacto:", int(df.contacto.sum()))
print("Monto por foto: de R$ %.2f a R$ %.2f" % (df.valor.min() / 100, df.valor.max() / 100))

fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
ax[0].bar(NOMBRES, resumen_clases.monedas, color=COLORES); ax[0].set_title("Monedas por denominación")
ax[1].hist(df.n_monedas, bins=np.arange(0.5, 15.5), color="#457b9d", rwidth=0.85); ax[1].set_title("Monedas por imagen"); ax[1].set_xlabel("n.º de monedas")
ax[2].boxplot([radios[clases == c] for c in range(5)], tick_labels=NOMBRES, showfliers=False)
ax[2].set_title("Radio anotado (px) por denominación"); ax[2].set_ylabel("px")
plt.tight_layout(); guardar_fig("02_estadisticas"); plt.show()"""),

("code", r"""# ---- Ejemplos representativos y dificultades ----------------------------------------------
def leer(nombre):
    return cv2.imread(str(CARPETA_IMGS / f"{nombre}.jpg"))

def dibujar_gt(img, monedas, grosor=2):
    out = img.copy()
    for (cid, cx, cy, r, *_r) in monedas:
        cv2.circle(out, (int(cx), int(cy)), int(r), (0, 255, 0), grosor)
        cv2.putText(out, NOMBRES[cid], (int(cx) - 14, int(cy) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    return out

rng_vis = np.random.default_rng(3)
ejemplos = []
for c in range(5):   # una moneda de cada denominación
    cand = [n for n in df[df.tipo == "una"].nombre if GT[n][0][0] == c]
    ejemplos.append((cand[rng_vis.integers(len(cand))], f"Una moneda: {NOMBRES[c]}"))
ejemplos.append((df[(df.tipo == "varias") & ~df.contacto].nombre.iloc[2000], "Varias, separadas"))
ejemplos.append((df[df.contacto].nombre.iloc[300], "Monedas en contacto"))
ejemplos.append((df[df.n_dedos > 0].nombre.iloc[5], "Con dedos (distractor)"))
fig, ax = plt.subplots(2, 4, figsize=(16, 6.4))
for a, (n, t) in zip(ax.ravel(), ejemplos):
    a.imshow(cv2.cvtColor(dibujar_gt(leer(n), GT[n]), cv2.COLOR_BGR2RGB))
    a.set_title(f"{t}\n{n}.jpg (R$ {int(n.split('_')[0]) / 100:.2f})", fontsize=9); a.axis("off")
plt.tight_layout(); guardar_fig("02_ejemplos"); plt.show()"""),

("md", r"""**Lectura de las estadísticas y dificultades esperadas**

- **El tamaño no basta:** a distancia fija el radio es muy estable (desviación ≈1–2 px), pero 5c (22 mm) y 50c (23 mm) difieren en solo ~1 px de radio, y 25c y 1R en ~2 px. El color separa esos pares: 5c es cobriza, 50c plateada, 25c dorada y 1R bimetálica (centro plateado y anillo dorado).
- **Desbalance:** hay ~8 veces más monedas de 5c que de 1R. Por eso se reportan métricas por clase y no solo la exactitud global.
- **Iluminación:** la misma moneda cambia mucho de color y brillo según cómo refleja la luz.
- **Monedas en contacto (847 imágenes), dedos (53) y monedas cortadas por el borde (9)** son los casos difíciles naturales del dataset.
- **Control de calidad:** el valor del nombre de archivo coincide con la suma de las etiquetas en las 6.021 imágenes, así que el monto real de cada foto es confiable."""),

("md", r"""## 3. Preparación de datos y particiones

### 3.1 ¿Por qué no sirve una partición aleatoria?
El nombre de cada archivo incluye el instante de captura, lo que permite reconstruir **cómo se tomaron las fotos**: en **ráfagas, una cada ~6 segundos**, moviendo las mismas monedas entre disparos. Dos fotos consecutivas suelen tener **las mismas monedas** y, a veces, casi en la misma posición. Si se reparten al azar, una foto de prueba tendría “gemelas” en entrenamiento y las métricas saldrían infladas (**fuga de datos**). La celda siguiente lo cuantifica."""),

("code", r"""# ---- Estructura temporal de la captura ---------------------------------------------------
GAP_BLOQUE = 15 * 60                                  # pausa (s) que separa bloques de captura
df["bloque"] = (df.ts.diff().fillna(0) > GAP_BLOQUE).cumsum().astype(int)
dif = df.ts.diff().dropna()
print("Mediana entre fotos consecutivas: %.0f s | percentil 95: %.0f s" % (dif.median(), dif.quantile(0.95)))
print("Bloques de captura (pausas > 15 min):", df.bloque.nunique())

def disposicion_casi_igual(m1, m2, tol=5.0):
    # True si las dos fotos tienen las mismas monedas en (casi) la misma posición
    if len(m1) != len(m2) or sorted(m[0] for m in m1) != sorted(m[0] for m in m2):
        return False
    usadas = set()
    for a in m1:
        cand = [(math.hypot(a[1] - b[1], a[2] - b[2]), k) for k, b in enumerate(m2) if k not in usadas and b[0] == a[0]]
        d, k = min(cand); usadas.add(k)
        if d > tol:
            return False
    return True

consec = [(a, b) for a, b in zip(df.nombre[:-1], df.nombre[1:]) if len(GT[a]) > 1 and len(GT[b]) > 1]
mismas = sum(sorted(m[0] for m in GT[a]) == sorted(m[0] for m in GT[b]) for a, b in consec)
gemelas = sum(disposicion_casi_igual(GT[a], GT[b]) for a, b in consec)
print(f"Pares consecutivos de fotos con varias monedas: {len(consec)}")
print(f"  ...con exactamente las mismas monedas: {mismas} ({mismas / len(consec):.0%})")
print(f"  ...prácticamente idénticas (todas las monedas a < 5 px): {gemelas}")

bloques = df.groupby("bloque").agg(inicio=("ts", "min"), fin=("ts", "max"), imagenes=("nombre", "size"),
                                   una=("tipo", lambda s: int((s == "una").sum())),
                                   varias=("tipo", lambda s: int((s == "varias").sum())),
                                   contacto=("contacto", "sum"))
bloques["inicio"] = pd.to_datetime(bloques.inicio, unit="s"); bloques["duración (min)"] = ((bloques.fin - df.groupby("bloque").ts.min()) / 60).round(1)
bloques = bloques.drop(columns="fin")
for c in range(5):
    bloques[NOMBRES[c]] = [sum(m[0] == c for n in df[df.bloque == b].nombre for m in GT[n]) for b in bloques.index]
display(bloques)"""),

("md", r"""### 3.2 Regla de partición
- Las fotos se agrupan en **bloques de captura** separados por pausas de más de 15 minutos (26 bloques). **Un bloque completo va a una sola partición**, así ninguna ráfaga queda repartida.
- **Fotos con varias monedas (la tarea principal):** partición **temporal**. Los últimos bloques (17-nov, noche) van a prueba hasta cubrir ≥15 % de estas fotos; los anteriores (17-nov, madrugada) a validación hasta ≥12 %; el resto (29 y 30-oct) a entrenamiento. Esto además evalúa si los modelos funcionan en una sesión de captura **posterior** a la de entrenamiento, como ocurriría en uso real.
- **Fotos con una moneda:** cada bloque contiene solo algunas denominaciones (el autor fotografiaba por tipo), así que se eligen los bloques de validación y prueba de modo que **cubran las cinco clases** en prueba (bloques 1 y 3) y aporten variedad en validación (bloques 0, 2, 4 y 6).
- Proporción final aproximada: 72 % entrenamiento, 12,5 % validación y 15 % prueba.
- **Uso de cada partición:** entrenamiento para aprender; validación para elegir parámetros, umbrales y la época de YOLO; **prueba solo para la evaluación final**."""),

("code", r"""# ---- Asignación de particiones -----------------------------------------------------------
BLOQUES_UNA_PRUEBA = [1, 3]
BLOQUES_UNA_VAL = [0, 2, 4, 6]

def asignar_particiones(df, frac_prueba=0.15, frac_val=0.12):
    part = pd.Series("entrenamiento", index=df.index)
    part[df.bloque.isin(BLOQUES_UNA_PRUEBA) & (df.tipo == "una")] = "prueba"
    part[df.bloque.isin(BLOQUES_UNA_VAL) & (df.tipo == "una")] = "validacion"
    multi = df[df.tipo == "varias"]
    total, acum, destino = len(multi), 0, "prueba"
    for b, n in multi.groupby("bloque").size().sort_index(ascending=False).items():
        if destino == "entrenamiento":
            break
        part[(df.bloque == b) & (df.tipo == "varias")] = destino
        acum += n
        if destino == "prueba" and acum >= frac_prueba * total:
            destino, acum = "validacion", 0
        elif destino == "validacion" and acum >= frac_val * total:
            destino = "entrenamiento"
    out = df.copy(); out["particion"] = part
    return out

df = asignar_particiones(df)
ORDEN_P = ["entrenamiento", "validacion", "prueba"]
tabla = pd.crosstab(df.particion, df.tipo).reindex(ORDEN_P)
tabla["total"] = tabla.sum(axis=1); tabla["% del total"] = (100 * tabla.total / len(df)).round(1)
tabla["con contacto"] = df.groupby("particion").contacto.sum().reindex(ORDEN_P)
for c in range(5):
    tabla[NOMBRES[c]] = [sum(m[0] == c for n in df[df.particion == p].nombre for m in GT[n]) for p in ORDEN_P]
display(tabla)
print(df.groupby(["particion", "tipo"]).bloque.unique())"""),

("code", r"""# ---- Verificación de fuga: ¿hay fotos casi idénticas entre particiones? -----------------
def contar_gemelas(nombres_a, nombres_b):
    # n.º de fotos de 'a' (con varias monedas) que tienen una gemela (misma disposición) en 'b'
    indice = collections.defaultdict(list)
    for n in nombres_b:
        if len(GT[n]) > 1:
            indice[tuple(sorted(m[0] for m in GT[n]))].append(n)
    total = 0
    for n in nombres_a:
        if len(GT[n]) > 1:
            clave = tuple(sorted(m[0] for m in GT[n]))
            total += any(disposicion_casi_igual(GT[n], GT[o]) for o in indice.get(clave, []))
    return total

P = {p: df[df.particion == p].nombre.tolist() for p in ORDEN_P}
rng_split = np.random.default_rng(SEMILLA)
perm = rng_split.permutation(df.nombre.values)
n_te, n_va = len(P["prueba"]), len(P["validacion"])
azar = {"prueba": perm[:n_te], "validacion": perm[n_te:n_te + n_va], "entrenamiento": perm[n_te + n_va:]}
fuga = pd.DataFrame({
    "partición por bloques (la usada)": [contar_gemelas(P["prueba"], P["entrenamiento"]), contar_gemelas(P["validacion"], P["entrenamiento"])],
    "partición aleatoria (contraejemplo)": [contar_gemelas(azar["prueba"], azar["entrenamiento"]), contar_gemelas(azar["validacion"], azar["entrenamiento"])]},
    index=["fotos de prueba con gemela en entrenamiento", "fotos de validación con gemela en entrenamiento"])
display(fuga)
ts = df.set_index("nombre").ts
def sep_min_horas(a, b):
    ta, tb = np.sort(ts[a].values), np.sort(ts[b].values)
    idx = np.clip(np.searchsorted(tb, ta), 1, len(tb) - 1)
    return min(np.abs(ta - tb[idx]).min(), np.abs(ta - tb[idx - 1]).min()) / 3600
print("Separación temporal mínima prueba–entrenamiento: %.2f h | validación–entrenamiento: %.2f h | prueba–validación: %.2f h"
      % (sep_min_horas(P["prueba"], P["entrenamiento"]), sep_min_horas(P["validacion"], P["entrenamiento"]), sep_min_horas(P["prueba"], P["validacion"])))
df[["nombre", "valor", "ts", "n_monedas", "contacto", "bloque", "particion"]].to_csv(BASE / "particiones.csv", index=False)
print("Partición guardada en particiones.csv")"""),

("md", r"""### 3.3 Formato para YOLO y *data augmentation*
- Para YOLO, cada moneda anotada se convierte en una caja `clase cx cy w h` (normalizada) a partir de su círculo o polígono. Las imágenes no se copian: se crean enlaces duros en `data/yolo/images/{train,val,test}`.
- **El *data augmentation* se aplica únicamente al entrenamiento.** Ultralytics lo aplica en línea solo al *dataloader* de entrenamiento (mosaico, volteos, color HSV, escala y traslación). Validación y prueba se leen sin modificar.
- El método clásico **no usa aumento de datos**: sus parámetros se fijan con validación y su clasificador se entrena con las detecciones reales de las fotos de entrenamiento.
- Las variaciones de iluminación y ruido de la sección 6 **no son aumento de datos**: son condiciones de evaluación que se aplican solo a copias de las imágenes de prueba."""),

("code", r"""# ---- Exportación al formato YOLO ---------------------------------------------------------
SPLIT_YOLO = {"entrenamiento": "train", "validacion": "val", "prueba": "test"}
for s in SPLIT_YOLO.values():
    (YOLO_DIR / "images" / s).mkdir(parents=True, exist_ok=True); (YOLO_DIR / "labels" / s).mkdir(parents=True, exist_ok=True)
for _, f in df.iterrows():
    s = SPLIT_YOLO[f.particion]
    dst = YOLO_DIR / "images" / s / f"{f.nombre}.jpg"
    if not dst.exists():
        try:
            os.link(CARPETA_IMGS / f"{f.nombre}.jpg", dst)
        except OSError:
            shutil.copy2(CARPETA_IMGS / f"{f.nombre}.jpg", dst)
    with open(YOLO_DIR / "labels" / s / f"{f.nombre}.txt", "w") as fh:
        for (cid, cx, cy, r, x0, y0, x1, y1, _t) in GT[f.nombre]:
            fh.write(f"{cid} {(x0 + x1) / 1280:.6f} {(y0 + y1) / 960:.6f} {(x1 - x0) / 640:.6f} {(y1 - y0) / 480:.6f}\n")
def escribir_yaml(ruta, train="images/train"):
    with open(ruta, "w") as fh:
        fh.write(f"path: {YOLO_DIR.resolve()}\ntrain: {train}\nval: images/val\ntest: images/test\nnames:\n")
        fh.write("".join(f"  {i}: '{n}'\n" for i, n in enumerate(NOMBRES)))
escribir_yaml(YOLO_DIR / "monedas.yaml")

# Subconjunto aleatorio del 10 % del entrenamiento (para el experimento de cantidad de datos)
tr_ord = sorted(P["entrenamiento"])
idx10 = np.random.default_rng(SEMILLA).permutation(len(tr_ord))[:round(0.10 * len(tr_ord))]
SUB10 = sorted(np.array(tr_ord)[idx10].tolist())
with open(YOLO_DIR / "train_10pct.txt", "w") as fh:
    fh.writelines(str((YOLO_DIR / "images" / "train" / f"{n}.jpg").resolve()) + "\n" for n in SUB10)
escribir_yaml(YOLO_DIR / "monedas_10pct.yaml", train="train_10pct.txt")
print({s: len(list((YOLO_DIR / 'images' / s).glob('*.jpg'))) for s in SPLIT_YOLO.values()}, "| subconjunto 10 %:", len(SUB10))"""),
]
