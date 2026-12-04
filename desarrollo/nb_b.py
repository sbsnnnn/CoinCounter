CELLS_B = [
("md", r"""### 3.4 Métricas comunes a ambos enfoques
Se definen aquí porque también se usan en validación para elegir parámetros. **Ambos métodos se evalúan con exactamente las mismas funciones:**

- **Tarea principal (conteo del monto):** error absoluto medio del monto en reales (**MAE**), porcentaje de fotos con el **monto exacto**, error de conteo de monedas y porcentaje de fotos con **sobreconteo** o **subconteo**.
- **Detección por moneda:** una predicción es correcta si su caja tiene **IoU ≥ 0,5** con una moneda real **de la misma denominación** (emparejamiento voraz por confianza, como en COCO). Con eso se calculan *precision*, *recall* y F1.
- **mAP@0,5** y **mAP@0,5:0,95**: precisión media por clase (interpolación de 101 puntos de COCO), promediada sobre las 5 denominaciones. Los círculos del método clásico se convierten en su caja circunscrita.
- **Matriz de confusión** entre denominaciones, con una fila para las falsas detecciones (fondo) y una columna para las monedas no detectadas.

Cada método tiene un **umbral de confianza** para decidir qué detecciones cuentan; ambos umbrales se eligen en validación. El AP usa todas las detecciones, sin umbral."""),

("code", r"""# ---- Métricas ------------------------------------------------------------------------------
NC = 5
VAL_ARR = np.array(VALORES)

def iou_matriz(a, b):
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)

def emparejar(ious, pcl, ps, gcl, iou_min=0.5, con_clase=True):
    # Emparejamiento voraz por confianza; devuelve pares (i_pred, j_real) y vector de aciertos
    n, m = len(ps), len(gcl); tp = np.zeros(n, bool); pares = []
    if n == 0 or m == 0:
        return pares, tp
    M = np.where(pcl[:, None] == gcl[None, :], ious, 0.0) if con_clase else ious.copy()
    usado = np.zeros(m, bool)
    for i in np.argsort(-ps, kind="stable"):
        fila = np.where(usado, -1.0, M[i]); j = int(fila.argmax())
        if fila[j] >= iou_min:
            usado[j] = True; tp[i] = True; pares.append((i, j))
    return pares, tp

def ap_101(scores, tp, n_gt):
    if n_gt == 0:
        return np.nan
    if len(scores) == 0:
        return 0.0
    o = np.argsort(-np.asarray(scores), kind="stable"); tp = np.asarray(tp)[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    return float(np.mean([prec[k] if k < len(prec) else 0.0 for k in idx]))

def gt_de(nombre):
    ms = GT[nombre]
    return dict(cajas=np.array([m[4:8] for m in ms], float).reshape(-1, 4), clases=np.array([m[0] for m in ms], int))

UMBRALES_IOU = np.round(np.arange(0.5, 0.96, 0.05), 2)

def evaluar(preds, nombres, umbral, ap=True):
    # preds: nombre -> dict(cajas, clases, scores). Devuelve (resumen, por_imagen, confusión, AP por clase@0.5)
    filas, conf = [], np.zeros((NC + 1, NC + 1), int)
    acum = {t: {c: [[], [], 0] for c in range(NC)} for t in (UMBRALES_IOU if ap else [])}
    tp_t = fp_t = fn_t = 0
    for n in nombres:
        g, p = gt_de(n), preds[n]
        gc, gcl = g["cajas"], g["clases"]
        pc, pcl, ps = np.asarray(p["cajas"], float).reshape(-1, 4), np.asarray(p["clases"], int), np.asarray(p["scores"], float)
        ious = iou_matriz(pc, gc)
        for t in acum:                                   # AP: todas las predicciones
            _, tpa = emparejar(ious, pcl, ps, gcl, t)
            for c in range(NC):
                k = pcl == c
                acum[t][c][0] += ps[k].tolist(); acum[t][c][1] += tpa[k].tolist(); acum[t][c][2] += int((gcl == c).sum())
        k = ps >= umbral                                   # decisión: solo sobre el umbral
        dcl, ds, di = pcl[k], ps[k], ious[k]
        _, tpd = emparejar(di, dcl, ds, gcl, 0.5, True)
        tp = int(tpd.sum()); fp = len(dcl) - tp; fn = len(gcl) - tp
        tp_t += tp; fp_t += fp; fn_t += fn
        pares, _ = emparejar(di, dcl, ds, gcl, 0.5, False)
        pi, gj = {i for i, _ in pares}, {j for _, j in pares}
        for i, j in pares:
            conf[gcl[j], dcl[i]] += 1
        for i in set(range(len(dcl))) - pi:
            conf[NC, dcl[i]] += 1
        for j in set(range(len(gcl))) - gj:
            conf[gcl[j], NC] += 1
        filas.append(dict(nombre=n, n_real=len(gcl), n_pred=len(dcl), monto_real=int(VAL_ARR[gcl].sum()),
                          monto_pred=int(VAL_ARR[dcl].sum()) if len(dcl) else 0, tp=tp, fp=fp, fn=fn))
    d = pd.DataFrame(filas); err = (d.monto_pred - d.monto_real) / 100
    Pr, Re = tp_t / max(tp_t + fp_t, 1), tp_t / max(tp_t + fn_t, 1)
    res = {"imágenes": len(d), "monedas": int(d.n_real.sum()),
           "MAE monto (R$)": float(err.abs().mean()), "monto exacto (%)": float((err == 0).mean() * 100),
           "MAE conteo": float((d.n_pred - d.n_real).abs().mean()), "conteo exacto (%)": float((d.n_pred == d.n_real).mean() * 100),
           "sobreconteo (%)": float((d.n_pred > d.n_real).mean() * 100), "subconteo (%)": float((d.n_pred < d.n_real).mean() * 100),
           "precision": Pr, "recall": Re, "F1": 2 * Pr * Re / max(Pr + Re, 1e-9)}
    ap50 = None
    if ap:
        aps = {t: [ap_101(*acum[t][c]) for c in range(NC)] for t in acum}
        ap50 = aps[0.5]
        res["mAP@0.5"] = float(np.nanmean(aps[0.5])); res["mAP@0.5:0.95"] = float(np.mean([np.nanmean(aps[t]) for t in aps]))
    return res, d, conf, ap50"""),

("md", r"""## 4. Enfoque clásico

### 4.1 Qué hace y qué información usa
El método resuelve el problema en cuatro pasos, todos con técnicas vistas en el curso:

1. **Normalización de iluminación y color (procesamiento de color):** el fondo (papel) se estima con un **cierre morfológico** en baja resolución, que borra los objetos oscuros pequeños (las monedas). Después la imagen se divide canal por canal por ese fondo. Así el papel queda en ≈1 en los tres canales: se corrigen a la vez la **iluminación no uniforme** y el **balance de blancos**.
2. **Segmentación por umbral + morfología:** los píxeles más oscuros que el papel forman la máscara de monedas (apertura, cierre y relleno de agujeros para los brillos).
3. **Detección de círculos con la transformada de Hough** (gradiente). Se descartan los círculos cuyo interior no está en la máscara. Como alternativa se implementó la **transformada de distancia + watershed**, la técnica clásica para separar objetos en contacto. La elección entre ambas se hace en validación.
4. **Clasificación de cada moneda con un SVM** (núcleo RBF) a partir de características **extraídas a mano**:
   - **Tamaño:** radio en píxeles. Es válido porque la distancia cámara–mesa es fija.
   - **Color en Lab y saturación HSV,** medidos por separado en el **centro** y en el **anillo** de la moneda. La diferencia anillo − centro delata la moneda bimetálica de 1 real.

   El SVM también aprende una clase **“no es moneda”** con las falsas detecciones de entrenamiento (por ejemplo, dedos). El monto es la suma de los valores de las monedas aceptadas.

**Cuándo debería funcionar:** fondo claro y uniforme, cámara cenital a distancia fija, monedas que no se apilan e iluminación sin saturar.
**Cuándo debería fallar:** monedas superpuestas (círculos incompletos), reflejos que cambian el color, sobreexposición, fondos con textura u otra distancia de cámara (el radio deja de ser informativo)."""),

("code", r"""# ---- Método clásico: funciones -----------------------------------------------------------
from skimage.segmentation import watershed as sk_watershed
R_MIN, R_MAX = 24, 50            # radios plausibles (px): percentiles extremos de las anotaciones de entrenamiento ± margen

def normalizar(img, escala=8, k_cierre=15):
    h, w = img.shape[:2]
    peq = cv2.resize(img, (w // escala, h // escala), interpolation=cv2.INTER_AREA)
    fondo = cv2.morphologyEx(peq, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_cierre, k_cierre)))
    fondo = cv2.resize(cv2.GaussianBlur(fondo, (0, 0), 3), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) + 1.0
    norm = img.astype(np.float32) / fondo
    return norm, np.clip(norm * 200.0, 0, 255).astype(np.uint8), fondo

def mascara_monedas(norm, umbral, k_apertura=5, k_cierre=7, area_min=900):
    m = (norm.mean(axis=2) < umbral).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_apertura, k_apertura)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_cierre, k_cierre)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)          # rellenar agujeros (brillos)
    borde = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    for i in range(1, n):
        if i not in borde and st[i, cv2.CC_STAT_AREA] < 3000:
            m[lab == i] = 1
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)               # quitar manchas pequeñas
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < area_min:
            m[lab == i] = 0
    return m

def hough_circulos(norm_u8, param2, sep_min=44, dp=1.2, param1=80):
    gris = cv2.medianBlur(cv2.cvtColor(norm_u8, cv2.COLOR_BGR2GRAY), 5)
    cs = cv2.HoughCircles(gris, cv2.HOUGH_GRADIENT, dp=dp, minDist=sep_min, param1=param1, param2=param2,
                          minRadius=R_MIN, maxRadius=R_MAX)
    return [] if cs is None else [tuple(map(float, c)) for c in cs[0]]

def filtrar_por_mascara(circulos, mascara, frac=0.5):
    # conserva los círculos cuyo interior (0,8 r) está mayormente dentro de la máscara de monedas
    out, H, W = [], *mascara.shape
    for cx, cy, r in circulos:
        x0, x1, y0, y1 = int(max(0, cx - r)), int(min(W, cx + r + 1)), int(max(0, cy - r)), int(min(H, cy + r + 1))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dentro = (xx - cx) ** 2 + (yy - cy) ** 2 <= (0.8 * r) ** 2
        if dentro.any() and mascara[y0:y1, x0:x1][dentro].mean() > frac:
            out.append((cx, cy, r))
    return out

def watershed_circulos(mascara, sep_min=22, frac_pico=0.55):
    # picos de la transformada de distancia = centros (marcadores); valor del pico ≈ radio
    dt = cv2.distanceTransform(mascara, cv2.DIST_L2, 5)
    k = 2 * sep_min + 1
    picos = ((dt >= cv2.dilate(dt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) - 1e-3) & (dt > frac_pico * R_MIN)).astype(np.uint8)
    n, lab, _st, cent = cv2.connectedComponentsWithStats(picos, connectivity=8)
    if n <= 1:
        return [], None
    regiones = sk_watershed(-dt, lab.astype(np.int32), mask=mascara.astype(bool))
    circs = []
    for i in range(1, n):
        area = float((regiones == i).sum())
        circs.append((float(cent[i][0]), float(cent[i][1]), math.sqrt(area / math.pi) if area > 0 else float(dt[lab == i].max())))
    return circs, regiones

NOMBRES_CARACT = ["radio", "L_centro", "a_centro", "b_centro", "Ldesv_centro", "S_centro",
                  "L_anillo", "a_anillo", "b_anillo", "Ldesv_anillo", "S_anillo", "dL", "da", "db"]

def caracteristicas(norm_u8, circ):
    cx, cy, r = circ; h, w = norm_u8.shape[:2]
    x0, x1, y0, y1 = int(max(0, cx - r)), int(min(w, cx + r + 1)), int(max(0, cy - r)), int(min(h, cy + r + 1))
    parche = norm_u8[y0:y1, x0:x1]
    lab = cv2.cvtColor(parche, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    sat = cv2.cvtColor(parche, cv2.COLOR_BGR2HSV)[..., 1].reshape(-1).astype(np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rho = (np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(r, 1)).reshape(-1)
    centro, anillo = rho < 0.5, (rho > 0.65) & (rho < 0.92)
    if centro.sum() < 5 or anillo.sum() < 5:
        centro = anillo = rho < 1.0
    f = [r]
    for z in (centro, anillo):
        f += [*lab[z].mean(0), lab[z, 0].std(), sat[z].mean()]
    f += [f[6] - f[1], f[7] - f[2], f[8] - f[3]]
    return f

def detectar_clasico(img, p):
    # pipeline sin clasificar: círculos (cx, cy, r) y matriz de características
    norm, nu8, _ = normalizar(img)
    m = mascara_monedas(norm, p["umbral"])
    if p["detector"] == "hough":
        circs = filtrar_por_mascara(hough_circulos(nu8, p["param2"]), m)
    else:
        circs, _ = watershed_circulos(m, p["sep_min"], p["frac_pico"])
    F = np.array([caracteristicas(nu8, c) for c in circs], np.float32).reshape(-1, len(NOMBRES_CARACT))
    return circs, F

def cajas_de(circs):
    return np.array([[cx - r, cy - r, cx + r, cy + r] for cx, cy, r in circs], float).reshape(-1, 4)"""),

("code", r"""# ---- Visualización de las etapas en una foto de validación con monedas en contacto -------
n_demo = df[(df.particion == "validacion") & df.contacto].nombre.iloc[10]
img = leer(n_demo)
norm, nu8, fondo = normalizar(img)
m = mascara_monedas(norm, 0.85)
gris = cv2.medianBlur(cv2.cvtColor(nu8, cv2.COLOR_BGR2GRAY), 5)
bordes = cv2.Canny(gris, 40, 80)
circs = filtrar_por_mascara(hough_circulos(nu8, 30), m)
ws_c, ws_reg = watershed_circulos(m)
final = img.copy()
for cx, cy, r in circs:
    cv2.circle(final, (int(cx), int(cy)), int(r), (0, 255, 255), 2)
paneles = [(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), "1. Original"),
           (cv2.cvtColor(np.clip(fondo, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB), "2. Fondo estimado (cierre morfológico)"),
           (cv2.cvtColor(nu8, cv2.COLOR_BGR2RGB), "3. Imagen / fondo (iluminación corregida)"),
           (m, "4. Máscara por umbral + morfología"),
           (bordes, "5. Bordes (lo que 'vota' en Hough)"),
           (cv2.cvtColor(final, cv2.COLOR_BGR2RGB), f"6. Círculos de Hough ({len(circs)})"),
           (cv2.distanceTransform(m, cv2.DIST_L2, 5), "Alternativa: transformada de distancia"),
           (ws_reg if ws_reg is not None else m, f"Alternativa: watershed ({len(ws_c)} regiones)")]
fig, ax = plt.subplots(2, 4, figsize=(17, 6.6))
for a, (im_, t) in zip(ax.ravel(), paneles):
    a.imshow(im_, cmap="nipy_spectral" if "watershed" in t else ("magma" if "distancia" in t else "gray")); a.set_title(t, fontsize=9); a.axis("off")
plt.suptitle(f"Etapas del método clásico — {n_demo}.jpg ({len(GT[n_demo])} monedas reales)"); plt.tight_layout()
guardar_fig("04_etapas_clasico"); plt.show()"""),

("md", r"""**Lectura de la figura.** La normalización (panel 3) deja el papel casi blanco y uniforme, y la máscara (panel 4) aísla las monedas. Hough (panel 6) encuentra 7 de las 8 monedas. La moneda de 10c de la izquierda, muy iluminada, casi no queda en la máscara porque su brillo se parece al del papel, y su círculo se descarta. Este es justamente el tipo de error esperado del método clásico: **depende de que la moneda sea más oscura que el fondo**. La transformada de distancia y watershed (abajo a la derecha) separan bien las monedas que se tocan, pero heredan los defectos de la máscara."""),

("md", r"""### 4.2 Cómo se eligieron los parámetros del detector
Se compararon los dos detectores con una **búsqueda en malla sobre validación** (300 fotos: 220 con varias monedas y 80 con una). El criterio es el **F1 de detección sin importar la denominación** (IoU ≥ 0,5), porque esta etapa solo debe encontrar monedas.

- **Hough:** umbral de la máscara × `param2`, el umbral del acumulador. Un valor bajo encuentra más círculos, incluidos falsos; uno alto, menos.
- **Watershed:** umbral × separación mínima entre picos × altura mínima del pico de la transformada de distancia.

Quedaron fijos, con su justificación:
- Radio entre 24 y 50 px (rango de las anotaciones de entrenamiento con margen).
- Distancia mínima entre centros de Hough de 44 px: menor que el diámetro de la moneda más chica (≈64 px), para no impedir detectar monedas que se tocan.
- Umbral alto de Canny 80 y `dp`=1,2.

**Desempate:** con igual F1 se prefiere el `param2` y el umbral más bajos, es decir, el detector más sensible, que conserva *recall* en condiciones más difíciles."""),

("code", r"""# ---- Búsqueda en malla del detector (validación) -----------------------------------------
cv2.setNumThreads(1)
val_df = df[df.particion == "validacion"]
SUB_VAL = pd.concat([val_df[val_df.tipo == "varias"].sample(220, random_state=SEMILLA),
                     val_df[val_df.tipo == "una"].sample(80, random_state=SEMILLA)]).nombre.tolist()
UMBRALES = [0.75, 0.80, 0.85, 0.90]; PARAM2 = [18, 22, 26, 30, 34, 38]
WS_GRID = [(u, s, f) for u in (0.75, 0.85) for s in (22, 30) for f in (0.55, 1.0)]
conteos = collections.defaultdict(lambda: [0, 0, 0]); tiempos = collections.defaultdict(float)
for n in SUB_VAL:
    img = leer(n); g = gt_de(n)
    t0 = time.perf_counter(); norm, nu8, _ = normalizar(img); t_norm = time.perf_counter() - t0
    mascaras = {}
    for u in sorted(set(UMBRALES) | {w[0] for w in WS_GRID}):
        t0 = time.perf_counter(); mascaras[u] = mascara_monedas(norm, u); mascaras[(u, "t")] = time.perf_counter() - t0
    candidatos = {}
    for p2 in PARAM2:
        t0 = time.perf_counter(); candidatos[p2] = hough_circulos(nu8, p2); candidatos[(p2, "t")] = time.perf_counter() - t0
    def acumular(clave, circs, t):
        pc = cajas_de(circs); pares, _ = emparejar(iou_matriz(pc, g["cajas"]), np.zeros(len(pc), int), np.ones(len(pc)), np.zeros(len(g["clases"]), int), 0.5, False)
        c = conteos[clave]; c[0] += len(pares); c[1] += len(pc) - len(pares); c[2] += len(g["clases"]) - len(pares)
        tiempos[clave] += t
    for u in UMBRALES:
        for p2 in PARAM2:
            t0 = time.perf_counter(); circs = filtrar_por_mascara(candidatos[p2], mascaras[u])
            acumular(("hough", u, p2), circs, t_norm + mascaras[(u, "t")] + candidatos[(p2, "t")] + time.perf_counter() - t0)
    for (u, s, f) in WS_GRID:
        t0 = time.perf_counter(); circs, _ = watershed_circulos(mascaras[u], s, f)
        acumular(("watershed", u, s, f), circs, t_norm + mascaras[(u, "t")] + time.perf_counter() - t0)
filas = []
for k, (tp, fp, fn) in conteos.items():
    P_, R_ = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    filas.append(dict(detector=k[0], umbral=k[1], param2=k[2] if k[0] == "hough" else None,
                      sep_min=k[2] if k[0] == "watershed" else None, frac_pico=k[3] if k[0] == "watershed" else None,
                      precision=P_, recall=R_, F1=2 * P_ * R_ / max(P_ + R_, 1e-9), ms_por_imagen=1000 * tiempos[k] / len(SUB_VAL)))
grid_det = pd.DataFrame(filas)
grid_det["F1_r"] = grid_det.F1.round(4)
grid_det = grid_det.sort_values(["F1_r", "param2", "umbral"], ascending=[False, True, True]).drop(columns="F1_r")
mejor = grid_det.iloc[0]
PARAMS_CLASICO = dict(detector=mejor.detector, umbral=float(mejor.umbral),
                      param2=int(mejor.param2) if mejor.detector == "hough" else None,
                      sep_min=int(mejor.sep_min) if mejor.detector == "watershed" else None,
                      frac_pico=float(mejor.frac_pico) if mejor.detector == "watershed" else None)
print("Mejores configuraciones de cada detector (validación):")
display(pd.concat([grid_det[grid_det.detector == "hough"].head(5), grid_det[grid_det.detector == "watershed"].head(3)]))
print("Parámetros elegidos:", PARAMS_CLASICO)

piv = grid_det[grid_det.detector == "hough"].pivot(index="umbral", columns="param2", values="F1")
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
im_ = ax[0].imshow(piv.values, cmap="viridis", aspect="auto"); plt.colorbar(im_, ax=ax[0])
ax[0].set_xticks(range(len(piv.columns)), [int(v) for v in piv.columns]); ax[0].set_yticks(range(len(piv.index)), piv.index)
ax[0].set_xlabel("param2 (umbral del acumulador)"); ax[0].set_ylabel("umbral de la máscara"); ax[0].set_title("F1 de detección — Hough (validación)")
for (i, j), v in np.ndenumerate(piv.values):
    ax[0].text(j, i, f"{v:.3f}", ha="center", va="center", color="w", fontsize=8)
ws = grid_det[grid_det.detector == "watershed"]
ax[1].barh([f"u={r.umbral} sep={int(r.sep_min)} pico={r.frac_pico}" for r in ws.itertuples()], ws.F1, color="#e76f51")
f1_hough = grid_det[grid_det.detector == "hough"].F1.max()
ax[1].axvline(f1_hough, color="k", ls="--"); ax[1].text(f1_hough - 0.002, len(ws) - 0.6, f"mejor Hough = {f1_hough:.3f}", ha="right", fontsize=9)
ax[1].set_xlim(0.85, 1.0); ax[1].set_title("F1 de detección — watershed (validación)")
plt.tight_layout(); guardar_fig("04_malla_detector"); plt.show()"""),

("md", r"""**Interpretación de la malla.** *Hough* supera claramente a *watershed* en validación (ver figura) y además es más rápido. *Watershed* depende por completo de la máscara: los reflejos que se escapan del umbral o las sombras que lo invaden mueven los picos de la transformada de distancia, y una moneda irregular produce dos picos (sobreconteo) o ninguno. Hough, en cambio, usa la **forma** (bordes que votan por un círculo de radio plausible) y tolera máscaras imperfectas. Por eso separa bien incluso monedas que se tocan, siempre que el borde de cada una siga visible. El F1 de Hough forma una meseta amplia para `param2` ≥ 26: el método no es frágil ante este parámetro."""),

("code", r"""# ---- Entrenamiento del clasificador SVM ---------------------------------------------------
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
NO_MONEDA = NC                     # clase extra para falsas detecciones

def extraer_conjunto(nombres, p, transformar=None):
    # corre el detector y etiqueta cada detección con la clase de la moneda real que cubre (IoU >= 0,5)
    cache, etiquetas = {}, {}
    for n in nombres:
        img = leer(n) if transformar is None else transformar(leer(n), n)
        circs, F = detectar_clasico(img, p)
        g = gt_de(n); pc = cajas_de(circs)
        pares, _ = emparejar(iou_matriz(pc, g["cajas"]), np.zeros(len(pc), int), np.ones(len(pc)), np.zeros(len(g["clases"]), int), 0.5, False)
        lab = np.full(len(circs), NO_MONEDA)
        for i, j in pares:
            lab[i] = g["clases"][j]
        cache[n], etiquetas[n] = (circs, F), lab
    X = np.vstack([cache[n][1] for n in nombres]); y = np.concatenate([etiquetas[n] for n in nombres])
    return cache, etiquetas, X, y

def entrenar_svm(X, y, C, gamma):
    # SVM RBF + calibración de Platt (probabilidades) con validación cruzada interna
    cnt = collections.Counter(y.tolist()); ok = np.isin(y, [c for c, k in cnt.items() if k >= 2])
    X, y = X[ok], y[ok]; folds = max(2, min(5, min(collections.Counter(y.tolist()).values())))
    svm = SVC(C=C, gamma=gamma, kernel="rbf", class_weight="balanced", random_state=SEMILLA)
    return make_pipeline(StandardScaler(), CalibratedClassifierCV(svm, method="sigmoid", cv=folds, ensemble=False)).fit(X, y)

def clasificar(modelo, circs, F):
    if len(circs) == 0:
        return dict(cajas=np.zeros((0, 4)), clases=np.zeros(0, int), scores=np.zeros(0))
    pr = modelo.predict_proba(F); cl = list(modelo.classes_)
    p_mon = np.zeros((len(F), NC))
    for k, c in enumerate(cl):
        if c < NC:
            p_mon[:, c] = pr[:, k]
    return dict(cajas=cajas_de(circs), clases=p_mon.argmax(1), scores=p_mon.max(1))

t_ini = time.perf_counter()
CACHE_TR, ETIQ_TR, X_tr, y_tr = extraer_conjunto(P["entrenamiento"], PARAMS_CLASICO)
t_extr_tr = time.perf_counter() - t_ini
CACHE_VA, ETIQ_VA, X_va, y_va = extraer_conjunto(P["validacion"], PARAMS_CLASICO)
print(f"Detecciones de entrenamiento: {len(y_tr)} ({t_extr_tr:.0f} s) | validación: {len(y_va)}")
print("Etiquetas de entrenamiento:", {(NOMBRES + ['no moneda'])[k]: int(v) for k, v in sorted(collections.Counter(y_tr.tolist()).items())})

TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
filas = []
for C in (1, 10, 100):
    for gamma in (0.02, "scale", 0.2):
        t0 = time.perf_counter(); mod = entrenar_svm(X_tr, y_tr, C, gamma); t_fit = time.perf_counter() - t0
        preds_va = {n: clasificar(mod, *CACHE_VA[n]) for n in P["validacion"]}
        for tau in TAUS:
            r, *_ = evaluar(preds_va, P["validacion"], tau, ap=False)
            filas.append(dict(C=C, gamma=gamma, tau=tau, **{k: r[k] for k in ("MAE monto (R$)", "monto exacto (%)", "F1")}, seg_ajuste=t_fit))
grid_svm = pd.DataFrame(filas).sort_values(["MAE monto (R$)", "F1"], ascending=[True, False])
display(grid_svm.head(8))
mejor = grid_svm.iloc[0]
SVM_C, SVM_GAMMA, TAU_CLASICO = mejor.C, mejor.gamma, float(mejor.tau)
t0 = time.perf_counter()
SVM_CLASICO = entrenar_svm(X_tr, y_tr, SVM_C, SVM_GAMMA)
t_fit_final = time.perf_counter() - t0
T_ENTRENAMIENTO_CLASICO = t_extr_tr + t_fit_final
joblib.dump(dict(modelo=SVM_CLASICO, params=PARAMS_CLASICO, tau=TAU_CLASICO, caracteristicas=NOMBRES_CARACT), PESOS / "clasico_svm.joblib")
print(f"Elegido: C={SVM_C}, gamma={SVM_GAMMA}, umbral τ={TAU_CLASICO} | tiempo de entrenamiento = extracción {t_extr_tr:.0f} s + ajuste {t_fit_final:.1f} s")
print("Exactitud del SVM sobre las detecciones de validación: %.3f" % (SVM_CLASICO.predict(X_va) == y_va).mean())"""),

("md", r"""## 5. Enfoque profundo: YOLO11n con *fine-tuning*

### 5.1 Elección y justificación del modelo
- **Detector de una etapa (YOLO):** la tarea necesita **encontrar y clasificar** cada moneda en una sola pasada, y YOLO hace las dos cosas a la vez. Un clasificador CNN de imagen completa no serviría para contar, porque las fotos tienen de 1 a 14 monedas.
- **Variante *nano* (YOLO11n, 2,6 M de parámetros):** es la más liviana de la familia; se puede entrenar incluso en una laptop sin GPU y su inferencia es rápida. Las monedas son objetos grandes y simples (≈70–90 px de diámetro), así que no hace falta un modelo mayor.
- **Transferencia de aprendizaje + *fine-tuning*:** se parte de pesos preentrenados en COCO, que ya detectan bordes, texturas y objetos, y **se ajustan todas las capas** con las 5 denominaciones. Con ~4.300 fotos de entrenamiento, partir de cero sería más lento y más propenso al sobreajuste.

### 5.2 Preprocesamiento y configuración
- **Entrada:** foto a 640 px por el lado mayor (resolución nativa, sin reducción). En inferencia, *letterbox* a 640×480, que ya es múltiplo de 32. Valores de píxel en [0, 1].
- **Etiquetas:** cajas derivadas de los círculos o polígonos anotados.
- **Optimización:** AdamW con tasa de aprendizaje automática, *batch* 16, **20 épocas como máximo con parada temprana** (paciencia 6 sobre el *fitness* de validación). Se guarda la época con mejor desempeño en **validación** (`best.pt`).
- ***Augmentation* (solo entrenamiento):**
  - mosaico, desactivado en las últimas 5 épocas;
  - volteos horizontal y vertical (la foto es cenital, así que ambos son válidos);
  - variación de color HSV (tono ±1,5 %, saturación ±70 %, brillo ±40 %);
  - traslación ±10 %;
  - **escala reducida a ±20 %:** la distancia cámara–mesa es fija y el tamaño aparente ayuda a separar 10c de 25c.
- **Semilla 0 y modo determinista.**"""),

("code", r"""# ---- Configuración y entrenamiento (o carga) de YOLO -------------------------------------
# workers=0: en Windows cada proceso del dataloader carga CUDA (~1,5 GB de memoria virtual) y con 4+8 procesos se agotó la memoria del sistema
CONFIG_YOLO = dict(epochs=20, imgsz=640, batch=16, device=DISPOSITIVO, workers=0, seed=SEMILLA, deterministic=True,
                   patience=6, optimizer="auto", hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, fliplr=0.5, flipud=0.5,
                   scale=0.2, translate=0.1, degrees=0.0, mosaic=1.0, close_mosaic=5)
CORRIDAS = {"yolo11n_monedas": YOLO_DIR / "monedas.yaml", "yolo11n_monedas_10pct": YOLO_DIR / "monedas_10pct.yaml"}

def entrenar_yolo(nombre, yaml_path):
    t0 = time.time()
    YOLO(str(PESOS / "yolo11n.pt")).train(data=str(yaml_path), project=str(RUNS), name=nombre, exist_ok=True, plots=True, **CONFIG_YOLO)
    with open(RUNS / nombre / "tiempo_entrenamiento.json", "w") as fh:
        json.dump(dict(nombre=nombre, segundos_entrenamiento=time.time() - t0, config=CONFIG_YOLO), fh, indent=2)
    shutil.copy2(RUNS / nombre / "weights" / "best.pt", PESOS / f"{nombre}_best.pt")

faltan = [n for n in CORRIDAS if not (PESOS / f"{n}_best.pt").exists()]
entrenar = ENTRENAR_YOLO if ENTRENAR_YOLO is not None else bool(faltan)
print("Modo:", "ENTRENAR" if entrenar else "CARGAR pesos guardados", "| dispositivo:", DISPOSITIVO)
if entrenar:
    for nombre, yml in CORRIDAS.items():
        entrenar_yolo(nombre, yml)

info_ent = {}
for nombre in CORRIDAS:
    res = pd.read_csv(RUNS / nombre / "results.csv"); res.columns = [c.strip() for c in res.columns]
    t = json.load(open(RUNS / nombre / "tiempo_entrenamiento.json"))
    mejor_ep = int(res.loc[res["metrics/mAP50-95(B)"].idxmax(), "epoch"])
    disp = "CPU" if str(t.get("config", {}).get("device", "cpu")) == "cpu" else "GPU"
    info_ent[nombre] = dict(res=res, horas=t["segundos_entrenamiento"] / 3600, epocas=len(res), mejor_epoca=mejor_ep, disp=disp)
    print(f"{nombre}: {len(res)} épocas en {t['segundos_entrenamiento'] / 3600:.2f} h ({disp}) | época con mayor mAP50-95 en validación: {mejor_ep} "
          f"| mAP50 val = {res['metrics/mAP50(B)'].max():.3f} | mAP50-95 val = {res['metrics/mAP50-95(B)'].max():.3f}")

r = info_ent["yolo11n_monedas"]["res"]
fig, ax = plt.subplots(1, 3, figsize=(16, 3.6))
for col, et in [("train/box_loss", "caja"), ("train/cls_loss", "clase"), ("train/dfl_loss", "DFL")]:
    ax[0].plot(r.epoch, r[col], label=f"entr. {et}")
for col, et in [("val/box_loss", "caja"), ("val/cls_loss", "clase")]:
    ax[0].plot(r.epoch, r[col], "--", label=f"val. {et}")
ax[0].set_title("Pérdidas por época"); ax[0].set_xlabel("época"); ax[0].legend(fontsize=8)
for nombre, est in [("yolo11n_monedas", "-"), ("yolo11n_monedas_10pct", ":")]:
    rr = info_ent[nombre]["res"]
    ax[1].plot(rr.epoch, rr["metrics/mAP50-95(B)"], est, label=f"mAP50-95 ({'100 %' if est == '-' else '10 %'} datos)")
    ax[1].plot(rr.epoch, rr["metrics/mAP50(B)"], est, label=f"mAP50 ({'100 %' if est == '-' else '10 %'} datos)")
ax[1].set_title("Validación por época"); ax[1].set_xlabel("época"); ax[1].legend(fontsize=8)
ax[2].imshow(plt.imread(RUNS / "yolo11n_monedas" / "train_batch0.jpg")); ax[2].axis("off"); ax[2].set_title("Lote de entrenamiento con augmentation (mosaico)")
plt.tight_layout(); guardar_fig("05_entrenamiento_yolo"); plt.show()
MODELO_YOLO = YOLO(str(PESOS / "yolo11n_monedas_best.pt"))
n_par = sum(p.numel() for p in MODELO_YOLO.model.parameters())
print(f"Parámetros: {n_par / 1e6:.2f} M | tamaño del archivo de pesos: {(PESOS / 'yolo11n_monedas_best.pt').stat().st_size / 1e6:.1f} MB")"""),

("code", r"""# ---- Umbral de confianza de YOLO (elegido en validación, igual que en el clásico) --------
def predecir_yolo(modelo, img, conf=0.001, device=None):
    b = modelo.predict(img, imgsz=640, conf=conf, iou=0.7, max_det=100, device=DISPOSITIVO if device is None else device, verbose=False)[0].boxes
    return dict(cajas=b.xyxy.cpu().numpy().astype(float), clases=b.cls.cpu().numpy().astype(int), scores=b.conf.cpu().numpy().astype(float))

PRED_YOLO_VA = {n: predecir_yolo(MODELO_YOLO, leer(n)) for n in P["validacion"]}
filas = []
for tau in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    r, *_ = evaluar(PRED_YOLO_VA, P["validacion"], tau, ap=False)
    filas.append(dict(tau=tau, **{k: r[k] for k in ("MAE monto (R$)", "monto exacto (%)", "F1")}))
grid_tau = pd.DataFrame(filas).sort_values(["MAE monto (R$)", "F1"], ascending=[True, False])
display(grid_tau)
TAU_YOLO = float(grid_tau.iloc[0].tau)
print("Umbral elegido para YOLO:", TAU_YOLO)"""),
]
