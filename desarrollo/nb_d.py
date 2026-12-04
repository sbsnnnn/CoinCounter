CELLS_D = [
("md", r"""## 7. Visualización e interpretación de resultados (explicabilidad)

### 7.1 ¿En qué se fija el método clásico?
El clasificador clásico es interpretable por construcción: cada decisión depende de **14 números con significado físico**. Abajo se muestra (a) cómo se distribuyen las monedas de entrenamiento en las dos proyecciones más informativas del espacio de características y (b) cuánto empeora la exactitud del SVM en validación cuando se **desordena al azar** cada característica (*importancia por permutación*)."""),

("code", r"""# ---- Espacio de características e importancia por permutación (clásico) ------------------
from sklearn.inspection import permutation_importance
rng_pl = np.random.default_rng(SEMILLA); sel = rng_pl.choice(len(y_tr), min(4000, len(y_tr)), replace=False)
Xs, ys = X_tr[sel], y_tr[sel]
ix = {n: i for i, n in enumerate(NOMBRES_CARACT)}
fig, ax = plt.subplots(1, 3, figsize=(18, 4.6))
for c, col in enumerate(COLORES + ["k"]):
    k = ys == c; et = (NOMBRES + ["no moneda"])[c]
    ax[0].scatter(Xs[k, ix["radio"]], Xs[k, ix["b_centro"]], s=6, alpha=0.5, color=col, label=et)
    ax[1].scatter(Xs[k, ix["a_centro"]], Xs[k, ix["dL"]], s=6, alpha=0.5, color=col, label=et)
ax[0].set_xlabel("radio detectado (px)"); ax[0].set_ylabel("b* del centro (azul ← → amarillo)"); ax[0].set_title("Tamaño vs. color amarillo")
ax[1].set_xlabel("a* del centro (verde ← → rojo)"); ax[1].set_ylabel("L* anillo − L* centro"); ax[1].set_title("Tono rojizo vs. contraste anillo/centro")
ax[0].legend(markerscale=3, fontsize=8)
pi = permutation_importance(SVM_CLASICO, X_va, y_va, n_repeats=5, random_state=SEMILLA, scoring="accuracy")
o = np.argsort(pi.importances_mean)
ax[2].barh(np.array(NOMBRES_CARACT)[o], pi.importances_mean[o], xerr=pi.importances_std[o], color="#e76f51")
ax[2].set_title("Importancia por permutación (caída de exactitud, validación)"); ax[2].set_xlabel("Δ exactitud")
plt.tight_layout(); guardar_fig("07_espacio_caracteristicas"); plt.show()"""),

("md", r"""**Interpretación.** En el gráfico de la izquierda, el **radio** separa casi por sí solo a 10c (la más pequeña) de 25c y 1R (las más grandes). Pero 5c y 50c caen en el mismo rango de radio: lo que las separa es el **color**. La 5c es rojiza (a* alto, panel central); la 50c es neutra/plateada (a* y b* bajos). La 1R se distingue por el **contraste entre anillo y centro** (dL): anillo dorado y centro plateado. La importancia por permutación confirma que el modelo usa justamente esas pistas, color del centro y radio, y no artefactos. Esto también explica sus puntos débiles: todo lo que **altere el color aparente** (otra lámpara, reflejos, sobreexposición) o **el radio** (otra distancia, círculos mal ajustados en monedas superpuestas) afecta directamente sus decisiones."""),

("code", r"""# ---- Aciertos y errores lado a lado -------------------------------------------------------
def dibujar_pred(img, pred, nombre, umbral):
    g = gt_de(nombre); k = np.asarray(pred["scores"]) >= umbral
    pc, pcl, ps = np.asarray(pred["cajas"]).reshape(-1, 4)[k], np.asarray(pred["clases"])[k], np.asarray(pred["scores"])[k]
    pares, _ = emparejar(iou_matriz(pc, g["cajas"]), pcl, ps, g["clases"], 0.5, False)
    emp = dict(pares); gj = {j for _, j in pares}; out = img.copy()
    for i in range(len(pc)):
        x0, y0, x1, y1 = map(int, pc[i])
        col = ((0, 190, 0) if pcl[i] == g["clases"][emp[i]] else (0, 0, 255)) if i in emp else (0, 140, 255)
        cv2.rectangle(out, (x0, y0), (x1, y1), col, 2)
        cv2.putText(out, NOMBRES[pcl[i]], (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    for j in set(range(len(g["clases"]))) - gj:
        x0, y0, x1, y1 = map(int, g["cajas"][j]); cv2.rectangle(out, (x0, y0), (x1, y1), (255, 0, 255), 2)
    return out, int(VAL_ARR[pcl].sum()) if len(pcl) else 0

def casos(cond, criterio, k=1):
    dc = POR_IMG[("Clásico", cond)].set_index("nombre"); dy = POR_IMG[("YOLO", cond)].set_index("nombre")
    ok_c, ok_y = dc.monto_pred == dc.monto_real, dy.monto_pred == dy.monto_real
    m = {"clásico falla, YOLO acierta": ~ok_c & ok_y, "YOLO falla, clásico acierta": ok_c & ~ok_y, "ambos fallan": ~ok_c & ~ok_y}[criterio]
    return dc.index[m.reindex(dc.index).values].tolist()[:k]

seleccion = []
for cond in ("C2 Monedas en contacto", "C3 Iluminación alterada", "C4 Ruido y desenfoque"):
    for crit in ("clásico falla, YOLO acierta", "YOLO falla, clásico acierta", "ambos fallan"):
        seleccion += [(cond, crit, n) for n in casos(cond, crit)]
seleccion = seleccion[:6] or [(c, "ejemplo", CONDICIONES[c][0][0]) for c in ("C2 Monedas en contacto", "C3 Iluminación alterada")]
fig, ax = plt.subplots(len(seleccion), 2, figsize=(12, 4.0 * len(seleccion)))
ax = np.atleast_2d(ax)
for i, (cond, crit, n) in enumerate(seleccion):
    tr_fn = CONDICIONES[cond][1]; img = leer(n) if tr_fn is None else tr_fn(leer(n), n)
    for j, met in enumerate(("Clásico", "YOLO")):
        vis, monto = dibujar_pred(img, PRED[(met, cond)][n], n, UMBRAL[met])
        ax[i, j].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)); ax[i, j].axis("off")
        # "R\\$": con dos "$" en el mismo título, matplotlib toma el texto entre ellos como fórmula
        ax[i, j].set_title(f"{met} | {cond} | {crit}\nmonto predicho R\\$ {monto / 100:.2f} — real R\\$ {int(n.split('_')[0]) / 100:.2f}", fontsize=8)
plt.suptitle("Verde: acierto · Rojo: denominación equivocada · Naranja: falsa detección · Magenta: moneda no detectada", y=1.0)
plt.tight_layout(); guardar_fig("07_aciertos_errores"); plt.show()"""),

("md", r"""### 7.2 ¿En qué se fija YOLO? Grad-CAM por detección
Grad-CAM es compatible con YOLO si se elige bien el objetivo. Aquí el objetivo es el **puntaje de la clase predicha en la “ancla” que generó cada detección**, y los gradientes se toman en el mapa de características del nivel de la pirámide (P3, P4 o P5) al que pertenece esa ancla. El mapa resultante muestra **qué zonas de la imagen hicieron subir la confianza de esa detección concreta**."""),

("code", r"""# ---- Grad-CAM para YOLO -------------------------------------------------------------------
import copy
class GradCAMYOLO:
    def __init__(self, modelo_yolo):
        self.net = copy.deepcopy(modelo_yolo.model).float().cpu().eval()        # Grad-CAM en CPU
        for p in self.net.parameters():
            p.requires_grad_(True)
        self.capas = list(self.net.model[-1].f)            # entradas del cabezal Detect (P3, P4, P5)
        self.act = {}
        for i in self.capas:
            self.net.model[i].register_forward_hook(self._hook(i))
    def _hook(self, i):
        def h(_m, _x, out):
            out.retain_grad(); self.act[i] = out
        return h
    def __call__(self, img_bgr, caja, clase):
        hh, ww = img_bgr.shape[:2]
        x = torch.from_numpy(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float() / 255.0
        self.net.zero_grad()
        y = self.net(x); y = y[0] if isinstance(y, (list, tuple)) else y          # (1, 4+nc, anclas)
        xywh = y[0, :4].detach().T.numpy()
        xyxy = np.c_[xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2]
        idx = int(np.argmax(y[0, 4 + clase].detach().numpy() * iou_matriz(xyxy, np.asarray(caja)[None])[:, 0]))
        y[0, 4 + clase, idx].backward()
        lim = np.cumsum([self.act[i].shape[2] * self.act[i].shape[3] for i in self.capas])
        nivel = int(np.searchsorted(lim, idx, side="right"))
        A = self.act[self.capas[nivel]]
        cam = torch.relu((A.grad.mean(dim=(2, 3), keepdim=True) * A).sum(1))[0].detach().numpy()
        cam = cv2.resize(cam, (ww, hh)); return cam / (cam.max() + 1e-9), ["P3", "P4", "P5"][nivel]

gcam = GradCAMYOLO(MODELO_YOLO)
objetivos = []                                     # (condición, nombre, índice de detección, etiqueta)
for cond in ("C1 Referencia (separadas)", "C3 Iluminación alterada", "C2 Monedas en contacto"):
    for n in CONDICIONES[cond][0]:
        p = PRED[("YOLO", cond)][n]; k = np.where(p["scores"] >= TAU_YOLO)[0]
        g = gt_de(n); ious = iou_matriz(p["cajas"][k], g["cajas"])
        for ii, i in enumerate(k):
            j = int(ious[ii].argmax()) if ious.shape[1] else -1
            ok = j >= 0 and ious[ii, j] >= 0.5 and g["clases"][j] == p["clases"][i]
            if cond.startswith("C1") and ok and not any(o[3] == NOMBRES[p["clases"][i]] for o in objetivos):
                objetivos.append((cond, n, i, NOMBRES[p["clases"][i]]))
            if not cond.startswith("C1") and not ok and len([o for o in objetivos if o[0] == cond]) < 1:
                real = NOMBRES[g["clases"][j]] if j >= 0 and ious[ii, j] >= 0.5 else "fondo"
                objetivos.append((cond, n, i, f"error: predijo {NOMBRES[p['clases'][i]]}, era {real}"))
objetivos = objetivos[:7]
fig, ax = plt.subplots(2, 4, figsize=(19, 8.4)); ax = ax.ravel()
for a, (cond, n, i, et) in zip(ax, objetivos):
    tr_fn = CONDICIONES[cond][1]; img = leer(n) if tr_fn is None else tr_fn(leer(n), n)
    p = PRED[("YOLO", cond)][n]; caja = p["cajas"][i]
    cam, nivel = gcam(img, caja, int(p["clases"][i]))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    vis = cv2.addWeighted(img, 0.55, heat, 0.45, 0); x0, y0, x1, y1 = map(int, caja)
    cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 255), 2)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2; r = 110
    recorte = vis[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
    a.imshow(cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB)); a.axis("off")
    a.set_title(f"{cond.split(' ', 1)[0]} · {et}\nconf {p['scores'][i]:.2f} · nivel {nivel}", fontsize=9)
for a in ax[len(objetivos):]:
    a.axis("off")
plt.suptitle("Grad-CAM de YOLO (recorte de 220 px alrededor de la detección)"); plt.tight_layout(); guardar_fig("07_gradcam"); plt.show()"""),

("md", r"""**[COMPLETAR TRAS EJECUTAR] Interpretación de Grad-CAM.** Describir en qué zonas se activa el mapa en los aciertos (relieve, borde o color de la moneda; en la moneda de 1 real, el anillo frente al centro) y en los errores (¿mira la moneda vecina, el fondo o un reflejo?). Relacionarlo con las confusiones de la matriz de la sección 6."""),

("md", r"""### 7.3 Sesgos del dataset, limitaciones técnicas y situaciones de fallo
- **Mismas monedas físicas en todo el dataset:** el autor usó su propia colección en todas las fotos. Ningún método se evaluó con **monedas distintas** (otros años, otro desgaste). La partición temporal reduce, pero no elimina, este sesgo.
- **Un solo escenario:** un fondo, una cámara, una distancia y una mesa. El método clásico **depende explícitamente** de la distancia fija (usa el radio en píxeles) y del fondo claro (normaliza por él). YOLO también aprendió con esa única escala; su *augmentation* de escala (±20 %) le da algo más de margen.
- **Desbalance de clases:** hay pocas monedas de 1 real (≈4 % de las monedas), y sus métricas tienen más incertidumbre.
- **Iluminación simulada:** C3 y C4 son alteraciones sintéticas plausibles, pero no reproducen fenómenos físicos como reflejos especulares nuevos o sombras duras de otra lámpara.
- **Superposición:** el dataset casi no tiene monedas apiladas. C2 es sobre todo “monedas que se tocan” y no mide el caso de una moneda tapando a otra.
- **Situaciones en que fallaría la solución:** foto inclinada (las monedas dejan de ser círculos), otra distancia, fondo oscuro o con textura, monedas de otro país o de la primera familia del real, y monedas apiladas."""),

("code", r"""# ---- Demostración: una foto, ambos métodos ------------------------------------------------
def demo(nombre, condicion=None):
    # condicion: None, "iluminacion" o "ruido"
    img = leer(nombre)
    if condicion == "iluminacion":
        img = iluminacion_alterada(img, nombre)
    elif condicion == "ruido":
        img = ruido_desenfoque(img, nombre)
    t0 = time.perf_counter(); pc = clasificar(SVM_CLASICO, *detectar_clasico(img, PARAMS_CLASICO)); tc = time.perf_counter() - t0
    t0 = time.perf_counter(); py = predecir_yolo(MODELO_YOLO, img, TAU_YOLO); ty = time.perf_counter() - t0
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
    ax[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax[0].set_title(f"Entrada ({condicion or 'original'}) — real R$ {int(nombre.split('_')[0]) / 100:.2f}")
    for a, met, pr, t, tau in ((ax[1], "Clásico", pc, tc, TAU_CLASICO), (ax[2], "YOLO", py, ty, TAU_YOLO)):
        vis, monto = dibujar_pred(img, pr, nombre, tau)
        a.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)); a.set_title(f"{met}: R$ {monto / 100:.2f} ({1000 * t:.0f} ms)")
    for a in ax:
        a.axis("off")
    plt.tight_layout(); plt.show()

demo(CONDICIONES["C2 Monedas en contacto"][0][5])
demo(CONDICIONES["C1 Referencia (separadas)"][0][7], "iluminacion")"""),

("md", r"""## 8. Conclusiones, limitaciones y referencias

### 8.1 Conclusiones
**[COMPLETAR TRAS EJECUTAR con las cifras de la sección 6]**
- Desempeño en la condición de referencia (C1): cuál método tiene menor error de monto y más fotos exactas.
- Robustez: cómo cambia cada método en C2 (contacto), C3 (iluminación) y C4 (ruido y desenfoque), con los intervalos del *bootstrap*.
- Costo: tiempo por imagen en la misma CPU, tiempo de entrenamiento y tamaño del modelo.
- Datos: qué muestra la curva del 5 % al 100 % de los datos.

### 8.2 Recomendación
**[COMPLETAR]** Qué enfoque usar en una aplicación real (por ejemplo, un contador en una caja con cámara fija y luz controlada frente a una app de celular con cualquier luz) y bajo qué restricciones (hardware, latencia, datos disponibles, posibilidad de anotar cajas).

### 8.3 Limitaciones
Ver la sección 7.3: mismas monedas físicas en todo el dataset, un solo escenario (fondo, cámara y distancia), pocas monedas de 1 real, condiciones C3 y C4 simuladas y casi ninguna moneda apilada.

### 8.4 Referencias
1. Moneda, L.; Yonekura, D.; Guedes, E. (2020). *Brazilian Coin Detection Dataset*. IEEE DataPort. https://doi.org/10.21227/kj4c-y809 · Kaggle: https://www.kaggle.com/datasets/lgmoneda/br-coins (CC BY-NC-SA 4.0).
2. Jocher, G.; Qiu, J. (2024). *Ultralytics YOLO11*. https://github.com/ultralytics/ultralytics
3. Duda, R. O.; Hart, P. E. (1972). Use of the Hough transformation to detect lines and curves in pictures. *Communications of the ACM*, 15(1), 11–15.
4. Beucher, S.; Lantuéjoul, C. (1979). Use of watersheds in contour detection. *International Workshop on Image Processing*, Rennes.
5. Cortes, C.; Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20, 273–297.
6. Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*.
7. Selvaraju, R. R. et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
8. Lin, T.-Y. et al. (2014). Microsoft COCO: Common objects in context. *ECCV* (métrica mAP@0,5:0,95).
9. Bradski, G. (2000). The OpenCV Library. *Dr. Dobb's Journal* · Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830 · van der Walt, S. et al. (2014). scikit-image. *PeerJ*, 2, e453."""),
]
