CELLS_C = [
("md", r"""## 6. Evaluación comparativa y experimentos por condición

### 6.1 Protocolo
- **Mismo conjunto de prueba y mismos criterios:** ambos métodos procesan exactamente las mismas imágenes de prueba, que no se usaron en ninguna decisión. Se evalúan con las funciones de la sección 3.4 y con su umbral elegido en validación.
- **Condiciones** (la tarea principal son las fotos con **varias monedas**):

| Condición | Imágenes | Qué representa |
|---|---|---|
| **C1 — Referencia** | fotos de prueba con monedas **separadas**, originales | el caso para el que fue pensado el sistema |
| **C2 — Monedas en contacto** | fotos de prueba donde **al menos dos monedas se tocan o superponen**, originales | variación natural del dataset |
| **C3 — Iluminación alterada** | las mismas fotos de C1 con **otra lámpara simulada**: sub o sobreexposición, dominante cálida o fría y gradiente lateral | cambio de iluminación |
| **C4 — Ruido y desenfoque** | las mismas fotos de C1 con **desenfoque gaussiano y ruido del sensor** | cámara peor o desenfocada |
| Control | fotos de prueba con **una sola moneda** | caso trivial de conteo, sirve de referencia |

C3 y C4 usan **las mismas fotos** que C1. Las comparaciones C1→C3 y C1→C4 son **pareadas**: el único cambio es la condición. Las alteraciones usan una semilla fija por imagen, así que son reproducibles, y nunca se usaron para ajustar ningún método."""),

("code", r"""# ---- Condiciones de prueba ---------------------------------------------------------------
def _rng_img(nombre, sal):
    return np.random.default_rng(zlib.crc32(f"{nombre}-{sal}".encode()))

def iluminacion_alterada(img, nombre):
    rng = _rng_img(nombre, "ilum"); h, w = img.shape[:2]
    ganancia = rng.uniform(0.55, 0.75) if rng.random() < 0.5 else rng.uniform(1.25, 1.45)
    t = rng.uniform(0.10, 0.25) * (1 if rng.random() < 0.5 else -1)
    dominante = np.array([1 - t, 1.0, 1 + t], np.float32)                 # BGR: t>0 cálida, t<0 fría
    ang, amp = rng.uniform(0, 2 * np.pi), rng.uniform(0.25, 0.45)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 1 + amp * ((xx - w / 2) * np.cos(ang) + (yy - h / 2) * np.sin(ang)) / (0.5 * np.hypot(w, h))
    return np.clip(img.astype(np.float32) * ganancia * dominante * grad[..., None], 0, 255).astype(np.uint8)

def ruido_desenfoque(img, nombre):
    rng = _rng_img(nombre, "ruido")
    out = cv2.GaussianBlur(img, (0, 0), rng.uniform(1.0, 2.0)).astype(np.float32)
    out += rng.normal(0, rng.uniform(8, 16), img.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)

te = df[df.particion == "prueba"]
CONDICIONES = {
    "C1 Referencia (separadas)": (te[(te.tipo == "varias") & ~te.contacto].nombre.tolist(), None),
    "C2 Monedas en contacto": (te[(te.tipo == "varias") & te.contacto].nombre.tolist(), None),
    "C3 Iluminación alterada": (te[(te.tipo == "varias") & ~te.contacto].nombre.tolist(), iluminacion_alterada),
    "C4 Ruido y desenfoque": (te[(te.tipo == "varias") & ~te.contacto].nombre.tolist(), ruido_desenfoque),
    "Control: una moneda": (te[te.tipo == "una"].nombre.tolist(), None),
}
display(pd.DataFrame({c: dict(imágenes=len(v[0]), monedas=sum(len(GT[n]) for n in v[0]),
                              **{NOMBRES[k]: sum(m[0] == k for n in v[0] for m in GT[n]) for k in range(5)})
                      for c, v in CONDICIONES.items()}).T)

ej = CONDICIONES["C1 Referencia (separadas)"][0][:3] + CONDICIONES["C2 Monedas en contacto"][0][:1]
fig, ax = plt.subplots(len(ej), 3, figsize=(13, 3.3 * len(ej)))
for i, n in enumerate(ej):
    base_img = leer(n)
    trio = [(base_img, "C2 contacto (original)" if n in CONDICIONES["C2 Monedas en contacto"][0] else "C1 original"),
            (iluminacion_alterada(base_img, n), "iluminación alterada (C3)"), (ruido_desenfoque(base_img, n), "ruido y desenfoque (C4)")]
    for j, (im_, t) in enumerate(trio):
        ax[i, j].imshow(cv2.cvtColor(im_, cv2.COLOR_BGR2RGB)); ax[i, j].set_title(f"{n} — {t}", fontsize=8); ax[i, j].axis("off")
plt.tight_layout(); guardar_fig("06_condiciones"); plt.show()"""),

("code", r"""# ---- Predicciones de ambos métodos en todas las condiciones -------------------------------
PRED = {}                      # (método, condición) -> {nombre: predicción}
CACHE_TE = {}                  # detecciones clásicas de las fotos de prueba originales (para la curva de datos)
for cond, (nombres, transf) in CONDICIONES.items():
    pc, py = {}, {}
    for n in nombres:
        img = leer(n) if transf is None else transf(leer(n), n)
        circs, F = detectar_clasico(img, PARAMS_CLASICO)
        if transf is None:
            CACHE_TE[n] = (circs, F)
        pc[n] = clasificar(SVM_CLASICO, circs, F)
        py[n] = predecir_yolo(MODELO_YOLO, img)
    PRED[("Clásico", cond)], PRED[("YOLO", cond)] = pc, py
UMBRAL = {"Clásico": TAU_CLASICO, "YOLO": TAU_YOLO}
RES, POR_IMG, CONF, AP50 = {}, {}, {}, {}
for (met, cond), pr in PRED.items():
    RES[(met, cond)], POR_IMG[(met, cond)], CONF[(met, cond)], AP50[(met, cond)] = evaluar(pr, CONDICIONES[cond][0], UMBRAL[met])
tabla_res = pd.DataFrame(RES).T
tabla_res.index.names = ["método", "condición"]
tabla_res = tabla_res.reorder_levels([1, 0]).sort_index(level=0, sort_remaining=False)
tabla_res = tabla_res.loc[[(c, m) for c in CONDICIONES for m in ("Clásico", "YOLO")]]
tabla_res.to_csv(BASE / "resultados_por_condicion.csv")
cols = ["imágenes", "MAE monto (R$)", "monto exacto (%)", "conteo exacto (%)", "sobreconteo (%)", "subconteo (%)",
        "precision", "recall", "F1", "mAP@0.5", "mAP@0.5:0.95"]
display(tabla_res[cols].style.format({c: "{:.3f}" for c in ["MAE monto (R$)", "precision", "recall", "F1", "mAP@0.5", "mAP@0.5:0.95"]} |
                                       {c: "{:.1f}" for c in ["monto exacto (%)", "conteo exacto (%)", "sobreconteo (%)", "subconteo (%)"]} | {"imágenes": "{:.0f}"}))"""),

("code", r"""# ---- Gráficos por condición ---------------------------------------------------------------
conds = list(CONDICIONES)
etq = [c.split(" ", 1)[0] if c[:2] in ("C1", "C2", "C3", "C4") else "Control" for c in conds]
fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
for a, met_col, titulo in zip(ax, ["MAE monto (R$)", "monto exacto (%)", "F1", "mAP@0.5"],
                              ["Error medio del monto (R$) ↓", "Fotos con monto exacto (%) ↑", "F1 de detección+clase ↑", "mAP@0,5 ↑"]):
    x = np.arange(len(conds))
    for k, (met, col) in enumerate([("Clásico", "#e76f51"), ("YOLO", "#264653")]):
        vals = [RES[(met, c)][met_col] for c in conds]
        b = a.bar(x + (k - 0.5) * 0.38, vals, 0.38, label=met, color=col)
        a.bar_label(b, fmt="%.2f" if "MAE" in met_col else ("%.1f" if "%" in met_col else "%.3f"), fontsize=7, rotation=90, padding=2)
    a.set_xticks(x, etq); a.set_title(titulo, fontsize=10)
    if "MAE" in met_col:
        a.set_ylim(0, max(RES[(m, c)][met_col] for m in ("Clásico", "YOLO") for c in conds) * 1.25 + 1e-3)
    else:
        a.set_ylim(0, (100 if "%" in met_col else 1) * 1.18)
ax[0].legend(); plt.tight_layout(); guardar_fig("06_resultados_condiciones"); plt.show()"""),

("code", r"""# ---- Detalle por denominación: AP@0,5 y matrices de confusión ---------------------------
ap_tab = pd.DataFrame({(met, c.split(" ", 1)[0] if c[:2] in ("C1", "C2", "C3", "C4") else "Control"): AP50[(met, c)] for c in conds for met in ("Clásico", "YOLO")},
                      index=NOMBRES)
display(ap_tab.style.format("{:.3f}").background_gradient(cmap="RdYlGn", vmin=0.5, vmax=1.0))
fig, ax = plt.subplots(2, 4, figsize=(19, 8.2))
etiq_f, etiq_c = NOMBRES + ["fondo"], NOMBRES + ["no det."]
for i, met in enumerate(("Clásico", "YOLO")):
    for j, c in enumerate(conds[:4]):
        M = CONF[(met, c)]; a = ax[i, j]
        a.imshow(np.log1p(M), cmap="Blues")
        for (r_, c_), v in np.ndenumerate(M):
            if v:
                a.text(c_, r_, str(v), ha="center", va="center", fontsize=8, color="w" if v > M.max() / 3 else "k")
        a.set_xticks(range(6), etiq_c, fontsize=8); a.set_yticks(range(6), etiq_f, fontsize=8)
        a.set_title(f"{met} — {c}", fontsize=9); a.set_xlabel("predicho"); a.set_ylabel("real")
plt.tight_layout(); guardar_fig("06_matrices_confusion"); plt.show()"""),

("code", r"""# ---- ¿Las diferencias son reales? Intervalos de confianza por bootstrap pareado ----------
def bootstrap_par(a, b, fn, B=2000, semilla=SEMILLA):
    rng = np.random.default_rng(semilla); n = len(a); idx = rng.integers(0, n, (B, n))
    difs = fn(b[idx]) - fn(a[idx])
    return fn(b) - fn(a), np.percentile(difs, 2.5), np.percentile(difs, 97.5)

filas = []
for c in conds:
    dc, dy = POR_IMG[("Clásico", c)].set_index("nombre"), POR_IMG[("YOLO", c)].set_index("nombre").loc[POR_IMG[("Clásico", c)].nombre]
    ec, ey = (dc.monto_pred - dc.monto_real).abs().values / 100, (dy.monto_pred - dy.monto_real).abs().values / 100
    d_mae = bootstrap_par(ec, ey, lambda x: x.mean(axis=-1))
    d_exa = bootstrap_par((ec == 0).astype(float), (ey == 0).astype(float), lambda x: 100 * x.mean(axis=-1))
    filas.append({"condición": c, "Δ MAE monto (R$) YOLO − Clásico": d_mae[0], "IC95 % MAE": f"[{d_mae[1]:+.3f}, {d_mae[2]:+.3f}]",
                  "Δ monto exacto (pp) YOLO − Clásico": d_exa[0], "IC95 % exacto": f"[{d_exa[1]:+.1f}, {d_exa[2]:+.1f}]"})
boot = pd.DataFrame(filas).set_index("condición")
display(boot.style.format({"Δ MAE monto (R$) YOLO − Clásico": "{:+.3f}", "Δ monto exacto (pp) YOLO − Clásico": "{:+.1f}"}))
print("Lectura: si el intervalo no contiene 0, la diferencia entre métodos es consistente (no se debe al azar de las fotos).")

fig, ax = plt.subplots(1, 4, figsize=(18, 3.3), sharey=True)
for a, c in zip(ax, conds[:4]):
    for met, col in [("Clásico", "#e76f51"), ("YOLO", "#264653")]:
        d = POR_IMG[(met, c)]; e = (d.monto_pred - d.monto_real) / 100
        a.hist(e.clip(-1, 1), bins=np.arange(-1.025, 1.05, 0.05), alpha=0.6, label=met, color=col)
    a.set_yscale("log"); a.set_title(c, fontsize=9); a.set_xlabel("monto predicho − real (R$)")
ax[0].legend(); ax[0].set_ylabel("n.º de fotos (escala log)"); plt.tight_layout(); guardar_fig("06_errores_monto"); plt.show()"""),

("code", r"""# ---- Tiempo, recursos y costo de preparación ---------------------------------------------
# Comparación justa: AMBOS métodos se cronometran en la misma CPU (1 hilo, y YOLO también con
# todos los hilos). Si hay GPU, se agrega el tiempo de YOLO en GPU como referencia aparte.
muestra = CONDICIONES["C1 Referencia (separadas)"][0][:120]
imgs_t = [leer(n) for n in muestra]
def cronometrar(fn, reps=1):
    for im_ in imgs_t[:5]:
        fn(im_)                                               # calentamiento
    t = []
    for im_ in imgs_t:
        t0 = time.perf_counter(); fn(im_); t.append(time.perf_counter() - t0)
    return 1000 * np.median(t), 1000 * np.mean(t)
hilos_torch = torch.get_num_threads()
cv2.setNumThreads(1)
t_cla = cronometrar(lambda im_: clasificar(SVM_CLASICO, *detectar_clasico(im_, PARAMS_CLASICO)))
YOLO_CPU = YOLO(str(PESOS / "yolo11n_monedas_best.pt"))              # instancia aparte, fija en CPU
torch.set_num_threads(1)
t_y1 = cronometrar(lambda im_: predecir_yolo(YOLO_CPU, im_, TAU_YOLO, device="cpu"))
torch.set_num_threads(hilos_torch)
t_yn = cronometrar(lambda im_: predecir_yolo(YOLO_CPU, im_, TAU_YOLO, device="cpu"))
t_gpu = cronometrar(lambda im_: predecir_yolo(MODELO_YOLO, im_, TAU_YOLO)) if torch.cuda.is_available() else (np.nan, np.nan)
cv2.setNumThreads(-1)
flops = None
try:
    flops = MODELO_YOLO.info(verbose=False)[3]
except Exception:
    pass
n_sv = int(sum(len(cc.estimator.support_) for cc in SVM_CLASICO[-1].calibrated_classifiers_))
recursos = pd.DataFrame({
    "Clásico (Hough + SVM)": {
        "CPU, 1 hilo (ms por imagen, mediana)": t_cla[0], f"CPU, {hilos_torch} hilos (ms por imagen, mediana)": np.nan, "GPU (ms por imagen, mediana)": np.nan,
        "parámetros entrenables": f"{n_sv} vectores de soporte × {X_tr.shape[1]} características",
        "tamaño del modelo en disco (MB)": (PESOS / "clasico_svm.joblib").stat().st_size / 1e6,
        "GFLOPs por imagen": "— (operaciones clásicas, sin red)",
        "tiempo de entrenamiento": f"{T_ENTRENAMIENTO_CLASICO / 60:.1f} min en CPU (extracción + SVM)",
        "anotación necesaria": "denominación de cada moneda (centro y radio los aporta Hough)",
        "hiperparámetros ajustados": "5 (umbral, param2, C, gamma, τ)"},
    "YOLO11n (fine-tuning)": {
        "CPU, 1 hilo (ms por imagen, mediana)": t_y1[0], f"CPU, {hilos_torch} hilos (ms por imagen, mediana)": t_yn[0], "GPU (ms por imagen, mediana)": t_gpu[0],
        "parámetros entrenables": f"{n_par / 1e6:.2f} M de pesos",
        "tamaño del modelo en disco (MB)": (PESOS / "yolo11n_monedas_best.pt").stat().st_size / 1e6,
        "GFLOPs por imagen": f"{flops:.1f} (a 640 px)" if flops else "6,5 (a 640 px, según Ultralytics)",
        "tiempo de entrenamiento": f"{info_ent['yolo11n_monedas']['horas']:.2f} h en {info_ent['yolo11n_monedas']['disp']} ({info_ent['yolo11n_monedas']['epocas']} épocas)",
        "anotación necesaria": "caja + denominación de cada moneda",
        "hiperparámetros ajustados": "épocas (parada temprana) y τ; el resto, valores estándar"}})
display(recursos)
gpu_txt = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "sin GPU"
print(f"Hardware: {platform.processor() or 'CPU x86-64'}, {os.cpu_count()} hilos lógicos, {gpu_txt}. "
      f"En la misma CPU, el clásico (1 hilo) tarda {t_cla[0]:.0f} ms y YOLO {t_y1[0]:.0f} ms con 1 hilo y {t_yn[0]:.0f} ms con {hilos_torch} hilos.")"""),

("code", r"""# ---- ¿Cuántos datos necesita cada uno? Curva de aprendizaje -------------------------------
EVAL_DATOS = CONDICIONES["C1 Referencia (separadas)"][0] + CONDICIONES["C2 Monedas en contacto"][0]   # prueba original, varias monedas
perm_tr = np.random.default_rng(SEMILLA).permutation(len(tr_ord))
filas = []
for frac in (0.05, 0.10, 0.25, 0.50, 1.00):
    sub = sorted(np.array(tr_ord)[perm_tr[:round(frac * len(tr_ord))]].tolist())
    if frac == 0.10:
        assert sub == SUB10                                    # el mismo 10 % con el que se entrenó YOLO
    Xs = np.vstack([CACHE_TR[n][1] for n in sub]); ys = np.concatenate([ETIQ_TR[n] for n in sub])
    t0 = time.perf_counter(); mod = entrenar_svm(Xs, ys, SVM_C, SVM_GAMMA); tf = time.perf_counter() - t0
    r, *_ = evaluar({n: clasificar(mod, *CACHE_TE[n]) for n in EVAL_DATOS}, EVAL_DATOS, TAU_CLASICO)
    filas.append(dict(método="Clásico", fracción=frac, fotos=len(sub), monedas=int((ys < NC).sum()), **{k: r[k] for k in ("MAE monto (R$)", "monto exacto (%)", "F1", "mAP@0.5")}))
for frac, w in ((0.10, "yolo11n_monedas_10pct_best.pt"), (1.00, "yolo11n_monedas_best.pt")):
    mod = YOLO(str(PESOS / w))
    r, *_ = evaluar({n: predecir_yolo(mod, leer(n)) for n in EVAL_DATOS}, EVAL_DATOS, TAU_YOLO)
    nf = len(SUB10) if frac < 1 else len(tr_ord)
    filas.append(dict(método="YOLO", fracción=frac, fotos=nf, monedas=sum(len(GT[n]) for n in (SUB10 if frac < 1 else tr_ord)),
                      **{k: r[k] for k in ("MAE monto (R$)", "monto exacto (%)", "F1", "mAP@0.5")}))
curva = pd.DataFrame(filas)
display(curva)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
for met, col, mk in [("Clásico", "#e76f51", "o"), ("YOLO", "#264653", "s")]:
    d = curva[curva.método == met]
    ax[0].plot(d.fotos, d["monto exacto (%)"], marker=mk, color=col, label=met)
    ax[1].plot(d.fotos, d["F1"], marker=mk, color=col, label=met)
for a, t in zip(ax, ["Fotos con monto exacto (%) vs. fotos de entrenamiento", "F1 vs. fotos de entrenamiento"]):
    a.set_xscale("log"); a.set_xlabel("fotos de entrenamiento (escala log)"); a.set_title(t, fontsize=10); a.legend()
    a.set_xticks(sorted(curva.fotos.unique()), sorted(curva.fotos.unique())); a.minorticks_off()   # marcas solo en los tamaños probados
plt.tight_layout(); guardar_fig("06_curva_datos"); plt.show()"""),
]
