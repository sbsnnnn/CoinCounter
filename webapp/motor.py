"""Motor de la web app: método clásico (Hough + SVM) y YOLO11n (ONNX) sobre una foto.

El código del clásico se copió del notebook (celdas 20 y 26) sin cambiar la lógica, para que
la web dé los mismos resultados que se evaluaron. YOLO corre con onnxruntime, sin PyTorch.
"""
import base64
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import onnxruntime as ort

VALORES = [5, 10, 25, 50, 100]               # centavos; el índice es el id de clase
NOMBRES = ["5c", "10c", "25c", "50c", "1R"]
NC = len(VALORES)
ANCHO, ALTO = 640, 480                       # tamaño de las fotos del dataset: el clásico depende del radio en píxeles
TAU_YOLO = 0.7                               # umbral elegido en validación (notebook, celda 30)
R_MIN, R_MAX = 24, 50                        # radios plausibles en píxeles (notebook, celda 20)


# ---- Preparación de la foto ------------------------------------------------------------------
def preparar(img):
    """Deja la foto en 640 × 480 como las del dataset: horizontal, recortada al centro a 4:3."""
    avisos = []
    h, w = img.shape[:2]
    if h > w:                                # las monedas no cambian al girar; así se conserva la escala
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        h, w = w, h
    if abs(w / h - 4 / 3) > 0.02:
        if w / h > 4 / 3:
            nw = round(h * 4 / 3)
            img = img[:, (w - nw) // 2:(w - nw) // 2 + nw]
        else:
            nh = round(w * 3 / 4)
            img = img[(h - nh) // 2:(h - nh) // 2 + nh]
        avisos.append("La foto no era 4:3; se recortó al centro.")
    interp = cv2.INTER_AREA if img.shape[1] > ANCHO else cv2.INTER_LINEAR
    return cv2.resize(img, (ANCHO, ALTO), interpolation=interp), avisos


# ---- Método clásico (notebook, celda 20) -----------------------------------------------------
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
    out, (H, W) = [], mascara.shape
    for cx, cy, r in circulos:
        x0, x1, y0, y1 = int(max(0, cx - r)), int(min(W, cx + r + 1)), int(max(0, cy - r)), int(min(H, cy + r + 1))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dentro = (xx - cx) ** 2 + (yy - cy) ** 2 <= (0.8 * r) ** 2
        if dentro.any() and mascara[y0:y1, x0:x1][dentro].mean() > frac:
            out.append((cx, cy, r))
    return out


def caracteristicas(norm_u8, circ):
    cx, cy, r = circ
    h, w = norm_u8.shape[:2]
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
    norm, nu8, _ = normalizar(img)
    m = mascara_monedas(norm, p["umbral"])
    circs = filtrar_por_mascara(hough_circulos(nu8, p["param2"]), m)   # el detector elegido en validación fue Hough
    F = np.array([caracteristicas(nu8, c) for c in circs], np.float32).reshape(-1, 14)
    return circs, F


# ---- Motor -----------------------------------------------------------------------------------
class Motor:
    def __init__(self, carpeta_modelos):
        carpeta = Path(carpeta_modelos)
        c = joblib.load(carpeta / "clasico_svm.joblib")
        assert c["params"]["detector"] == "hough", "motor.py solo implementa el detector Hough"
        self.svm, self.params_clasico, self.tau_clasico = c["modelo"], c["params"], c["tau"]
        opciones = ort.SessionOptions()
        opciones.intra_op_num_threads = 1         # Render Free da 0,1 CPU: más hilos solo compiten
        self.yolo = ort.InferenceSession(str(carpeta / "yolo_monedas.onnx"), opciones, providers=["CPUExecutionProvider"])

    def clasico(self, img):
        circs, F = detectar_clasico(img, self.params_clasico)
        if not circs:
            return []
        pr = self.svm.predict_proba(F)
        p_mon = np.zeros((len(F), NC))
        for k, c in enumerate(self.svm.classes_):
            if c < NC:                            # la clase NC es "no moneda"
                p_mon[:, c] = pr[:, k]
        cls, sc = p_mon.argmax(1), p_mon.max(1)
        return [(int(k), float(s), [cx - r, cy - r, cx + r, cy + r])
                for (cx, cy, r), k, s in zip(circs, cls, sc) if s >= self.tau_clasico]

    def yolo11(self, img):
        # el ONNX se exportó a 480 × 640, igual que Ultralytics con fotos 4:3: no hace falta relleno
        x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        salida = self.yolo.run(None, {self.yolo.get_inputs()[0].name: x})[0][0].T   # (8400, 4 + NC)
        scores = salida[:, 4:]
        cls, sc = scores.argmax(1), scores.max(1)
        k = sc >= TAU_YOLO                        # equivale a filtrar después del NMS: solo suprime una caja otra de mayor score
        cxcywh, cls, sc = salida[k, :4], cls[k], sc[k]
        if len(sc) == 0:
            return []
        xywh = np.column_stack([cxcywh[:, 0] - cxcywh[:, 2] / 2, cxcywh[:, 1] - cxcywh[:, 3] / 2, cxcywh[:, 2], cxcywh[:, 3]])
        idx = cv2.dnn.NMSBoxesBatched(xywh.tolist(), sc.tolist(), cls.tolist(), TAU_YOLO, 0.7)   # NMS por clase, IoU 0,7
        out = []
        for i in np.array(idx).reshape(-1)[:100]:
            x, y, w, h = xywh[i]
            out.append((int(cls[i]), float(sc[i]), [x, y, x + w, y + h]))
        return out

    def analizar(self, img):
        foto, avisos = preparar(img)
        metodos = {}
        for nombre, fn in (("yolo", self.yolo11), ("clasico", self.clasico)):
            t0 = time.perf_counter()
            dets = fn(foto)
            ms = round(1000 * (time.perf_counter() - t0))
            monedas = [dict(clase=NOMBRES[k], valor_centavos=VALORES[k], confianza=round(s, 3),
                            caja=[round(float(np.clip(v, 0, ANCHO if j % 2 == 0 else ALTO)), 1) for j, v in enumerate(caja)])
                       for k, s, caja in dets]
            metodos[nombre] = dict(
                total_centavos=sum(m["valor_centavos"] for m in monedas),
                cantidad=len(monedas),
                por_denominacion={n: sum(m["clase"] == n for m in monedas) for n in NOMBRES},
                monedas=monedas, ms=ms)
        if all(m["cantidad"] == 0 for m in metodos.values()):
            avisos.append("No se encontraron monedas. Revisa que estén sobre un fondo blanco liso y bien enfocadas.")
        ok, jpg = cv2.imencode(".jpg", foto, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return dict(imagen=dict(ancho=ANCHO, alto=ALTO, jpeg_base64=base64.b64encode(jpg.tobytes()).decode()),
                    metodos=metodos, advertencias=avisos)
