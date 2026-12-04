"""Entrenamiento/evaluación del clasificador SVM sobre las detecciones clásicas."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
import classic, metricas

NO_MONEDA = 5


def cajas_de(circs):
    return np.array([[c[0] - c[3], c[1] - c[3], c[0] + c[3], c[1] + c[3]] for c in circs], float).reshape(-1, 4)


def gt_de(monedas):
    return dict(cajas=np.array([m[4:8] for m in monedas], float).reshape(-1, 4),
                clases=np.array([m[0] for m in monedas], int))


def extraer(nombres, imgs, gt, P):
    """Corre el detector y etiqueta cada detección con la clase de la moneda real
    que cubre (IoU >= 0.5) o con NO_MONEDA."""
    X, y, cache = [], [], {}
    for n in nombres:
        circs, F = classic.procesar(imgs[n], P)
        cache[n] = (circs, F)
        g = gt_de(gt[n])
        pares, _ = metricas.emparejar(cajas_de(circs), np.zeros(len(circs), int), np.ones(len(circs)),
                                      g["cajas"], g["clases"], 0.5, con_clase=False)
        lab = np.full(len(circs), NO_MONEDA)
        for i, j in pares:
            lab[i] = g["clases"][j]
        X.append(F); y.append(lab)
    return np.vstack(X), np.concatenate(y), cache


def entrenar_svm(X, y, C=10.0, gamma="scale"):
    # SVM RBF + calibración de Platt (probabilidades) con validación cruzada interna
    svm = SVC(C=C, gamma=gamma, kernel="rbf", class_weight="balanced", random_state=0)
    modelo = make_pipeline(StandardScaler(), CalibratedClassifierCV(svm, method="sigmoid", cv=5, ensemble=False))
    return modelo.fit(X, y)


def predecir(modelo, cache_img):
    """Para una imagen: cajas, denominación más probable y score = P(esa denominación).
    Si el SVM cree que no es moneda, esa probabilidad es baja y la detección queda bajo el
    umbral de decisión (que se ajusta en validación)."""
    circs, F = cache_img
    if len(circs) == 0:
        return dict(cajas=np.zeros((0, 4)), clases=np.zeros(0, int), scores=np.zeros(0))
    pr = modelo.predict_proba(F)
    clases_modelo = list(modelo.classes_)
    p_mon = np.zeros((len(F), 5))
    for k, c in enumerate(clases_modelo):
        if c < 5:
            p_mon[:, c] = pr[:, k]
    cls = p_mon.argmax(1)
    score = p_mon.max(1)          # confianza = probabilidad de la denominación elegida
    return dict(cajas=cajas_de(circs), clases=cls, scores=score)
