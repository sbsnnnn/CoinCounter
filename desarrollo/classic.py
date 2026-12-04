"""Método clásico: normalización de iluminación, segmentación, separación de monedas
en contacto (transformada de distancia + watershed) o Hough, y clasificación con SVM."""
import math
import cv2
import numpy as np
from skimage.segmentation import watershed

R_MIN, R_MAX = 24, 50          # radios plausibles en px (de las anotaciones de entrenamiento)


def fondo_y_normalizacion(img, escala=8, k_cierre=15):
    """Estima el fondo (papel) con un cierre morfológico en baja resolución, que borra
    los objetos oscuros pequeños (monedas), y divide la imagen por él:
    corrige la iluminación no uniforme y el balance de blancos a la vez."""
    h, w = img.shape[:2]
    peq = cv2.resize(img, (w // escala, h // escala), interpolation=cv2.INTER_AREA)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_cierre, k_cierre))
    fondo = cv2.morphologyEx(peq, cv2.MORPH_CLOSE, ker)
    fondo = cv2.GaussianBlur(fondo, (0, 0), 3)
    fondo = cv2.resize(fondo, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) + 1.0
    norm = img.astype(np.float32) / fondo            # papel ≈ 1.0 en los 3 canales
    norm_u8 = np.clip(norm * 200.0, 0, 255).astype(np.uint8)
    return norm, norm_u8


def mascara_monedas(norm, umbral=0.80, k_apertura=5, k_cierre=7, area_min=900):
    """Píxeles más oscuros que el papel (en la imagen normalizada) -> moneda."""
    gris = norm.mean(axis=2)
    m = (gris < umbral).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_apertura, k_apertura)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_cierre, k_cierre)))
    # rellenar agujeros (brillos especulares dentro de la moneda)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    borde = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    for i in range(1, n):
        if i not in borde and stats[i, cv2.CC_STAT_AREA] < 3000:
            m[lab == i] = 1
    # descartar manchas pequeñas
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < area_min:
            m[lab == i] = 0
    return m


def detectar_watershed(norm_u8, mascara, sep_min=22, frac_pico=0.55):
    """Picos de la transformada de distancia = centros de moneda (marcadores);
    el valor del pico ≈ radio. Watershed reparte la máscara entre los marcadores."""
    dt = cv2.distanceTransform(mascara, cv2.DIST_L2, 5)
    k = 2 * sep_min + 1
    maxloc = cv2.dilate(dt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    picos = ((dt >= maxloc - 1e-3) & (dt > frac_pico * R_MIN)).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(picos, connectivity=8)
    marcadores = np.zeros(mascara.shape, np.int32)
    circulos = []
    for i in range(1, n):
        cx, cy = cent[i]
        ys, xs = np.where(lab == i)
        r = float(dt[ys, xs].max())
        circulos.append([float(cx), float(cy), r])
        marcadores[lab == i] = len(circulos)
    if not circulos:
        return [], marcadores
    # watershed clásico sobre el relieve -distancia: cada marcador inunda su cuenca
    # dentro de la máscara y las líneas de división quedan en los "cuellos" entre monedas
    regiones = watershed(-dt, marcadores, mask=mascara.astype(bool))
    # radio corregido: radio equivalente del área de su región (si no es mucho mayor que el pico)
    for j, c in enumerate(circulos, start=1):
        area = float((regiones == j).sum())
        r_eq = math.sqrt(area / math.pi) if area > 0 else c[2]
        c.append(r_eq)
    return circulos, regiones


def detectar_hough(norm_u8, mascara, dp=1.2, param1=80, param2=22, sep_min=44):
    gris = cv2.medianBlur(cv2.cvtColor(norm_u8, cv2.COLOR_BGR2GRAY), 5)
    cs = cv2.HoughCircles(gris, cv2.HOUGH_GRADIENT, dp=dp, minDist=sep_min, param1=param1,
                          param2=param2, minRadius=R_MIN, maxRadius=R_MAX)
    circulos = []
    if cs is not None:
        for cx, cy, r in cs[0]:
            # descartar círculos cuyo interior es mayormente papel
            yy, xx = np.ogrid[:gris.shape[0], :gris.shape[1]]
            x0, x1 = int(max(0, cx - r)), int(min(gris.shape[1], cx + r + 1))
            y0, y1 = int(max(0, cy - r)), int(min(gris.shape[0], cy + r + 1))
            sub = mascara[y0:y1, x0:x1]
            d2 = (xx[:, x0:x1] - cx) ** 2 + (yy[y0:y1] - cy) ** 2
            dentro = d2 <= (0.8 * r) ** 2
            if dentro.sum() and sub[dentro].mean() > 0.5:
                circulos.append([float(cx), float(cy), float(r), float(r)])
    return circulos, None


def caracteristicas(norm_u8, circulo):
    """Vector de características de una moneda: tamaño + color del centro y del anillo."""
    cx, cy, r_pico, r_eq = circulo
    r = r_eq
    h, w = norm_u8.shape[:2]
    x0, x1 = int(max(0, cx - r)), int(min(w, cx + r + 1))
    y0, y1 = int(max(0, cy - r)), int(min(h, cy + r + 1))
    parche = norm_u8[y0:y1, x0:x1]
    lab = cv2.cvtColor(parche, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    hsv = cv2.cvtColor(parche, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rho = (np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(r, 1)).reshape(-1)
    centro, anillo = rho < 0.5, (rho > 0.65) & (rho < 0.92)
    if centro.sum() < 5 or anillo.sum() < 5:
        centro = anillo = rho < 1.0
    f = [r_pico, r_eq]
    for zona in (centro, anillo):
        L, a, b = lab[zona].mean(0)
        f += [L, a, b, lab[zona, 0].std(), hsv[zona, 1].mean()]
    f += [f[7] - f[2], f[8] - f[3], f[9] - f[4]]          # anillo - centro (L, a, b): bimetálica
    return f


NOMBRES_CARACT = ["r_pico", "r_area",
                  "L_centro", "a_centro", "b_centro", "Lstd_centro", "S_centro",
                  "L_anillo", "a_anillo", "b_anillo", "Lstd_anillo", "S_anillo",
                  "dL", "da", "db"]


def procesar(img, p):
    """Pipeline completo sin clasificar: devuelve círculos y sus características."""
    norm, norm_u8 = fondo_y_normalizacion(img)
    m = mascara_monedas(norm, p["umbral"], p["k_apertura"], p["k_cierre"])
    if p["detector"] == "watershed":
        circs, _ = detectar_watershed(norm_u8, m, p["sep_min"], p["frac_pico"])
    else:
        circs, _ = detectar_hough(norm_u8, m, param2=p["param2"], sep_min=p["sep_min_h"])
    feats = [caracteristicas(norm_u8, c) for c in circs]
    return circs, np.array(feats, np.float32).reshape(-1, len(NOMBRES_CARACT))
