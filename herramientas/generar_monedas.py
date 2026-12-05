"""Construye las monedas del hero como mallas de triángulos a partir de las imágenes de referencia
(herramientas/referencias_monedas) y las guarda en webapp/static/monedas.js.

Por moneda:
1. Aro: polígono exterior regular (lados y fase medidos en la referencia) y polígono interior alineado;
   la franja entre ambos se triangula en zigzag (facetas de bisel).
2. Regiones interiores: el relieve claro (número, texto, estrellas, bandas, franjas) sale de la
   referencia por umbral de luminancia y se simplifica a polígonos de lados rectos; las estrellas se
   redibujan regulares. En 1 real además: centro plateado, filete y franjas oscuras del anillo dorado.
3. Triangulación de Delaunay conforme: los bordes de las regiones se densifican y se parten hasta que
   todos son aristas de la malla, así ningún triángulo cruza de una región a otra.
4. Color plano por triángulo: el promedio de los píxeles de la referencia que caen dentro del
   triángulo y en su misma región; después se reduce a una paleta por moneda.
5. Validación: la malla se rasteriza y se compara con la referencia (SSIM, IoU, ΔE2000).

Todo es determinista (semilla fija). Uso: python herramientas/generar_monedas.py [carpeta_de_control]
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import Delaunay
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity

RAIZ = Path(__file__).resolve().parents[1]
REFS = RAIZ / "herramientas" / "referencias_monedas"
DESTINO = RAIZ / "webapp" / "static" / "monedas.js"
C0, R = 300, 292          # lienzo de 600 × 600; radio exterior de la moneda
LADO = 28                 # separación de los puntos interiores de la malla
PASO_BORDE = 12           # separación de los puntos sobre los bordes de las regiones
PALETA = 56               # colores por moneda

# Medidas tomadas de cada referencia (perfil radial y angular de luminancia):
#   lados: vértices de la silueta; sub: facetas del aro por lado; fase: ángulo (grados) de un vértice;
#   aro: radio donde termina el aro; relieve: radio máximo del relieve; quitar: facetas claras sueltas.
MONEDAS = {
    "5c": {"lados": 16, "sub": 2, "fase": -90 - 11.25, "aro": 252, "relieve": 246, "ajuste": -10,
           "quitar": [(111, 176), (386, 110)]},
    "10c": {"lados": 16, "sub": 2, "fase": -90 - 11.25, "aro": 252, "relieve": 246, "quitar": [(65, 267)]},
    "25c": {"lados": 29, "sub": 1, "fase": 2.41, "aro": 257, "relieve": 250},
    "50c": {"lados": 29, "sub": 1, "fase": 3.03, "aro": 258, "relieve": 251},
    # 1 real: el centro plateado no es concéntrico con la silueta (círculo ajustado a la región plateada)
    "1R": {"lados": 28, "sub": 1, "fase": 0.36, "aro": 258, "relieve": 194, "centro": 200, "filete": 207,
           "centro_xy": (298.0, 304.5)},
}
REGIONES = ["aro", "campo", "relieve", "anillo", "filete", "franjas"]   # en 1 real el "campo" es el centro plateado


# ---------- referencia ----------
def normalizar(img):
    """Recorta la moneda y la escala para que su radio exterior mida 292 en un lienzo de 600."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 2] < 215) | (hsv[..., 1] > 50)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    (x, y), r = cv2.minEnclosingCircle(max(cs, key=cv2.contourArea))
    s = R / r
    M = np.float32([[s, 0, C0 - s * x], [0, s, C0 - s * y]])
    return cv2.warpAffine(img, M, (600, 600), flags=cv2.INTER_AREA, borderValue=(255, 255, 255))


def silueta_ref(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lum = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]
    m = ((lum < 236) | (hsv[..., 1] > 22)).astype(np.uint8)   # tolerante: los dientes gris claro del 50c
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0


YY, XX = np.mgrid[:600, :600]
DIST = np.hypot(XX - C0, YY - C0)


def umbral(img, zona, ajuste=0, oscuro=False):
    """Máscara de lo claro (u oscuro) dentro de la zona: Otsu sobre la luminancia suavizada."""
    lum = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0], (0, 0), 1.1)
    t, _ = cv2.threshold(lum[zona].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (((lum < t) if oscuro else (lum > t + ajuste)) & zona).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


# ---------- polígonos de las regiones ----------
def estrella(cx, cy, r, interior=0.45):
    a = np.pi * np.arange(10) / 5 - np.pi / 2
    rr = np.where(np.arange(10) % 2, r * interior, r)
    return np.stack([cx + rr * np.cos(a), cy + rr * np.sin(a)], 1)


def es_estrella(c):
    """Pieza sobre el texto, cóncava como una estrella y con el área de una estrella para su radio."""
    (_, cy), r = cv2.minEnclosingCircle(c)
    area = cv2.contourArea(c)
    return cy < 340 and 1.2 < area / r ** 2 < 1.8 and 0.55 < area / cv2.contourArea(cv2.convexHull(c)) < 0.72


def contornos(m, quitar=(), minimo=180, eps=1.4, estrellas=True):
    """Polígonos de lados rectos (exteriores y huecos) de una máscara; las estrellas, regulares."""
    cs, h = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return []
    padre = h[0][:, 3]
    fuera = {i for i, c in enumerate(cs) if cv2.contourArea(c) < minimo
             or any(cv2.pointPolygonTest(c, (float(x), float(y)), True) > -4 for x, y in quitar)}
    out = []
    for i, c in enumerate(cs):
        if i in fuera or padre[i] in fuera:
            continue
        if estrellas and padre[i] == -1 and es_estrella(c):
            (cx, cy), r = cv2.minEnclosingCircle(c)
            out.append(estrella(cx, cy, r))
        else:
            p = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(float)
            if len(p) >= 3:
                out.append(p)
    return out


def circulo(r, n, centro=(C0, C0)):
    a = 2 * np.pi * (np.arange(n) + 0.5) / n
    return np.stack([centro[0] + r * np.cos(a), centro[1] + r * np.sin(a)], 1)


def pintar(polys, valor, img):
    """Rellena polígonos con huecos (regla par-impar) en una imagen de etiquetas."""
    m = np.zeros(img.shape, np.uint8)
    for p in polys:
        capa = np.zeros(img.shape, np.uint8)
        cv2.fillPoly(capa, [np.round(p * 4).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=2)
        m ^= capa
    img[m > 0] = valor


# ---------- aro ----------
def aro(cfg):
    """Puntos exterior e interior del aro y sus triángulos en zigzag (comparten vértices)."""
    n, sub, f = cfg["lados"], cfg["sub"], math.radians(cfg["fase"])
    vert = [(C0 + R * math.cos(f + 2 * math.pi * i / n), C0 + R * math.sin(f + 2 * math.pi * i / n)) for i in range(n)]
    afuera = [tuple(np.add(np.multiply(vert[i], 1 - t / sub), np.multiply(vert[(i + 1) % n], t / sub)))
              for i in range(n) for t in range(sub)]
    k = len(afuera)
    escala = cfg["aro"] / (R * math.cos(math.pi / n))       # el interior es la silueta reducida
    medio = [((afuera[i][0] + afuera[(i + 1) % k][0]) / 2, (afuera[i][1] + afuera[(i + 1) % k][1]) / 2) for i in range(k)]
    adentro = [(C0 + (x - C0) * escala, C0 + (y - C0) * escala) for x, y in medio]
    tris = []
    for i in range(k):
        j = (i + 1) % k
        tris.append(((0, i), (0, j), (1, i)))           # base en el borde exterior, punta hacia adentro
        tris.append(((1, i), (0, j), (1, j)))           # base en el borde interior, punta hacia afuera
    return afuera, adentro, tris


def ajustar_aro(cfg, ref):
    """Cantidad de dientes y fase que mejor calzan con la referencia: los que dejan cada triángulo del
    aro con el tono más parejo (menor varianza de luminancia dentro de cada uno)."""
    if cfg["sub"] != 1:
        return cfg
    lum = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB)[..., 0].astype(float)
    dentro = DIST < R - 5
    mejor = None
    for n in range(cfg["lados"] - 2, cfg["lados"] + 3):
        for fase in np.arange(0, 360 / n, 360 / n / 24):
            c = dict(cfg, lados=n, fase=fase)
            afuera, adentro, tris = aro(c)
            pts = (np.array(afuera), np.array(adentro))
            costo = 0.0
            for t in tris:
                q = np.array([pts[l][i] for l, i in t])
                x0, y0 = np.floor(q.min(0)).astype(int)
                x1, y1 = np.ceil(q.max(0)).astype(int) + 1
                m = np.zeros((y1 - y0, x1 - x0), np.uint8)
                cv2.fillPoly(m, [np.round((q - (x0, y0)) * 4).astype(np.int32)], 1, shift=2)
                v = lum[y0:y1, x0:x1][(m > 0) & dentro[y0:y1, x0:x1]]
                costo += v.var() * len(v) if len(v) > 1 else 0
            if mejor is None or costo < mejor[0]:
                mejor = (costo, n, fase)
    return dict(cfg, lados=mejor[1], fase=float(mejor[2]))


# ---------- triangulación ----------
class Puntos:
    def __init__(self):
        self.xy, self.idx = [], {}

    def add(self, p):
        k = (round(p[0] * 2), round(p[1] * 2))
        if k not in self.idx:
            self.idx[k] = len(self.xy)
            self.xy.append((float(p[0]), float(p[1])))
        return self.idx[k]


def densificar(p, paso):
    out = []
    for a, b in zip(p, np.roll(p, -1, 0)):
        n = max(1, int(np.hypot(*(b - a)) // paso))
        out += [a + (b - a) * t / n for t in range(n)]
    return out


def triangular(adentro, restricciones, semilla):
    pts = Puntos()
    for p in adentro:
        pts.add(p)
    segs = set()
    linea = np.zeros((600, 600), np.uint8)
    for poly in restricciones:
        lazo = [pts.add(q) for q in densificar(poly, PASO_BORDE)]
        lazo = [a for a, b in zip(lazo, lazo[1:] + lazo[:1]) if a != b]
        segs |= {(min(a, b), max(a, b)) for a, b in zip(lazo, lazo[1:] + lazo[:1])}
        cv2.polylines(linea, [np.round(poly).astype(np.int32)], True, 255, 1)
    lejos = cv2.distanceTransform(255 - linea, cv2.DIST_L2, 5)
    contorno_in = np.array(adentro, np.float32)
    rng = np.random.default_rng(semilla)
    # dos escalas: puntos más densos junto a los bordes, para no dejar abanicos de triángulos finos
    for lado, d0, d1 in ((LADO, 0.6 * LADO, 1e9), (LADO * 0.6, 0.55 * PASO_BORDE, 0.6 * LADO)):
        h = lado * math.sqrt(3) / 2
        for j in range(int(600 / h) + 1):
            for i in range(int(600 / lado) + 1):
                x = i * lado + (j % 2) * lado / 2 + rng.uniform(-0.2, 0.2) * lado
                y = j * h + rng.uniform(-0.2, 0.2) * h
                if 0 <= x < 600 and 0 <= y < 600 and d0 < lejos[int(y), int(x)] <= d1 \
                        and cv2.pointPolygonTest(contorno_in, (x, y), True) > max(d0, 0.5 * lado):
                    pts.add((x, y))
    for _ in range(40):                                   # Delaunay conforme: partir lo que falte
        tri = Delaunay(np.array(pts.xy))
        aristas = {(min(a, b), max(a, b)) for t in tri.simplices for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2]))}
        faltan = [s for s in segs if s not in aristas]
        if not faltan:
            break
        for a, b in faltan:
            segs.discard((a, b))
            m = pts.add(((pts.xy[a][0] + pts.xy[b][0]) / 2, (pts.xy[a][1] + pts.xy[b][1]) / 2))
            segs |= {(min(a, m), max(a, m)), (min(m, b), max(m, b))}
    return np.array(pts.xy), tri.simplices, len(faltan)


# ---------- color ----------
def colorear(tris_xy, regiones, ref, ref_region, silueta):
    """Mediana de los píxeles de la referencia dentro de cada triángulo y de su misma región: la
    mediana se queda con el tono de la faceta dominante en vez de mezclar dos facetas."""
    idx = np.full((600, 600), -1, np.int32)
    for t, p in enumerate(tris_xy):
        cv2.fillPoly(idx, [np.round(p * 4).astype(np.int32)], int(t), shift=2)
    cols = np.zeros((len(tris_xy), 3))
    ok = idx >= 0
    for exigir in (True, False):                          # primero solo la misma región; si no hay, cualquiera
        valido = ok & silueta & ((ref_region == regiones[np.maximum(idx, 0)]) if exigir else True)
        t_px, px = idx[valido], ref[valido]
        orden = np.argsort(t_px, kind="stable")
        t_px, px = t_px[orden], px[orden]
        cuenta = np.bincount(t_px, minlength=len(tris_xy))
        inicio = np.concatenate([[0], np.cumsum(cuenta)[:-1]])
        for t in np.where((cuenta >= (3 if exigir else 1)) & (cols.sum(1) == 0))[0]:
            cols[t] = np.median(px[inicio[t]:inicio[t] + cuenta[t]], 0)
    for t in np.where(cols.sum(1) == 0)[0]:              # triángulos de menos de un píxel
        cx, cy = tris_xy[t].mean(0).astype(int)
        cols[t] = ref[cy, cx]
    return cols


def paleta(cols, k):
    lab = cv2.cvtColor(cols.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(1)
    _, etiqueta, centros = cv2.kmeans(lab, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.2), 4,
                                      cv2.KMEANS_PP_CENTERS)
    bgr = cv2.cvtColor(centros.reshape(-1, 1, 3).clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).reshape(-1, 3)
    return etiqueta.ravel(), bgr


# ---------- moneda ----------
def moneda(den, cfg, semilla):
    ref = normalizar(cv2.imread(str(REFS / f"{den}.webp")))
    silueta = silueta_ref(ref)
    rin = cfg["aro"]
    # regiones de la referencia (para tomar los colores) y polígonos de la moneda
    ref_region = np.zeros((600, 600), np.uint8)
    ref_region[DIST >= rin] = 0
    zona = DIST < cfg["relieve"]
    restric = []
    if "centro" in cfg:
        rc, rf, xy = cfg["centro"], cfg["filete"], cfg["centro_xy"]
        d = np.hypot(XX - xy[0], YY - xy[1])
        claro = umbral(ref, d < cfg["relieve"])
        oscuro = umbral(ref, (d > rf + 3) & (DIST < rin - 4), oscuro=True)
        ref_region[DIST < rin] = 3
        ref_region[d < rf] = 4
        ref_region[d < rc] = 1
        ref_region[oscuro > 0] = 5
        ref_region[claro > 0] = 2
        relieve = contornos(claro, cfg.get("quitar", ()))
        franjas = contornos(oscuro, minimo=25, eps=1.0, estrellas=False)
        centro, filete = circulo(rc, 64, xy), circulo(rf, 64, xy)
        restric = [centro, filete] + relieve + franjas
        etiquetas = [(filete, 4), (centro, 1)]
        capas = [(franjas, 5), (relieve, 2)]
    else:
        claro = umbral(ref, zona, cfg.get("ajuste", 0))
        ref_region[DIST < rin] = 1
        ref_region[claro > 0] = 2
        relieve = contornos(claro, cfg.get("quitar", ()))
        restric = relieve
        etiquetas, capas = [], [(relieve, 2)]

    cfg = ajustar_aro(cfg, ref)
    print(f"  {den}: aro de {cfg['lados']} lados, fase {cfg['fase']:.2f}°")
    afuera, adentro, tris_aro = aro(cfg)
    P, T, faltan = triangular(adentro, restric, semilla)
    # región de cada triángulo interior: la del mapa de la moneda en su centroide
    mapa = np.zeros((2400, 2400), np.uint8)
    mapa[:] = 3 if "centro" in cfg else 1
    for poly, v in etiquetas:
        pintar([poly * 4], v, mapa)
    for polys, v in capas:
        pintar([p * 4 for p in polys], v, mapa)
    cen = P[T].mean(1)
    reg_in = mapa[np.clip((cen[:, 1] * 4).astype(int), 0, 2399), np.clip((cen[:, 0] * 4).astype(int), 0, 2399)]
    # malla completa: vértices del aro exterior + vértices interiores (el interior ya incluye el aro interior)
    k = len(afuera)
    V = np.vstack([np.array(afuera), P])
    T_aro = [[a + (0 if lado == 0 else k) for lado, a in tri] for tri in
             [[(l, i) for l, i in t] for t in tris_aro]]
    # en P, los primeros k puntos son 'adentro' en el mismo orden
    Tt = np.vstack([np.array(T_aro), T + k])
    reg = np.concatenate([np.zeros(len(T_aro), int), reg_in])
    u, w = V[Tt[:, 1]] - V[Tt[:, 0]], V[Tt[:, 2]] - V[Tt[:, 0]]
    areas = np.abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / 2
    Tt, reg = Tt[areas > 0.05], reg[areas > 0.05]
    # para muestrear, la moneda es nuestro polígono un poco reducido: la silueta detectada pierde dientes claros
    poligono = np.zeros((600, 600), np.uint8)
    cv2.fillPoly(poligono, [np.round(np.array(afuera) * 4).astype(np.int32)], 1, shift=2)
    cols = colorear(V[Tt], reg, ref, ref_region, cv2.erode(poligono, np.ones((7, 7), np.uint8)) > 0)
    etq, pal = paleta(cols, PALETA)
    return ref, silueta, V, Tt, reg, etq, pal, faltan, ref_region


def angulos_minimos(V, T):
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    def ang(p, q, r):
        u, v = q - p, r - p
        return np.degrees(np.arccos(np.clip((u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-9), -1, 1)))
    return np.minimum(np.minimum(ang(a, b, c), ang(b, c, a)), ang(c, a, b))


def rasterizar(V, T, colores):
    img = np.full((1200, 1200, 3), 255, np.uint8)
    for t, col in zip(T, colores):
        p = np.round(V[t] * 2 * 4).astype(np.int32)
        cv2.fillPoly(img, [p], tuple(int(c) for c in col), lineType=cv2.LINE_AA, shift=2)
    return cv2.resize(img, (600, 600), interpolation=cv2.INTER_AREA)


def main(control=None):
    datos, filas = {}, []
    print(f"{'moneda':7}{'vértices':>9}{'triáng.':>8}{'cruces':>7}{'áng.<15°':>9}{'SSIM':>7}{'IoU sil.':>9}{'IoU rel.':>9}{'dE00':>7}")
    for s, (den, cfg) in enumerate(MONEDAS.items()):
        ref, silueta, V, T, reg, etq, pal, faltan, ref_region = moneda(den, cfg, 7 + s)
        render = rasterizar(V, T, pal[etq])
        # métricas sobre el cuadro de la moneda
        nuestra = np.zeros((600, 600), np.uint8)
        for t in T:
            cv2.fillPoly(nuestra, [np.round(V[t] * 4).astype(np.int32)], 1, shift=2)
        iou_sil = (nuestra.astype(bool) & silueta).sum() / (nuestra.astype(bool) | silueta).sum()
        rel = np.zeros((600, 600), np.uint8)
        for t in T[reg == 2]:
            cv2.fillPoly(rel, [np.round(V[t] * 4).astype(np.int32)], 1, shift=2)
        rel_ref = ref_region == 2
        iou_rel = (rel.astype(bool) & rel_ref).sum() / (rel.astype(bool) | rel_ref).sum()
        dentro = nuestra.astype(bool) & silueta
        lab_a, lab_b = rgb2lab(render[..., ::-1]), rgb2lab(ref[..., ::-1])
        de = deltaE_ciede2000(lab_a, lab_b)[dentro].mean()
        ssim = structural_similarity(cv2.cvtColor(render, cv2.COLOR_BGR2GRAY), cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), data_range=255)
        malos = (angulos_minimos(V, T) < 15).mean()
        print(f"{den:7}{len(V):>9}{len(T):>8}{faltan:>7}{malos:>9.1%}{ssim:>7.3f}{iou_sil:>9.3f}{iou_rel:>9.3f}{de:>7.2f}")
        datos[den] = {
            "v": [round(float(c), 1) for c in V.ravel()],
            "t": [int(i) for i in T.ravel()],
            "r": [int(r) for r in reg],
            "c": [int(e) for e in etq],
            "p": ["#%02x%02x%02x" % tuple(int(v) for v in c[::-1]) for c in pal],
        }
        if control:
            filas.append(np.hstack([ref, render]))
    if control:
        cv2.imwrite(str(Path(control) / "comparacion.png"), np.vstack(filas))
    DESTINO.write_text("// Generado por herramientas/generar_monedas.py: no editar a mano.\n"
                       f"// Regiones: {', '.join(f'{i} = {n}' for i, n in enumerate(REGIONES))}\n"
                       "const MALLAS = " + json.dumps(datos, separators=(",", ":")) + ";\n", encoding="utf-8")
    print("Listo:", DESTINO, DESTINO.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
