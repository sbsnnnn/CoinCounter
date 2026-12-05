"""Saca de las monedas de referencia el relieve claro (número, texto, estrellas, bandas, franjas) como
polígonos de lados rectos y los tonos de cada zona, y los escribe en webapp/static/relieves.js.

La moneda del hero (app.js) rellena esos polígonos con su malla de triángulos claros.
Uso: python herramientas/extraer_relieves.py [carpeta_para_imagenes_de_control]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
REFS = RAIZ / "herramientas" / "referencias_monedas"
DESTINO = RAIZ / "webapp" / "static" / "relieves.js"
C0, R = 300, 292   # la moneda se lleva a un lienzo de 600 × 600 con radio exterior 292

# Por moneda: zonas (radios en el lienzo de 600) de donde sacar el relieve y los tonos; escala para llenar
# el campo de la web, que tiene el borde más delgado que la referencia; ajuste del umbral; y puntos de
# piezas sueltas (facetas claras del fondo) que no son relieve
ZONAS = {
    "5c": {"relieve": (0, 250), "escala": 1.09, "ajuste": -10, "quitar": [(111, 176), (386, 110)]},
    "10c": {"relieve": (0, 250), "escala": 1.09, "quitar": [(65, 267)]},
    "25c": {"relieve": (0, 250), "escala": 1.055},
    "50c": {"relieve": (0, 250), "escala": 1.055},
    "1R": {"relieve": (0, 194), "aro_franjas": (206, 246)},   # del aro de 1 real solo se toman los tonos
}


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


def anillo(r0, r1):
    yy, xx = np.mgrid[:600, :600]
    d = np.hypot(xx - C0, yy - C0)
    return (d >= r0) & (d < r1)


def claro(img, zona, ajuste=0):
    """Máscara de lo claro dentro de la zona: umbral de Otsu sobre la luminancia suavizada."""
    lum = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0], (0, 0), 1.1)
    t, _ = cv2.threshold(lum[zona].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = ((lum > t + ajuste) & zona).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def estrella(cx, cy, r, interior=0.45):
    a = np.pi * np.arange(10) / 5 - np.pi / 2
    rr = np.where(np.arange(10) % 2, r * interior, r)
    return np.stack([cx + rr * np.cos(a), cy + rr * np.sin(a)], 1)


def es_estrella(c):
    """Pieza sobre el texto, cóncava como una estrella y con el área de una estrella para su radio."""
    (_, cy), r = cv2.minEnclosingCircle(c)
    area = cv2.contourArea(c)
    return cy < 340 and 1.2 < area / r ** 2 < 1.8 and 0.55 < area / cv2.contourArea(cv2.convexHull(c)) < 0.72


def a_ruta(m, escala=1.0, quitar=(), minimo=180, eps=1.4):
    """Contornos (con huecos) simplificados a polígonos de lados rectos; se rellena con evenodd.
    Las estrellas se redibujan regulares, porque el umbral las deja deformes."""
    cs, h = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    padre = h[0][:, 3]
    fuera = {i for i, c in enumerate(cs) if cv2.contourArea(c) < minimo
             or any(cv2.pointPolygonTest(c, (float(x), float(y)), True) > -4 for x, y in quitar)}
    partes = []
    for i, c in enumerate(cs):
        if i in fuera or padre[i] in fuera:
            continue
        if padre[i] == -1 and es_estrella(c):
            (cx, cy), r = cv2.minEnclosingCircle(c)
            p = estrella(cx, cy, r)
        else:
            p = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        p = C0 + (np.asarray(p, float) - C0) * escala
        partes.append("M" + " ".join(f"{x:.0f} {y:.0f}" for x, y in p) + "Z")
    return "".join(partes)


def tonos(img, zona, n=4, contraste=1.4):
    """n tonos representativos de la zona: la mediana de cada tramo de luminancia, separados entre sí
    un poco más que en la referencia para que el titilar de la malla se note."""
    px = img[zona].astype(float)
    orden = np.argsort(px.sum(1))
    tramos = np.array_split(px[orden][len(px) // 10: -len(px) // 10], n)
    t = np.array([np.median(t, 0) for t in tramos])
    t = np.clip(t.mean(0) + (t - t.mean(0)) * contraste, 0, 255)
    return ["#%02x%02x%02x" % tuple(int(v) for v in c[::-1]) for c in t]


def main(control=None):
    datos = {}
    for den, zonas in ZONAS.items():
        img = normalizar(cv2.imread(str(REFS / f"{den}.webp")))
        d, vista = {}, np.zeros((600, 600), np.uint8)
        zonas = dict(zonas)
        ajuste, escala, quitar = zonas.pop("ajuste", 0), zonas.pop("escala", 1.0), zonas.pop("quitar", ())
        for nombre, (r0, r1) in zonas.items():
            z = anillo(r0, r1)
            m = claro(img, z, ajuste)
            if nombre == "relieve":
                d[nombre] = a_ruta(m, escala, quitar)
            claros, oscuros = z & (m > 0), z & (m == 0)
            d[f"tonos_{nombre}"] = tonos(img, claros)
            d[f"tonos_fondo_{nombre}"] = tonos(img, oscuros)
            vista |= m
        d["tonos_aro"] = tonos(img, anillo(258, 280), 6)
        datos[den] = d
        if control:
            cv2.imwrite(str(Path(control) / f"control_{den}.png"), np.hstack([img, cv2.cvtColor(vista, cv2.COLOR_GRAY2BGR)]))
    DESTINO.write_text("// Generado por herramientas/extraer_relieves.py: no editar a mano.\nconst RELIEVES = "
                       + json.dumps(datos, indent=1) + ";\n", encoding="utf-8")
    print("Listo:", DESTINO, DESTINO.stat().st_size, "bytes")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
