"""Genera los gráficos estáticos de la web: logo, patrones poligonales de fondo y montañas del pie.

La moneda animada del hero no está aquí: la dibuja webapp/static/app.js.
Uso: python herramientas/generar_ilustraciones.py   (necesita numpy y scipy)
"""
import colorsys
import math
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay

DESTINO = Path(__file__).resolve().parents[1] / "webapp" / "static" / "img"
rng = np.random.default_rng(7)


def tono(h, dl):
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
    hh, l, s = colorsys.rgb_to_hls(r, g, b)
    r, g, b = colorsys.hls_to_rgb(hh, min(1, max(0, l + dl)), s)
    return "#%02x%02x%02x" % tuple(round(v * 255) for v in (r, g, b))


def svg(w, h, cuerpo, extra=""):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" {extra}>\n{cuerpo}\n</svg>\n'


def patron(nombre, colores, w=240, h=208, nx=6, ny=5):
    """Mosaico de triángulos irregulares que se repite sin costuras: los puntos y los colores son periódicos."""
    base = np.array([((i + 0.5 * (j % 2)) * w / nx, j * h / ny) for j in range(ny) for i in range(nx)])
    base += rng.uniform(-0.22, 0.22, base.shape) * (w / nx, h / ny)
    pts = np.vstack([base + (dx * w, dy * h) for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    tri = Delaunay(pts)
    color_de = {}
    out = []
    for s in tri.simplices:
        c = pts[s].mean(0)
        if not (-0.35 * w < c[0] < 1.35 * w and -0.35 * h < c[1] < 1.35 * h):
            continue
        clave = (round(c[0] % w, 1), round(c[1] % h, 1))      # el mismo triángulo en otra copia lleva el mismo color
        if clave not in color_de:
            color_de[clave] = colores[rng.integers(len(colores))]
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts[s])
        out.append(f'<polygon points="{p}" fill="{color_de[clave]}" stroke="{color_de[clave]}" stroke-width="0.5"/>')
    (DESTINO / f"{nombre}.svg").write_text(svg(w, h, "\n".join(out)), encoding="utf-8")


patron("patron-claro", ["#f3f4f4", "#f6f7f7", "#f8f9f9", "#fbfbfb", "#f0f2f2", "#fdfdfd"])
patron("patron-oscuro", ["#373b3f", "#3a3e42", "#34383c", "#3d4145", "#393d41", "#32363a"])
patron("patron-menta", ["#08806a", "#0a856e", "#077a65", "#0b8a72", "#097d68", "#06765f"])


# Logo: cubo isométrico con malla de triángulos; C en la cara izquierda y pila de monedas en la derecha,
# cada una dibujada en coordenadas de su cara (0..100) y llevada a la cara con una matriz afín
CARAS = {  # origen, eje u, eje v (en unidades del SVG de 100 × 100) y tonos de la malla
    "sup": ((50, 6), (38, 22), (-38, 22), ["#a8ecd8", "#b9f1e1", "#9fe5d0", "#c4f4e6"]),
    "izq": ((12, 28), (38, 22), (0, 44), ["#17a582", "#1bae8a", "#139577", "#1fb790"]),
    "der": ((50, 50), (38, -22), (0, 44), ["#3a3f44", "#43484d", "#34393e", "#4b5055"]),
}


def cara(nombre, n=4):
    (ox, oy), (ux, uy), (vx, vy), tonos = CARAS[nombre]
    a = lambda u, v: f"{ox + ux * u + vx * v:.2f},{oy + uy * u + vy * v:.2f}"
    out = []
    for i in range(n):
        for k in range(n):
            u0, u1, v0, v1 = i / n, (i + 1) / n, k / n, (k + 1) / n
            for tri in ((a(u0, v0), a(u1, v0), a(u1, v1)), (a(u0, v0), a(u1, v1), a(u0, v1))):
                col = tonos[rng.integers(len(tonos))]
                out.append(f'<polygon points="{" ".join(tri)}" fill="{col}" stroke="{col}" stroke-width="0.3"/>')
    return "\n".join(out)


def matriz(nombre):
    (ox, oy), (ux, uy), (vx, vy), _ = CARAS[nombre]
    return f"matrix({ux / 100} {uy / 100} {vx / 100} {vy / 100} {ox} {oy})"


r, a0, a1 = 27, math.radians(48), math.radians(312)
letra_c = (f'<path d="M {50 + r * math.cos(a0):.1f} {50 - r * math.sin(a0):.1f} A {r} {r} 0 1 0 '
           f'{50 + r * math.cos(a1):.1f} {50 - r * math.sin(a1):.1f}" fill="none" stroke="#fff" stroke-width="15" stroke-linecap="butt"/>')
pila = "".join(  # tres monedas apiladas vistas de canto: cuerpo blanco y una línea oscura entre cada una
    f'<path d="M 24 {y} v 12 a 26 8 0 0 0 52 0 v -12" fill="#fff"/>'
    f'<path d="M 24 {y + 12} a 26 8 0 0 0 52 0" fill="none" stroke="#3a3f44" stroke-width="3"/>'
    for y in (64, 50, 36)) + '<ellipse cx="50" cy="36" rx="26" ry="8" fill="#fff"/>'
logo = "\n".join([cara("sup"), cara("izq"), cara("der"),
                  f'<g transform="{matriz("izq")}">{letra_c}</g>',
                  f'<g transform="{matriz("der")}">{pila}</g>'])
(DESTINO / "logo.svg").write_text(svg(100, 100, logo, 'role="img" aria-label="CoinCounter"'), encoding="utf-8")


# Pie de página: montañas anchas y bajas; cada una con cara iluminada y cara en sombra, como Splitwise
colores = ["#4a4f55", "#1cc29f", "#b4643c", "#373b3f", "#d4a637", "#0b6e5a", "#bfc4ca", "#e07a4f", "#5b6168", "#1cc29f",
           "#8a6d1f", "#373b3f"]
mont, x = [], -150
for col in colores * 3:
    w, h = rng.uniform(430, 680), rng.uniform(105, 190)
    px = x + w * rng.uniform(0.38, 0.55)
    mont.append(f'<polygon points="{x:.0f},200 {px:.0f},{200 - h:.0f} {px:.0f},200" fill="{tono(col, 0.06)}"/>')
    mont.append(f'<polygon points="{px:.0f},{200 - h:.0f} {x + w:.0f},200 {px:.0f},200" fill="{tono(col, -0.07)}"/>')
    x += w * rng.uniform(0.42, 0.6)
    if x > 1750:
        break
(DESTINO / "montanas.svg").write_text(svg(1600, 200, "\n".join(mont), 'preserveAspectRatio="xMidYMax slice" aria-hidden="true"'), encoding="utf-8")
print("Listo:", sorted(p.name for p in DESTINO.iterdir()))
