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


# Logo: la casita de Splitwise (pentágono partido en caras) con una C blanca que se sale por abajo, como su S
r, grosor = 18, 11
cx, cy = 27, 80
a0, a1 = math.radians(45), math.radians(315)                  # la C abre hacia la derecha
arco = (f"M {cx + r * math.cos(a0):.1f} {cy - r * math.sin(a0):.1f} "
        f"A {r} {r} 0 1 0 {cx + r * math.cos(a1):.1f} {cy - r * math.sin(a1):.1f}")
logo = f"""<defs><clipPath id="casa"><polygon points="50,4 94,28 94,98 6,98 6,28"/></clipPath></defs>
<polygon points="6,28 50,4 94,28 50,52" fill="#a8e6d6"/>
<polygon points="6,28 50,52 6,76" fill="#1cc29f"/>
<polygon points="50,52 94,28 94,76" fill="#5b6168"/>
<polygon points="6,76 50,52 94,76 94,98 6,98" fill="#373b3f"/>
<path d="{arco}" fill="none" stroke="#fff" stroke-width="{grosor}" clip-path="url(#casa)"/>"""
(DESTINO / "logo.svg").write_text(svg(100, 102, logo, 'role="img" aria-label="CoinCounter"'), encoding="utf-8")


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
