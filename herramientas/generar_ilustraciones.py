"""Genera las ilustraciones low-poly de la web (monedas del hero, favicon y montañas del pie).

Uso: python herramientas/generar_ilustraciones.py   (necesita numpy y scipy)
"""
import colorsys
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay

DESTINO = Path(__file__).resolve().parents[1] / "webapp" / "static" / "img"
rng = np.random.default_rng(7)


def hex2rgb(h):
    return [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]


def tono(h, dl):
    r, g, b = hex2rgb(h)
    hh, l, s = colorsys.rgb_to_hls(r, g, b)
    r, g, b = colorsys.hls_to_rgb(hh, min(1, max(0, l + dl)), s)
    return "#%02x%02x%02x" % tuple(round(v * 255) for v in (r, g, b))


def moneda(cx, cy, R, colores, anillo=None, anillos=6, sectores=14):
    """Disco triangulado. colores: color del centro; anillo: (radio relativo, color) para la bimetálica."""
    pts = [(0.0, 0.0)]
    for i in range(1, anillos + 1):
        rr = i / anillos
        n = max(6, round(sectores * rr * 1.6))
        fase = rng.uniform(0, 2 * np.pi)
        for k in range(n):
            a = fase + 2 * np.pi * k / n
            j = 0 if i == anillos else rng.uniform(-0.035, 0.035)
            pts.append(((rr + j) * np.cos(a), (rr + j) * np.sin(a)))
    pts = np.array(pts)
    tri = Delaunay(pts)
    out = []
    for s in tri.simplices:
        c = pts[s].mean(0)
        rr = np.hypot(*c)
        base = anillo[1] if anillo and rr > anillo[0] else colores
        luz = -0.5 * (c[0] + c[1]) * 0.18 + rng.uniform(-0.05, 0.05)    # luz desde arriba a la izquierda
        if rr > 0.86:
            luz -= 0.07                                                  # canto un poco más oscuro
        p = " ".join(f"{cx + R * x:.1f},{cy + R * y:.1f}" for x, y in pts[s])
        col = tono(base, luz)
        out.append(f'<polygon points="{p}" fill="{col}" stroke="{col}" stroke-width="0.6"/>')
    return "\n".join(out)


COBRE, ORO, PLATA = "#b4643c", "#d4a637", "#bfc4ca"


def svg(w, h, cuerpo, extra=""):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" {extra}>\n{cuerpo}\n</svg>\n'


# Hero: tres monedas encimadas (5c, 25c y 1 real) con sombra
sombra = '<ellipse cx="300" cy="545" rx="230" ry="26" fill="#373b3f" opacity="0.10"/>'
hero = "\n".join([sombra,
                  moneda(185, 330, 150, COBRE),
                  moneda(420, 250, 165, ORO),
                  moneda(300, 400, 135, PLATA, anillo=(0.66, ORO))])
(DESTINO / "monedas.svg").write_text(svg(600, 580, hero, 'role="img" aria-label="Monedas de 5 centavos, 25 centavos y 1 real"'), encoding="utf-8")

# Favicon / logo: la moneda bimetálica de 1 real
(DESTINO / "logo.svg").write_text(svg(100, 100, moneda(50, 50, 48, PLATA, anillo=(0.66, ORO), anillos=4, sectores=10)), encoding="utf-8")

# Pie de página: montañas de triángulos, cada una con cara iluminada y cara en sombra
colores = ["#373b3f", "#1cc29f", "#b4643c", "#5b6168", "#d4a637", "#0b6e5a", "#bfc4ca", "#1cc29f", "#373b3f", "#b4643c"]
mont = []
x = -80
for i, col in enumerate(colores * 2):
    w = rng.uniform(220, 360)
    h = rng.uniform(90, 175)
    px = x + w * rng.uniform(0.4, 0.6)
    mont.append(f'<polygon points="{x:.0f},200 {px:.0f},{200 - h:.0f} {px:.0f},200" fill="{tono(col, 0.07)}"/>')
    mont.append(f'<polygon points="{px:.0f},{200 - h:.0f} {x + w:.0f},200 {px:.0f},200" fill="{tono(col, -0.06)}"/>')
    x += w * rng.uniform(0.45, 0.7)
    if x > 1700:
        break
(DESTINO / "montanas.svg").write_text(svg(1600, 200, "\n".join(mont), 'preserveAspectRatio="xMidYMax slice" aria-hidden="true"'), encoding="utf-8")
print("Listo:", [p.name for p in DESTINO.iterdir()])
