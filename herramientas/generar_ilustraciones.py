"""Genera los gráficos estáticos de la web: logo, patrones poligonales, ilustraciones de los pasos y montañas del pie.

La moneda animada del hero no está aquí: la dibuja webapp/static/app.js.
Uso: python herramientas/generar_ilustraciones.py   (necesita numpy y scipy)
"""
import math
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay

DESTINO = Path(__file__).resolve().parents[1] / "webapp" / "static" / "img"
rng = np.random.default_rng(7)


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


# Pie de página: cordillera de figuras de dos caras (izquierda iluminada, derecha en sombra) que comparten
# el vértice superior y una arista vertical. Cada figura se solapa con la siguiente, así la base no deja huecos.
PARES = {"grafito": ("#505A61", "#30373B"), "turquesa": ("#18BD9B", "#087E6B"), "cobre": ("#F09A64", "#B45C32"),
         "menta": ("#A8E5D8", "#20B99D"), "dorado": ("#F2CF68", "#D3A127"), "esmeralda": ("#117D6C", "#094D43"),
         "plata": ("#D9DFE3", "#9EA8B1")}
ORDEN = ["grafito", "cobre", "turquesa", "plata", "dorado", "esmeralda", "menta", "cobre", "grafito", "dorado",
         "turquesa", "plata", "esmeralda", "cobre", "menta", "dorado", "grafito", "turquesa"]
W, H = 2400, 240
figuras, x, k = [], -120.0, 0
while x < W:
    h = rng.uniform(95, H - 14)                          # alturas variadas; la cima nunca toca el borde
    w = h * rng.uniform(1.3, 2.1)                        # ni muy anchas ni planas
    px = x + w * rng.uniform(0.38, 0.62)
    figuras.append((h, x, px, x + w, PARES[ORDEN[k % len(ORDEN)]]))
    x += w * rng.uniform(0.45, 0.68)                    # avanzar menos que el ancho: siempre hay solape
    k += 1
assert figuras[0][1] < 0 and figuras[-1][3] > W and all(b[1] < a[3] for a, b in zip(figuras, figuras[1:]))
mont = []
for h, x0, px, x1, (luz, sombra) in sorted(figuras, key=lambda f: -f[0]):   # las altas atrás, las bajas delante
    cima = f"{px:.1f},{H - h:.1f}"
    mont.append(f'<polygon points="{x0:.1f},{H} {cima} {px:.1f},{H}" fill="{luz}"/>')
    mont.append(f'<polygon points="{cima} {x1:.1f},{H} {px:.1f},{H}" fill="{sombra}"/>')
(DESTINO / "montanas.svg").write_text(svg(W, H, "\n".join(mont), 'preserveAspectRatio="xMidYMax slice" aria-hidden="true"'), encoding="utf-8")
print("Listo:", sorted(p.name for p in DESTINO.iterdir()))


# Ilustraciones de los cuatro pasos de "Cómo funciona": colores planos, polígonos simples, 200 × 130
METAL = {"cobre": ("#F09A64", "#B45C32"), "dorado": ("#F2CF68", "#D3A127"), "plata": ("#D9DFE3", "#9EA8B1")}
LEYENDA = {"cobre": "#d9824f", "dorado": "#e0b43c", "plata": "#c5cdd3"}


def pts(lista):
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in lista)


def pol(lista, color, extra=""):
    return f'<polygon points="{pts(lista)}" fill="{color}"{extra}/>'


def moneda_simple(cx, cy, r, metal, sy=1.0):
    """Dodecágono de dos anillos de triángulos con dos tonos alternados; sy < 1 la inclina en perspectiva."""
    claro, oscuro = METAL[metal]
    p = lambda rr, a: (cx + rr * math.cos(a), cy + sy * rr * math.sin(a))
    fuera = [p(r, math.radians(15 + 30 * i)) for i in range(12)]
    dentro = [p(r * 0.68, math.radians(30 * i)) for i in range(12)]
    out = []
    for i in range(12):
        j = (i + 1) % 12
        out.append(pol([fuera[i], fuera[j], dentro[j]], claro if i % 2 else oscuro))
        out.append(pol([fuera[i], dentro[j], dentro[i]], oscuro if i % 2 else claro))
        out.append(pol([(cx, cy), dentro[i], dentro[j]], claro if (i // 3) % 2 else oscuro))
    return "".join(out)


def hoja(y0=34, y1=104):
    """Hoja blanca vista en perspectiva, con su canto."""
    return (pol([(18, y1), (182, y1), (160, y0), (40, y0)], "#ffffff")
            + pol([(18, y1), (182, y1), (182, y1 + 5), (18, y1 + 5)], "#c9d1d6"))


MONEDAS_HOJA = [(62, 56, 13, "cobre"), (100, 50, 11, "dorado"), (136, 58, 14, "dorado"), (78, 84, 12, "plata"), (124, 86, 15, "plata")]
pasos = {
    # 1. monedas separadas sobre la hoja
    "paso-1": hoja() + "".join(moneda_simple(x, y, r, m, 0.62) for x, y, r, m in MONEDAS_HOJA),
    # 2. celular paralelo a la hoja (vista de costado): campo de visión entre los dos
    "paso-2": (pol([(56, 34), (144, 34), (176, 112), (24, 112)], "#3f6f68")
               + pol([(16, 112), (184, 112), (184, 118), (16, 118)], "#ffffff")
               + "".join(pol([(x - 8, 112), (x + 8, 112), (x + 7, 109), (x - 7, 109)], METAL[m][1]) for x, m in ((48, "cobre"), (86, "dorado"), (120, "plata"), (152, "dorado")))
               + pol([(52, 24), (148, 24), (148, 32), (52, 32)], "#d9dfe3")
               + pol([(52, 32), (148, 32), (148, 35), (52, 35)], "#9ea8b1")
               + pol([(96, 35), (104, 35), (102, 38), (98, 38)], "#30373b")),
    # 3. luz pareja desde arriba: panel claro y haz uniforme, sin sombras bajo las monedas
    "paso-3": (pol([(62, 10), (138, 10), (182, 104), (18, 104)], "#7d7454")
               + pol([(58, 4), (142, 4), (142, 12), (58, 12)], "#F2CF68")
               + hoja(48, 104) + "".join(moneda_simple(x, y + 18, r * 0.9, m, 0.62) for x, y, r, m in MONEDAS_HOJA[:3])),
    # 4. foto analizada: cada moneda con su marca del color de su denominación
    "paso-4": (pol([(30, 12), (170, 12), (170, 118), (30, 118)], "#ffffff")
               + pol([(30, 12), (170, 12), (170, 20), (30, 20)], "#9ea8b1")
               + "".join(moneda_simple(x, y, r, m) + f'<rect x="{x - r - 4}" y="{y - r - 4}" width="{2 * r + 8}" height="{2 * r + 8}" '
                         f'fill="none" stroke="{LEYENDA[m]}" stroke-width="3"/>'
                         for x, y, r, m in ((62, 50, 13, "cobre"), (110, 46, 11, "dorado"), (78, 92, 12, "plata"), (138, 88, 15, "dorado")))),
}
for nombre, cuerpo in pasos.items():
    (DESTINO / f"{nombre}.svg").write_text(svg(200, 130, cuerpo, 'aria-hidden="true"'), encoding="utf-8")
print("Pasos:", list(pasos))
