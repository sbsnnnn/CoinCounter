"""Piloto: corre los dos métodos sobre una carpeta de fotos propias y dice cuántas acierta.

Nombra cada foto con el monto real en centavos al inicio, como el dataset: 175_01.jpg, 230_mesa.jpg…
Uso:  python herramientas/probar_fotos.py fotos_propias/piloto
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "webapp"))
from motor import Motor  # noqa: E402

carpeta = Path(sys.argv[1] if len(sys.argv) > 1 else "fotos_propias/piloto")
fotos = sorted(p for p in carpeta.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
if not fotos:
    sys.exit(f"No hay fotos en {carpeta}")

motor = Motor(Path(__file__).resolve().parents[1] / "webapp" / "modelos")
reales = lambda c: f"R$ {c / 100:.2f}".replace(".", ",")
aciertos = {"yolo": 0, "clasico": 0}
con_monto = 0
print(f"{'foto':<28}{'real':>10}{'YOLO':>10}{'clásico':>10}")
for p in fotos:
    img = cv2.imread(str(p))
    if img is None:
        print(f"{p.name:<28}  no se pudo leer (¿HEIC?)")
        continue
    r = motor.analizar(img)["metodos"]
    prefijo = p.stem.split("_")[0]
    real = int(prefijo) if prefijo.isdigit() else None
    fila = f"{p.name:<28}{reales(real) if real is not None else '?':>10}"
    for m in ("yolo", "clasico"):
        t = r[m]["total_centavos"]
        ok = real is not None and t == real
        aciertos[m] += ok
        fila += f"{reales(t) + (' ✓' if ok else '  '):>10}"
    con_monto += real is not None
    print(fila)

if con_monto:
    print(f"\nMonto exacto en {con_monto} fotos: YOLO {100 * aciertos['yolo'] / con_monto:.0f} %, "
          f"clásico {100 * aciertos['clasico'] / con_monto:.0f} %  (criterio del plan: ≥ 80 % en alguno)")
