"""Entrenamiento de YOLO11n (mismo bloque de configuración que el notebook).
Uso: python -I train_yolo.py <ruta monedas.yaml> <carpeta runs> <nombre> <fraction>"""
import sys, time, json, os, shutil
from ultralytics import YOLO

yaml_path, runs_dir, nombre, fraction = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])

CONFIG_YOLO = dict(
    epochs=20, imgsz=640, batch=16, device="cpu", workers=4, seed=0, deterministic=True,
    patience=6,            # parada temprana si mAP de validación no mejora en 6 épocas
    optimizer="auto",      # AdamW con lr automático para entrenamientos cortos
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,   # aumento de color (solo entrenamiento)
    fliplr=0.5, flipud=0.5,              # la foto es cenital: ambos volteos son válidos
    scale=0.2, translate=0.1,            # escala moderada: la distancia cámara-mesa es fija
    degrees=0.0, mosaic=1.0, close_mosaic=5,
)

t0 = time.time()
modelo = YOLO(os.path.join(os.path.dirname(os.path.abspath(runs_dir)), "pesos", "yolo11n.pt"))
modelo.train(data=yaml_path, project=runs_dir, name=nombre, exist_ok=True, fraction=fraction,
             plots=True, verbose=True, **CONFIG_YOLO)
seg = time.time() - t0
info = dict(nombre=nombre, fraction=fraction, segundos_entrenamiento=round(seg, 1), config=CONFIG_YOLO)
with open(os.path.join(runs_dir, nombre, "tiempo_entrenamiento.json"), "w") as fh:
    json.dump(info, fh, indent=2)
print("ENTRENAMIENTO TERMINADO en", round(seg / 60, 1), "min")
