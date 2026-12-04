"""Exporta el YOLO entrenado a ONNX para la web app (sin PyTorch en producción).

Uso: python herramientas/exportar_onnx.py
"""
import shutil
from pathlib import Path

from ultralytics import YOLO

BASE = Path(__file__).resolve().parents[1]
onnx = YOLO(BASE / "pesos" / "yolo11n_monedas_best.pt").export(format="onnx", imgsz=(480, 640), simplify=True)  # 480×640 = el tamaño que usa Ultralytics con fotos 4:3; nms=None: NMS en motor.py
shutil.move(onnx, BASE / "webapp" / "modelos" / "yolo_monedas.onnx")
shutil.copy(BASE / "pesos" / "clasico_svm.joblib", BASE / "webapp" / "modelos" / "clasico_svm.joblib")
print("Listo: webapp/modelos/")
