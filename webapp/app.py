"""Servidor de la web app: página estática + POST /api/analizar.

Local:  uvicorn app:app --reload   (desde webapp/)
"""
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from motor import Motor

WEB = Path(__file__).resolve().parent
LIMITE_MB = 15
LIMITE_BYTES = LIMITE_MB * 1024 * 1024       # el navegador ya comprime antes de subir; esto es el tope del servidor

app = FastAPI(title="CoinCounter", docs_url=None, redoc_url=None)
motor = Motor(WEB / "modelos")                # se carga una sola vez al arrancar
app.mount("/static", StaticFiles(directory=WEB / "static"), name="static")


@app.get("/", include_in_schema=False)
def pagina():
    return FileResponse(WEB / "static" / "index.html")


@app.get("/api/salud")
def salud():
    return {"ok": True}


@app.post("/api/analizar")
def analizar(foto: UploadFile = File(...)):
    datos = foto.file.read(LIMITE_BYTES + 1)
    if len(datos) > LIMITE_BYTES:
        raise HTTPException(413, f"La foto pesa más de {LIMITE_MB} MB.")
    img = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR) if datos else None
    if img is None:
        raise HTTPException(400, "No se pudo leer la imagen. Usa una foto JPG, PNG o WebP.")
    if min(img.shape[:2]) < 240:
        raise HTTPException(400, "La foto es demasiado pequeña (mínimo 320 × 240 píxeles).")
    try:
        return motor.analizar(img)
    except Exception as e:                    # el usuario ve un mensaje legible; el detalle queda en el log
        print("Error al analizar:", repr(e), flush=True)
        raise HTTPException(500, "Hubo un problema al analizar la foto. Inténtalo de nuevo.")
