"""Pruebas del motor y de la API. Fotos de prueba del dataset Brazilian Coins (CC BY-NC-SA 4.0);
el monto real en centavos va al inicio del nombre del archivo, como en el dataset."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB))
from app import LIMITE_BYTES, app  # noqa: E402
from motor import Motor, preparar  # noqa: E402

FOTOS = sorted((WEB / "tests" / "fotos").glob("*.jpg"))
motor = Motor(WEB / "modelos")
cliente = TestClient(app)


@pytest.mark.parametrize("ruta", FOTOS, ids=lambda p: p.stem)
def test_monto_exacto_en_fotos_del_dataset(ruta):
    real = int(ruta.stem.split("_")[0])
    r = motor.analizar(cv2.imread(str(ruta)))["metodos"]
    assert r["yolo"]["total_centavos"] == real
    assert r["clasico"]["total_centavos"] == real
    assert r["yolo"]["cantidad"] == sum(r["yolo"]["por_denominacion"].values())


def test_foto_grande_y_vertical_da_el_mismo_monto():
    # un celular entrega fotos de varios megapíxeles y a veces en vertical: preparar() debe volver a 640 × 480
    img = cv2.imread(str(FOTOS[0]))
    grande = cv2.rotate(cv2.resize(img, (4000, 3000), interpolation=cv2.INTER_CUBIC), cv2.ROTATE_90_COUNTERCLOCKWISE)
    assert preparar(grande)[0].shape == (480, 640, 3)
    assert motor.analizar(grande)["metodos"]["yolo"]["total_centavos"] == int(FOTOS[0].stem.split("_")[0])


def test_recorte_a_4_3_avisa():
    foto, avisos = preparar(np.full((900, 1600, 3), 255, np.uint8))
    assert foto.shape == (480, 640, 3) and avisos


def test_api_analiza_una_foto():
    r = cliente.post("/api/analizar", files={"foto": ("a.jpg", FOTOS[0].read_bytes(), "image/jpeg")})
    assert r.status_code == 200
    assert r.json()["metodos"]["yolo"]["total_centavos"] == int(FOTOS[0].stem.split("_")[0])


def test_api_rechaza_lo_que_no_es_imagen():
    r = cliente.post("/api/analizar", files={"foto": ("a.jpg", b"no soy una foto", "image/jpeg")})
    assert r.status_code == 400


def test_api_rechaza_archivos_demasiado_grandes():
    r = cliente.post("/api/analizar", files={"foto": ("a.jpg", b"0" * (LIMITE_BYTES + 1), "image/jpeg")})
    assert r.status_code == 413


def test_salud_y_pagina():
    assert cliente.get("/api/salud").json()["ok"] is True
    assert cliente.get("/").status_code == 200
