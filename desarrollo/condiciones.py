"""Variaciones aplicadas SOLO a copias de las imágenes de prueba (semilla fija por imagen)."""
import zlib
import numpy as np
import cv2


def _rng(nombre, sal):
    return np.random.default_rng(zlib.crc32(f"{nombre}-{sal}".encode()))


def iluminacion_alterada(img, nombre):
    """Simula otra lámpara: exposición global (sub o sobreexpuesta), dominante de color
    (luz cálida o fría) y un gradiente lateral (luz que llega de un costado)."""
    rng = _rng(nombre, "ilum")
    h, w = img.shape[:2]
    ganancia = rng.uniform(0.55, 0.75) if rng.random() < 0.5 else rng.uniform(1.25, 1.45)
    t = rng.uniform(0.10, 0.25) * (1 if rng.random() < 0.5 else -1)
    dominante = np.array([1 - t, 1.0, 1 + t], np.float32)          # BGR: t>0 cálida, t<0 fría
    ang, amp = rng.uniform(0, 2 * np.pi), rng.uniform(0.25, 0.45)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proy = ((xx - w / 2) * np.cos(ang) + (yy - h / 2) * np.sin(ang)) / (0.5 * np.hypot(w, h))
    gradiente = 1 + amp * proy
    out = img.astype(np.float32) * ganancia * dominante[None, None, :] * gradiente[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def ruido_desenfoque(img, nombre):
    """Simula una cámara peor o desenfocada: desenfoque gaussiano + ruido del sensor."""
    rng = _rng(nombre, "ruido")
    out = cv2.GaussianBlur(img, (0, 0), rng.uniform(1.0, 2.0)).astype(np.float32)
    out += rng.normal(0, rng.uniform(8, 16), img.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)
