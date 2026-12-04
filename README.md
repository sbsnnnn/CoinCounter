# CoinCounter: ¿cuánto dinero hay en la foto?

Trabajo final del curso *Procesamiento de Imágenes 2026-2*. Compara un método **clásico** (normalización por el fondo, transformada de Hough y SVM con color y tamaño) con uno **profundo** (YOLO11n con *fine-tuning*) para contar monedas brasileñas en una foto y calcular el monto total.

Incluye una **web app** para probarlo con una foto: [`webapp/`](webapp/).

## Resultados (fotos de prueba, % de fotos con el monto exacto)

| Situación | Fotos | YOLO | Clásico |
|---|---|---|---|
| Monedas separadas | 365 | 100,0 % | 95,1 % |
| Monedas en contacto | 126 | 99,2 % | 88,1 % |
| Una sola moneda | 426 | 98,6 % | 93,2 % |
| Iluminación alterada | 365 | 84,1 % | 92,3 % |
| Ruido y desenfoque | 365 | 15,3 % | 78,1 % |

Detalle completo en [`informe_proceso.md`](informe_proceso.md) y en el notebook [`monedas_clasico_vs_profundo.ipynb`](monedas_clasico_vs_profundo.ipynb). La versión entregada del trabajo es la etiqueta `v1-entrega`.

## Web app

FastAPI sirve una página estática y `POST /api/analizar`, que devuelve las monedas, el conteo por denominación y el total de los dos métodos. YOLO corre exportado a ONNX (sin PyTorch) para caber en el plan gratuito de Render.

```bash
python -m venv .venv && .venv/Scripts/activate      # Linux/Mac: source .venv/bin/activate
pip install -r webapp/requirements.txt pytest httpx
cd webapp
uvicorn app:app --reload                             # http://localhost:8000
python -m pytest -q tests
```

| Ruta | Qué es |
|---|---|
| `webapp/app.py` | Servidor: página, `/api/analizar` (máx. 15 MB) y `/api/salud` |
| `webapp/motor.py` | Los dos métodos, copiados del notebook; la foto se lleva a 640 × 480 como las del dataset |
| `webapp/modelos/` | SVM del clásico (`.joblib`) y YOLO en ONNX |
| `webapp/static/` | Landing y herramienta (HTML, CSS y JS sin frameworks) |
| `herramientas/exportar_onnx.py` | Regenera el ONNX desde `pesos/` |
| `herramientas/generar_ilustraciones.py` | Regenera las ilustraciones SVG |
| `render.yaml` | Despliegue en Render |

**Para que funcione con fotos propias:** monedas sobre papel blanco liso, foto desde arriba en 4:3, abarcando unos 20 × 15 cm.

## Datos y licencia

Dataset *Brazilian Coins* ([Kaggle `lgmoneda/br-coins`](https://www.kaggle.com/datasets/lgmoneda/br-coins), DOI 10.21227/kj4c-y809), licencia CC BY-NC-SA 4.0. Los modelos entrenados con él y las fotos de prueba en `webapp/tests/fotos/` heredan esa licencia: uso no comercial.
