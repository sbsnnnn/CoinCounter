# Plan de acción: web app "¿Cuánto dinero hay en la foto?"

Objetivo: una página donde se sube (o se toma con el celular) una foto de monedas brasileñas sobre papel blanco y devuelve cuántas hay de cada denominación y el monto total, con los dos métodos del trabajo (clásico y YOLO) lado a lado. Se demostrará en el salón con monedas reales compradas en Lima.

El diseño visual se hará después con Claude Design; este plan solo fija estructura, contrato y orden de trabajo.


## Estado al 4-dic-2026

| Fase | Estado |
|---|---|
| 0. Repositorio | ✅ github.com/sbsnnnn/CoinCounter, etiqueta `v1-entrega` |
| 1. Piloto con monedas reales | ⏸️ Pendiente: falta tomar las fotos. Script listo: `python herramientas/probar_fotos.py fotos_propias/piloto` |
| 2. Fine-tuning | Solo si el piloto falla |
| 3. Motor y API | ✅ 9 pruebas; ONNX = .pt en 306 fotos de prueba |
| 4. Render | ✅ https://coincounter-xwe4.onrender.com (plan Free, despliegue automático desde `main`) |
| 5. Diseño | ✅ Landing estilo Splitwise hecha directamente (no con Claude Design) |
| 6. Ensayo | ⏸️ Pendiente |

---

## 1. Decisiones

| Tema | Decisión | Por qué |
|---|---|---|
| Repositorio | **Uno solo** (esta carpeta), con la web en `webapp/` | Reusa pesos y código del trabajo; el entregable queda congelado con la etiqueta `v1-entrega` |
| Backend | **FastAPI** (Python) | El motor ya está en Python (OpenCV, scikit-learn, YOLO) |
| Frontend | HTML + CSS + JS estáticos en `webapp/static/`, servidos por el mismo FastAPI | Claude Design entrega HTML/CSS/JS; un solo servicio, sin CORS |
| YOLO en producción | Exportado a **ONNX** y ejecutado con `onnxruntime` (sin PyTorch) | PyTorch no cabe cómodo en 512 MB de RAM; ONNX ocupa una fracción |
| Plataforma | **Render, plan Free (Web Service Python)** | 512 MB RAM, 0,1 CPU, HTTPS incluido (necesario para la cámara del celular). Se duerme tras 15 min sin tráfico y tarda ~1 min en despertar → abrir la página antes de la demo |
| Plan B en el salón | La misma app corriendo en la laptop (`uvicorn`) + hotspot del celular | Si falla internet o Render, la demo sigue |
| Hugging Face Spaces | Descartado por ahora | La documentación lo lista gratis, pero en 2026 varios usuarios reportan que el CPU Basic ahora exige PRO |

---

## 2. Estructura de archivos

```
monedas_trabajo_final/               ← repo único (git)
├─ (todo lo actual: notebook, informe, pesos/, entrega/ …)   sin cambios
├─ .gitignore                        ← excluye data/, .venv/, runs/, fotos_propias/
├─ PLAN_WEBAPP.md                    ← este archivo
├─ herramientas/
│  ├─ probar_fotos.py                ← piloto: corre ambos métodos sobre una carpeta de fotos y saca una tabla
│  └─ exportar_onnx.py               ← pesos/yolo11n_monedas_best.pt → webapp/modelos/yolo_monedas.onnx
├─ fotos_propias/                    ← fotos de las monedas compradas (no va a git)
│  ├─ piloto/
│  └─ etiquetadas/                   ← solo si hace falta fine-tuning (fase 2)
└─ webapp/                           ← lo único que se despliega (Render: Root Directory = webapp)
   ├─ app.py                         ← FastAPI: GET / (página), POST /api/analizar, GET /api/salud
   ├─ motor.py                       ← carga modelos una vez; analizar(img) → dict con ambos métodos
   ├─ modelos/
   │  ├─ clasico_svm.joblib          ← copia de pesos/ (contiene modelo, params y τ = 0,8)
   │  └─ yolo_monedas.onnx           ← exportado (umbral YOLO = 0,7)
   ├─ static/                        ← aquí entra lo de Claude Design
   │  ├─ index.html
   │  ├─ app.js
   │  └─ estilos.css
   ├─ tests/
   │  └─ test_motor.py               ← 3 fotos del dataset con monto conocido + 1 foto propia
   └─ requirements.txt               ← fastapi, uvicorn, python-multipart, numpy, opencv-python-headless,
                                       scikit-learn==1.9.1 (misma versión que creó el .joblib), onnxruntime
```

**Origen del código de `motor.py`:** se extrae del notebook, no se reescribe.
- Celda 20: `normalizar`, `mascara_monedas`, `hough_circulos`, `filtrar_por_mascara`, `caracteristicas`, `detectar_clasico`, `cajas_de`
- Celda 26: `clasificar`
- Celda 30: `predecir_yolo` (se adapta a ONNX: preproceso 640, salida y NMS con `cv2.dnn.NMSBoxes`)

Hay que verificar que el notebook y `desarrollo/classic.py` coincidan; manda el notebook, porque es lo que se evaluó.

---

## 3. Contrato de la API (lo que necesita Claude Design)

`POST /api/analizar` (multipart, campo `foto`; JPEG/PNG, máx. 8 MB)

```json
{
  "imagen": {"ancho": 640, "alto": 480},
  "metodos": {
    "yolo":    {"total_centavos": 190, "ms": 140,
                "por_denominacion": {"5c": 0, "10c": 2, "25c": 0, "50c": 1, "1R": 1},
                "monedas": [{"clase": "1R", "valor_centavos": 100, "caja": [212, 205, 310, 293], "confianza": 0.94}]},
    "clasico": {"total_centavos": 190, "ms": 30, "por_denominacion": {}, "monedas": []}
  },
  "advertencias": ["La foto no era 4:3; se recortó al centro."]
}
```

- Montos en **centavos enteros** (nada de decimales con dinero). La interfaz muestra `R$ 1,90`.
- Cajas en coordenadas de la imagen de 640 × 480. El frontend dibuja encima de la foto con un `<canvas>`.
- Errores: `400` si no es imagen o pesa demasiado, `500` con mensaje legible si falla el motor.

**Pantallas o estados para el diseño:** inicio (tomar o subir foto) → analizando → resultado (foto con cajas, tabla por denominación, total, los dos métodos) → error.

---

## 4. Detalles que no se pueden olvidar

1. **Mismo tamaño en píxeles que el dataset.** El clásico decide la moneda por el radio en píxeles. Hay que encuadrar ~20 × 15 cm con el celular en 4:3, siempre a la misma altura (usar soporte o trípode), y la app reduce la foto a 640 × 480.
2. **Redimensionar en el navegador antes de subir** (canvas → JPEG). Así se corrigen la rotación EXIF de los celulares y las fotos HEIC de iPhone (OpenCV no las lee), y la subida pesa ~100 KB.
3. **El servidor también valida:** tipo de archivo, tamaño máximo y recorte a 4:3 si la foto no llega así.
4. **Fondo:** papel bond blanco liso (A4 o A3) sobre la bandeja, no servilletas.
5. **Los modelos se cargan una sola vez** al arrancar el servidor, no en cada petición.
6. **Antes de la demo:** abrir la URL 2 minutos antes para que Render despierte.

---

## 5. Fases

### Fase 0: preparar el repositorio (~15 min)
- `git init`, `.gitignore`, primer commit, etiqueta `v1-entrega`.
- **Listo cuando:** `git status` está limpio y `data/` y `.venv/` no se suben.

### Fase 1: piloto con las monedas reales (~1–2 h). Es la que decide todo
- Montaje: bandeja + papel bond + celular fijo en 4:3 a altura constante.
- Tomar ~30 fotos con iluminación del salón (o parecida): de 1 a 14 monedas, separadas y en contacto, cara y sello. Anotar el monto real en el nombre del archivo (ej. `190_01.jpg`), como en el dataset.
- `herramientas/probar_fotos.py fotos_propias/piloto` → tabla por foto: monto real, monto clásico, monto YOLO; y el % de montos exactos de cada método.
- **Criterio:** si algún método acierta el monto exacto en ≥ 80 % de las fotos, se pasa a la fase 3. Si no, fase 2.

### Fase 2 (solo si el piloto falla): adaptar el modelo a las monedas propias (~3–5 h con GPU)
- Tomar 80–100 fotos más en **dos sesiones distintas**: una para entrenar y otra solo para probar (la misma lección de las ráfagas del trabajo).
- Pre-etiquetar con el YOLO actual y corregir a mano (Label Studio, CVAT o Roboflow).
- Fine-tuning corto de YOLO mezclando el dataset original con las fotos propias; volver a correr el piloto sobre la sesión de prueba.
- El clásico: recalibrar el radio con una foto de referencia o reentrenar el SVM con las fotos propias.

### Fase 3: motor y API sin diseño (~2–3 h)
- `exportar_onnx.py` y comprobar que el ONNX da las mismas cajas que el `.pt` en 5 fotos.
- `motor.py`, `app.py` y un `index.html` mínimo y feo (input de archivo + JSON en pantalla) para probar el flujo completo.
- `tests/test_motor.py` pasando.
- **Listo cuando:** `uvicorn app:app` en la laptop analiza una foto tomada con el celular en la misma red.

### Fase 4: despliegue en Render (~1 h)
- Web Service Python, Root Directory `webapp`, comando de inicio `uvicorn app:app --host 0.0.0.0 --port $PORT`, versión de Python fijada igual que en local.
- Medir en Render: RAM usada (debe quedar bien por debajo de 512 MB), tiempo por foto y tiempo de arranque en frío.
- **Listo cuando:** la URL pública analiza una foto desde el celular.

### Fase 5: diseño con Claude Design (aparte)
- Darle el contrato de la sección 3 y los cuatro estados. Lo que entregue reemplaza `webapp/static/` sin tocar el backend.

### Fase 6: ensayo de la demo (~1 h)
- Ensayar en el salón (o con luz parecida): montaje, 3–4 conjuntos de monedas preparados con su monto conocido, despertar Render antes, plan B local probado.
- Preparar el mensaje: prueba de concepto en reales; para bodegas en Perú habría que reentrenar con soles. La licencia del dataset (CC BY-NC-SA) no permite uso comercial.

---

## 6. Riesgos

| Riesgo | Señal | Respuesta |
|---|---|---|
| Los modelos no reconocen las monedas compradas | Piloto < 80 % | Fase 2 |
| La luz del salón confunde a YOLO (en C3 bajó a 84 %) | Fallos en el ensayo | Mostrar ambos métodos; llevar una lámpara o hacer la demo junto a la ventana |
| Render se queda sin RAM o es lento con 0,1 CPU | Errores 502 o > 5 s por foto | Revisar el consumo; si no alcanza, plan B local o un plan pago por un mes |
| Render dormido en plena exposición | ~1 min de espera | Abrir la URL antes de empezar |
| Sin internet en el salón | No carga | Laptop + hotspot |
