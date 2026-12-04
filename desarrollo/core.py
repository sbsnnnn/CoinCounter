"""Núcleo compartido: lectura de anotaciones, particiones y exportación a YOLO.
(Se copiará tal cual al notebook.)"""
import json, os, glob, math, shutil
import numpy as np
import pandas as pd

VALORES = [5, 10, 25, 50, 100]                 # centavos, en este orden = id de clase
NOMBRES = ["5c", "10c", "25c", "50c", "1R"]
VAL2ID = {v: i for i, v in enumerate(VALORES)}
GAP_BLOQUE = 15 * 60                            # pausa (s) que separa bloques de captura
MARGEN_CONTACTO = 2.0                           # px: dos monedas "se tocan" si d < r1 + r2 + margen


def leer_anotacion(json_path):
    """Devuelve dict con nombre, valor total (del nombre de archivo), timestamp y monedas.
    Cada moneda: (clase_id, cx, cy, r, x0, y0, x1, y1, tipo)."""
    j = json.load(open(json_path))
    base = os.path.splitext(os.path.basename(json_path))[0]
    valor, ts = map(int, base.split("_"))
    monedas, dedos = [], []
    for s in j["shapes"]:
        p = np.asarray(s["points"], float)
        if not s["label"].isdigit():            # 'finger': dedos que aparecen en la foto
            dedos.append(p)
            continue
        cid = VAL2ID[int(s["label"])]
        if s["shape_type"] == "circle":         # centro + punto del borde
            (cx, cy), r = p[0], float(np.linalg.norm(p[1] - p[0]))
            x0, y0, x1, y1 = cx - r, cy - r, cx + r, cy + r
        else:                                    # polígono: moneda parcial
            x0, y0 = p.min(0); x1, y1 = p.max(0)
            cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2
        W, H = j["imageWidth"], j["imageHeight"]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        monedas.append((cid, float(cx), float(cy), float(r), float(x0), float(y0), float(x1), float(y1), s["shape_type"]))
    return dict(nombre=base, valor=valor, ts=ts, monedas=monedas, n_dedos=len(dedos),
                ancho=j["imageWidth"], alto=j["imageHeight"])


def hay_contacto(monedas, margen=MARGEN_CONTACTO):
    for a in range(len(monedas)):
        for b in range(a + 1, len(monedas)):
            d = math.hypot(monedas[a][1] - monedas[b][1], monedas[a][2] - monedas[b][2])
            if d < monedas[a][3] + monedas[b][3] + margen:
                return True
    return False


def cargar_dataset(carpeta):
    anots = [leer_anotacion(f) for f in sorted(glob.glob(os.path.join(carpeta, "*.json")))]
    df = pd.DataFrame([dict(nombre=a["nombre"], valor=a["valor"], ts=a["ts"],
                            n_monedas=len(a["monedas"]), n_dedos=a["n_dedos"],
                            contacto=hay_contacto(a["monedas"]),
                            parcial=any(m[8] != "circle" for m in a["monedas"]),
                            suma_etiquetas=sum(VALORES[m[0]] for m in a["monedas"]))
                       for a in anots])
    df["tipo"] = np.where(df.n_monedas == 1, "una", "varias")
    # bloques de captura: pausas > GAP_BLOQUE entre fotos consecutivas
    df = df.sort_values("ts").reset_index(drop=True)
    df["bloque"] = (df.ts.diff().fillna(0) > GAP_BLOQUE).cumsum().astype(int)
    gt = {a["nombre"]: a["monedas"] for a in anots}
    return df, gt


# Bloques de UNA moneda: cada bloque contiene solo algunas denominaciones, por eso
# se eligen a mano los bloques de validación/prueba para que cubran las clases.
BLOQUES_UNA_PRUEBA = [1, 3]          # 5c, 10c, 50c | 25c, 1R  -> cubren las 5 clases
BLOQUES_UNA_VAL = [0, 2, 4, 6]       # 50c | 10c, 25c | 5c | 5c


def asignar_particiones(df, frac_prueba=0.15, frac_val=0.12):
    """Varias monedas: partición temporal por bloques (los últimos bloques -> prueba,
    los anteriores -> validación). Una moneda: bloques fijos que cubren las clases."""
    part = pd.Series("entrenamiento", index=df.index)
    part[df.bloque.isin(BLOQUES_UNA_PRUEBA) & (df.tipo == "una")] = "prueba"
    part[df.bloque.isin(BLOQUES_UNA_VAL) & (df.tipo == "una")] = "validacion"
    multi = df[df.tipo == "varias"]
    tam = multi.groupby("bloque").size().sort_index(ascending=False)
    total, acum, destino = len(multi), 0, "prueba"
    for b, n in tam.items():
        if destino == "prueba":
            part[(df.bloque == b) & (df.tipo == "varias")] = "prueba"
            acum += n
            if acum >= frac_prueba * total:
                destino, acum = "validacion", 0
        elif destino == "validacion":
            part[(df.bloque == b) & (df.tipo == "varias")] = "validacion"
            acum += n
            if acum >= frac_val * total:
                destino = "entrenamiento"
    df = df.copy()
    df["particion"] = part
    return df


def exportar_yolo(df, gt, carpeta_imgs, destino):
    """Crea destino/images/<split> (enlaces duros a las fotos) y destino/labels/<split>."""
    nombres_split = {"entrenamiento": "train", "validacion": "val", "prueba": "test"}
    for s in nombres_split.values():
        os.makedirs(os.path.join(destino, "images", s), exist_ok=True)
        os.makedirs(os.path.join(destino, "labels", s), exist_ok=True)
    for _, fila in df.iterrows():
        s = nombres_split[fila.particion]
        src = os.path.join(carpeta_imgs, fila.nombre + ".jpg")
        dst = os.path.join(destino, "images", s, fila.nombre + ".jpg")
        if not os.path.exists(dst):
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        W, H = 640.0, 480.0
        with open(os.path.join(destino, "labels", s, fila.nombre + ".txt"), "w") as fh:
            for (cid, cx, cy, r, x0, y0, x1, y1, _t) in gt[fila.nombre]:
                fh.write(f"{cid} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n")
    yaml_path = os.path.join(destino, "monedas.yaml")
    with open(yaml_path, "w") as fh:
        fh.write(f"path: {os.path.abspath(destino)}\ntrain: images/train\nval: images/val\ntest: images/test\n")
        fh.write("names:\n" + "".join(f"  {i}: '{n}'\n" for i, n in enumerate(NOMBRES)))
    return yaml_path
