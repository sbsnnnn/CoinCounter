"""Métricas comunes a ambos enfoques: emparejamiento por IoU de cajas, precision/recall/F1,
AP (interpolación de 101 puntos, estilo COCO), matriz de confusión y métricas de conteo."""
import numpy as np

VALORES = np.array([5, 10, 25, 50, 100])
NC = 5


def iou_matriz(a, b):
    """a: (n,4), b: (m,4) en formato x0,y0,x1,y1."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def emparejar(pred_cajas, pred_clases, pred_scores, gt_cajas, gt_clases, iou_min=0.5, con_clase=True):
    """Emparejamiento voraz por score (como COCO). Devuelve lista de (i_pred, j_gt) y
    vector tp por predicción."""
    orden = np.argsort(-np.asarray(pred_scores)) if len(pred_scores) else []
    ious = iou_matriz(np.asarray(pred_cajas, float).reshape(-1, 4), np.asarray(gt_cajas, float).reshape(-1, 4))
    usado = np.zeros(len(gt_cajas), bool)
    tp = np.zeros(len(pred_scores), bool)
    pares = []
    for i in orden:
        mejor, jm = iou_min, -1
        for j in range(len(gt_cajas)):
            if usado[j] or (con_clase and gt_clases[j] != pred_clases[i]):
                continue
            if ious[i, j] >= mejor:
                mejor, jm = ious[i, j], j
        if jm >= 0:
            usado[jm] = True; tp[i] = True; pares.append((i, jm))
    return pares, tp


def ap_101(scores, tp, n_gt):
    if n_gt == 0:
        return np.nan
    if len(scores) == 0:
        return 0.0
    o = np.argsort(-np.asarray(scores)); tp = np.asarray(tp)[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, rs, side="left")
    return float(np.mean([prec[k] if k < len(prec) else 0.0 for k in idx]))


def evaluar(preds, gts, umbral_score=0.0, ious_ap=(0.5,)):
    """preds/gts: dict nombre -> dict(cajas (n,4), clases (n,), scores (n,)) [gts sin scores].
    Las métricas de decisión (P, R, F1, conteo, matriz) usan solo predicciones con
    score >= umbral_score; el AP usa todas."""
    res_img = []
    por_clase = {t: {c: dict(s=[], tp=[], ngt=0) for c in range(NC)} for t in ious_ap}
    conf = np.zeros((NC + 1, NC + 1), int)            # filas: real (+fila 'fondo'), columnas: predicho (+'no detectada')
    tp_tot = fp_tot = fn_tot = 0
    for nombre, g in gts.items():
        p = preds[nombre]
        gc, gcl = np.asarray(g["cajas"], float).reshape(-1, 4), np.asarray(g["clases"], int)
        pc, pcl, ps = (np.asarray(p["cajas"], float).reshape(-1, 4), np.asarray(p["clases"], int),
                       np.asarray(p["scores"], float))
        # AP: todas las predicciones, por clase
        for t in ious_ap:
            for c in range(NC):
                mp, mg = pcl == c, gcl == c
                _, tpc = emparejar(pc[mp], pcl[mp], ps[mp], gc[mg], gcl[mg], t)
                por_clase[t][c]["s"] += list(ps[mp]); por_clase[t][c]["tp"] += list(tpc); por_clase[t][c]["ngt"] += int(mg.sum())
        # decisión
        k = ps >= umbral_score
        dc, dcl, ds = pc[k], pcl[k], ps[k]
        _, tpd = emparejar(dc, dcl, ds, gc, gcl, 0.5, con_clase=True)
        tp, fp = int(tpd.sum()), int((~tpd).sum()); fn = len(gcl) - tp
        tp_tot += tp; fp_tot += fp; fn_tot += fn
        pares, _ = emparejar(dc, dcl, ds, gc, gcl, 0.5, con_clase=False)   # para matriz de confusión
        pi = {i for i, _ in pares}; gj = {j for _, j in pares}
        for i, j in pares:
            conf[gcl[j], dcl[i]] += 1
        for i in range(len(dcl)):
            if i not in pi:
                conf[NC, dcl[i]] += 1                  # falsa detección (fondo)
        for j in range(len(gcl)):
            if j not in gj:
                conf[gcl[j], NC] += 1                  # moneda no detectada
        monto_gt, monto_pred = int(VALORES[gcl].sum()), int(VALORES[dcl].sum()) if len(dcl) else 0
        res_img.append(dict(nombre=nombre, n_gt=len(gcl), n_pred=len(dcl), monto_gt=monto_gt,
                            monto_pred=monto_pred, tp=tp, fp=fp, fn=fn))
    P = tp_tot / max(tp_tot + fp_tot, 1); R = tp_tot / max(tp_tot + fn_tot, 1)
    aps = {t: [ap_101(por_clase[t][c]["s"], por_clase[t][c]["tp"], por_clase[t][c]["ngt"]) for c in range(NC)]
           for t in ious_ap}
    import pandas as pd
    di = pd.DataFrame(res_img)
    err = (di.monto_pred - di.monto_gt) / 100.0
    resumen = dict(
        imagenes=len(di), monedas=int(di.n_gt.sum()),
        MAE_monto_R=float(err.abs().mean()), RMSE_monto_R=float(np.sqrt((err ** 2).mean())),
        monto_exacto_pct=float((err == 0).mean() * 100),
        MAE_conteo=float((di.n_pred - di.n_gt).abs().mean()),
        conteo_exacto_pct=float((di.n_pred == di.n_gt).mean() * 100),
        sobreconteo_pct=float((di.n_pred > di.n_gt).mean() * 100),
        subconteo_pct=float((di.n_pred < di.n_gt).mean() * 100),
        precision=P, recall=R, F1=2 * P * R / max(P + R, 1e-9),
    )
    for t in ious_ap:
        resumen[f"mAP@{t:.2f}"] = float(np.nanmean(aps[t]))
    return resumen, di, conf, aps
