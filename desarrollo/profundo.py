"""Predicción con YOLO y Grad-CAM por detección."""
import copy
import numpy as np
import torch
import cv2


def predecir_yolo(modelo, img, conf=0.001, imgsz=640):
    r = modelo.predict(img, imgsz=imgsz, conf=conf, iou=0.7, max_det=100, device="cpu", verbose=False)[0]
    b = r.boxes
    return dict(cajas=b.xyxy.cpu().numpy().astype(float), clases=b.cls.cpu().numpy().astype(int),
                scores=b.conf.cpu().numpy().astype(float))


class GradCAMYOLO:
    """Grad-CAM para un detector YOLO (ultralytics): el objetivo es el puntaje de clase del
    'ancla' que produjo una detección; los gradientes se toman en el mapa de características
    del nivel de la pirámide (P3/P4/P5) al que pertenece esa ancla."""

    def __init__(self, modelo_yolo):
        self.net = copy.deepcopy(modelo_yolo.model).float().eval()
        for p in self.net.parameters():
            p.requires_grad_(True)
        det = self.net.model[-1]
        self.capas = list(det.f)                       # p. ej. [16, 19, 22] en YOLO11
        self.act = {}
        for i in self.capas:
            self.net.model[i].register_forward_hook(self._guardar(i))

    def _guardar(self, i):
        def hook(_m, _inp, out):
            out.retain_grad()
            self.act[i] = out
        return hook

    def __call__(self, img_bgr, caja, clase):
        h, w = img_bgr.shape[:2]
        x = torch.from_numpy(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float() / 255.0
        self.net.zero_grad()
        salida = self.net(x)
        y = salida[0] if isinstance(salida, (list, tuple)) else salida      # (1, 4+nc, A)
        cajas = y[0, :4].detach().T.numpy()                                   # xywh
        xyxy = np.c_[cajas[:, 0] - cajas[:, 2] / 2, cajas[:, 1] - cajas[:, 3] / 2,
                     cajas[:, 0] + cajas[:, 2] / 2, cajas[:, 1] + cajas[:, 3] / 2]
        x0, y0, x1, y1 = caja
        ix0 = np.maximum(xyxy[:, 0], x0); iy0 = np.maximum(xyxy[:, 1], y0)
        ix1 = np.minimum(xyxy[:, 2], x1); iy1 = np.minimum(xyxy[:, 3], y1)
        inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
        union = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]) + (x1 - x0) * (y1 - y0) - inter
        iou = inter / np.maximum(union, 1e-9)
        sc = y[0, 4 + clase].detach().numpy()
        idx = int(np.argmax(sc * iou))
        y[0, 4 + clase, idx].backward()
        # nivel de la pirámide del ancla elegida
        tam = [self.act[i].shape[2] * self.act[i].shape[3] for i in self.capas]
        lim = np.cumsum(tam)
        nivel = int(np.searchsorted(lim, idx, side="right"))
        A = self.act[self.capas[nivel]]
        G = A.grad
        pesos = G.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((pesos * A).sum(1))[0].detach().numpy()
        cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
        cam = cam / (cam.max() + 1e-9)
        return cam, nivel, float(sc[idx])
