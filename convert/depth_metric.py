"""
Depth Anything V2 Metric Indoor Small (lokalna pamięć HF, bez sieci) -> CoreML do kroku 4 Swift: wejście 518×924 po normalizacji
(kadr 1920×1080 bez pasów, jak procesor HF), wyjście głębia metryczna w górę do 1080×1920 dwuliniowo (jak stage3/steps/s04_scale.py).
    HF_HUB_OFFLINE=1 .venv/bin/python swift/convert/depth_metric.py swift/models/DepthMetric.mlpackage
"""
import sys
import coremltools as ct
import numpy as np
import torch
from transformers import AutoModelForDepthEstimation

NAME = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
IN_H, IN_W, OUT_H, OUT_W = 518, 924, 1080, 1920


class Depth(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = AutoModelForDepthEstimation.from_pretrained(NAME).eval()

    def forward(self, x):
        d = self.m(pixel_values=x).predicted_depth
        return torch.nn.functional.interpolate(d[None], size=(OUT_H, OUT_W), mode="bilinear")[0, 0]


net = Depth().eval(); x = torch.rand(1, 3, IN_H, IN_W)
emb = net.m.backbone.embeddings; _interp = emb.interpolate_pos_encoding; _cache = {}


def fixed_pos(embeddings, height, width):                                       # stały rozmiar wejścia: interpolacja dwusześcienna policzona raz
    key = (int(embeddings.shape[1]), int(height), int(width))
    if key not in _cache:
        with torch.no_grad(): _cache[key] = _interp(embeddings, height, width).detach().clone()
    return _cache[key]


with torch.no_grad():
    ref = net(x).numpy()                                                        # wynik bez łatki
emb.interpolate_pos_encoding = fixed_pos
with torch.no_grad():
    net(x)                                                                      # stała policzona przed śledzeniem (inaczej trafia do grafu)
with torch.no_grad():
    tr = torch.jit.trace(net, x, check_trace=False)
ml = ct.convert(tr, inputs=[ct.TensorType(name="pixels", shape=x.shape)], outputs=[ct.TensorType(name="depth")],
                compute_precision=ct.precision.FLOAT32, minimum_deployment_target=ct.target.macOS14)
ml.save(sys.argv[1])
a = ref
b = ml.predict({"pixels": x.numpy()})["depth"]
print("zgodność z torch: głębia maks |Δ| względnie", float(np.abs(b - a).max() / np.abs(a).max()))
