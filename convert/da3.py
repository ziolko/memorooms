"""
Depth Anything 3 LARGE 1.1 (lokalna pamięć HF, bez sieci) -> CoreML do kroku 7 Swift. Sieć dla grupy 5 widoków 378×504 ze znanymi
pozami (z pozami model nie wybiera widoku odniesienia - graf statyczny). Wejście jak w api.inference po _preprocess_inputs,
_prepare_model_inputs i _normalize_extrinsics; wyjście: głębia (1, 5, 378, 504) i przewidziane pozy (1, 5, 3, 4) - do skali Umeyamy.
    HF_HUB_OFFLINE=1 KMP_DUPLICATE_LIB_OK=TRUE .venv-da3/bin/python swift/convert/da3.py swift/models/DA3.mlpackage
"""
import sys
import coremltools as ct
import numpy as np
import torch
from depth_anything_3.api import DepthAnything3

from coremltools.converters.mil import Builder as mb  # noqa: E402
from coremltools.converters.mil.frontend.torch.ops import _get_inputs  # noqa: E402
from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op  # noqa: E402

import coremltools.converters.mil.frontend.torch.ops as OPS  # noqa: E402

S, H, W = 5, 378, 504
_cast0 = OPS._cast


def _cast(context, node, dtype, name):                                          # int() z tablicy 1-elementowej (rozmiary liczone przez einops)
    x = context[node.inputs[0]]
    v = getattr(x, "val", None)
    if v is not None and np.ndim(v) > 0 and np.size(v) == 1:
        context.add(mb.const(val=dtype(np.asarray(v).reshape(-1)[0]), name=node.name)); return
    return _cast0(context, node, dtype, name)


OPS._cast = _cast


def meshgrid(*ts, indexing="ij"):                                               # coremltools: meshgrid tylko z wektorów 1-D
    ts = ts[0] if len(ts) == 1 and isinstance(ts[0], (list, tuple)) else ts
    ts = [t.reshape(-1) for t in ts]; n = [t.numel() for t in ts]
    if indexing == "xy" and len(ts) >= 2: n[0], n[1] = n[1], n[0]
    out = []
    for i, t in enumerate(ts):
        j = (1 - i if i < 2 else i) if indexing == "xy" and len(ts) >= 2 else i
        shp = [1] * len(ts); shp[j] = -1
        out.append(t.reshape(shp).expand(*n))
    return tuple(out)


torch.meshgrid = meshgrid
torch.cartesian_prod = lambda a, b: torch.stack([a.reshape(-1, 1).expand(-1, b.numel()), b.reshape(1, -1).expand(a.numel(), -1)], -1).reshape(-1, 2)   # pozycje RoPE


@register_torch_op
def mt(context, node):                                                          # Tensor.mT: zamiana dwóch ostatnich osi
    x = _get_inputs(context, node, expected=1)[0]; p = list(range(x.rank)); p[-1], p[-2] = p[-2], p[-1]
    context.add(mb.transpose(x=x, perm=p, name=node.name))


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = DepthAnything3.from_pretrained("depth-anything/DA3-LARGE-1.1").eval().model

    def forward(self, x, ext, intr):
        o = self.m(x, ext, intr, [], False, False, "saddle_balanced")
        return o["depth"], o["extrinsics"]


net = Net().eval()
x = torch.randn(1, S, 3, H, W); ext = torch.eye(4)[None, None].repeat(1, S, 1, 1); ext[0, :, 0, 3] = torch.linspace(0, 0.4, S)
intr = torch.tensor([[230.0, 0, 252], [0, 230, 189], [0, 0, 1]])[None, None].repeat(1, S, 1, 1)
for mod in net.modules():                                                       # stały rozmiar: interpolacja dwusześcienna pozycji policzona raz
    if hasattr(mod, "interpolate_pos_encoding") and hasattr(mod, "pos_embed"):
        def fixed(xx, w, h, _f=mod.interpolate_pos_encoding, _c={}):
            k = (int(xx.shape[1]), int(w), int(h))
            if k not in _c:
                with torch.no_grad(): _c[k] = _f(xx, w, h).detach().clone()
            return _c[k]
        mod.interpolate_pos_encoding = fixed
with torch.no_grad():
    ref = [t.numpy() for t in net(x, ext, intr)]                               # także: stała policzona przed śledzeniem
    tr = torch.jit.trace(net, (x, ext, intr), check_trace=False)
ml = ct.convert(tr, inputs=[ct.TensorType(name="images", shape=x.shape), ct.TensorType(name="extrinsics", shape=ext.shape),
                            ct.TensorType(name="intrinsics", shape=intr.shape)],
                outputs=[ct.TensorType(name="depth"), ct.TensorType(name="pred_extrinsics")],
                compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS15)
ml.save(sys.argv[1])
o = ml.predict({"images": x.numpy(), "extrinsics": ext.numpy(), "intrinsics": intr.numpy()})
print("zgodność z torch: głębia maks |Δ| względnie", float(np.abs(o["depth"] - ref[0]).max() / np.abs(ref[0]).max()),
      "średnio", float(np.abs(o["depth"] - ref[0]).mean() / np.abs(ref[0]).mean()))
