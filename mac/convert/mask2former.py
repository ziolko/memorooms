"""
Mask2Former COCO panoptic swin-tiny (local HF cache, no network) -> CoreML for Swift step 2. The model together with post-processing as in
stage3/steps/s02_masks.py: input 384×384 after normalization, output (480, 640): share of the “person” class in the pixel's score, and 1 when
person is the class with the highest score (class scores = Σ_q softmax(class)·sigmoid(mask), upsampled to 480×640 bilinearly).
    HF_HUB_OFFLINE=1 .venv-hf/bin/python mac/convert/mask2former.py mac/models/Mask2FormerPerson.mlpackage
"""
import sys
import coremltools as ct
import numpy as np
import torch
from transformers import Mask2FormerForUniversalSegmentation

NAME = "facebook/mask2former-swin-tiny-coco-panoptic"
_mg = torch.meshgrid


def meshgrid(*ts, indexing="ij"):                                               # coremltools does not accept meshgrid from 0-d / traced tensors
    ts = ts[0] if len(ts) == 1 and isinstance(ts[0], (list, tuple)) else ts
    ts = [t.reshape(-1) for t in ts]; n = [len(t) for t in ts]
    if indexing == "xy" and len(ts) >= 2: n[0], n[1] = n[1], n[0]
    out = []
    for i, t in enumerate(ts):
        j = (1 - i if i < 2 else i) if indexing == "xy" and len(ts) >= 2 else i
        shp = [1] * len(ts); shp[j] = -1
        out.append(t.reshape(shp).expand(*n))
    return tuple(out)


torch.meshgrid = meshgrid
import transformers.models.mask2former.modeling_mask2former as M2F  # noqa: E402


def deform_forward(self, hidden_states, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
                   position_embeddings=None, reference_points=None, spatial_shapes_list=None, level_start_index=None, output_attentions=False):
    """Deformable attention as in transformers, but for a single image without the batch dimension (CoreML: tensors of rank <= 5)."""
    if position_embeddings is not None: hidden_states = hidden_states + position_embeddings
    h = hidden_states[0]; Q = h.shape[0]; nh, nl, npt = self.n_heads, self.n_levels, self.n_points; hd = self.d_model // nh
    value = self.value_proj(encoder_hidden_states[0]).view(-1, nh, hd)
    off = self.sampling_offsets(h).view(Q, nh, nl, npt, 2)
    aw = torch.nn.functional.softmax(self.attention_weights(h).view(Q, nh, nl * npt), -1)
    norm = torch.tensor([[float(w), float(hh)] for hh, w in spatial_shapes_list])
    ref = reference_points[0]                                                   # (Q, levels, 2)
    out = 0
    start = 0
    for l, (hh, w) in enumerate(spatial_shapes_list):
        v = value[start:start + hh * w].permute(1, 2, 0).reshape(nh, hd, hh, w); start += hh * w
        loc = ref[:, None, l, None, :] + off[:, :, l] / norm[l]                 # (Q, nh, npt, 2)
        g = (2 * loc - 1).transpose(0, 1)                                       # (nh, Q, npt, 2)
        sv = torch.nn.functional.grid_sample(v, g, mode="bilinear", padding_mode="zeros", align_corners=False)   # (nh, hd, Q, npt)
        a = aw[:, :, l * npt:(l + 1) * npt].transpose(0, 1)[:, None]            # (nh, 1, Q, npt)
        out = out + (sv * a).sum(-1)
    out = out.reshape(nh * hd, Q).transpose(0, 1)[None]
    return self.output_proj(out), aw


M2F.Mask2FormerPixelDecoderEncoderMultiscaleDeformableAttention.forward = deform_forward


class Person(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = Mask2FormerForUniversalSegmentation.from_pretrained(NAME).eval()
        self.person = self.m.config.label2id["person"]

    def forward(self, x):
        o = self.m(pixel_values=x)
        cl = o.class_queries_logits.softmax(-1)[0, :, :-1]; mq = o.masks_queries_logits[0].sigmoid()
        sc = torch.nn.functional.interpolate(torch.einsum("qc,qhw->chw", cl, mq)[None], size=(480, 640), mode="bilinear")[0]
        share = sc[self.person] / sc.sum(0).clamp_min(1e-6)
        top = (sc.argmax(0) == self.person).float()
        return share, top


net = Person()
x = torch.rand(1, 3, 384, 384)
with torch.no_grad():
    tr = torch.jit.trace(net, x, check_trace=False)
ml = ct.convert(tr, inputs=[ct.TensorType(name="pixels", shape=x.shape)], outputs=[ct.TensorType(name="share"), ct.TensorType(name="top")],
                compute_precision=ct.precision.FLOAT32, minimum_deployment_target=ct.target.macOS14)
ml.save(sys.argv[1])
with torch.no_grad():
    a = net(x)
b = ml.predict({"pixels": x.numpy()})
print("match with torch: share max |Δ|", float(np.abs(b["share"] - a[0].numpy()).max()), "; person-argmax differing pixels", int((b["top"] != a[1].numpy()).sum()))
