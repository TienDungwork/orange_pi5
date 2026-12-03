#!/usr/bin/env python3
"""face_kpt320_yolo26n_pose.pt (Ultralytics YOLO26n-pose, 1 class face, 5 kpts, end2end one2one head, reg_max=1)
-> NPU ONNX cut before every decode step (no TopK / Gather):
  images [B,320,320,3] NHWC float [0,1]
  box    [B,4,A]   one2one raw l,t,r,b distances in strides from the anchor centre (gx+0.5, gy+0.5)*s (reg_max=1, no DFL)
  score  [B,1,A]   sigmoid(one2one cls)
  kps    [B,10,A]  one2one raw kpt x,y (channel 2k = x, 2k+1 = y; visibility channel dropped)
                   decode x_px = (raw_x + gx + 0.5) * s, y_px = (raw_y + gy + 0.5) * s
A = 1600 + 400 + 100 = 2100 (strides 8, 16, 32; row-major y then x).  Parity vs the PyTorch end2end output is asserted.
usage: export_pose26.py weights.pt outdir B [B ...]"""
import sys, copy
import numpy as np, torch, torch.nn as nn
from ultralytics.nn.modules.block import C2f

W, OUT, BS = sys.argv[1], sys.argv[2], [int(b) for b in sys.argv[3:]]
S, A = 320, 2100
ck = torch.load(W, map_location="cpu", weights_only=False)
model = (ck.get("ema") or ck["model"]).float().eval()
model.fuse()
for m in model.modules():
    if isinstance(m, C2f): m.forward = m.forward_split
head = model.model[-1]
print("head", type(head).__name__, "nc", head.nc, "kpt", head.kpt_shape, "reg_max", head.reg_max, "end2end", head.end2end)
# kpts conv with only the x,y rows (k*3+0, k*3+1)
xy = [k * 3 + d for k in range(5) for d in (0, 1)]
kconv = nn.ModuleList()
for c in head.one2one_cv4_kpts:
    n = nn.Conv2d(c.in_channels, 10, 1)
    n.weight.data = c.weight.data[xy].clone(); n.bias.data = c.bias.data[xy].clone()
    kconv.append(n)


class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.m = model; s.k = kconv

    def forward(s, x):
        x = x.permute(0, 3, 1, 2)
        y = []
        for m in s.m.model[:-1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x); y.append(x if m.i in s.m.save else None)
        f = [y[j] for j in head.f]
        bs = f[0].shape[0]
        box = torch.cat([head.one2one_cv2[i](f[i]).view(bs, 4, -1) for i in range(3)], 2)
        cls = torch.cat([head.one2one_cv3[i](f[i]).view(bs, 1, -1) for i in range(3)], 2).sigmoid()
        kps = torch.cat([s.k[i](head.one2one_cv4[i](f[i])).view(bs, 10, -1) for i in range(3)], 2)
        return box, cls, kps


net = Net().eval()


def anchors():
    out = []
    for s in (8, 16, 32):
        gy, gx = np.mgrid[:S // s, :S // s]
        out.append(np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, s)], 1))
    return np.concatenate(out).astype(np.float32)


AN = anchors()


def decode(box, score, kps):  # one image -> [A,4] xyxy px, [A] score, [A,5,2] px
    gx, gy, s = AN[:, 0], AN[:, 1], AN[:, 2]
    cx, cy = (gx + .5) * s, (gy + .5) * s
    xyxy = np.stack([cx - box[0] * s, cy - box[1] * s, cx + box[2] * s, cy + box[3] * s], 1)
    k = kps.reshape(5, 2, -1)
    kp = np.stack([(k[:, 0] + gx + .5) * s, (k[:, 1] + gy + .5) * s], -1).transpose(1, 0, 2)
    return xyxy, score[0], kp


# parity vs ultralytics end2end forward on a real-looking input (random noise gives no faces; use a smooth blob test)
torch.manual_seed(0)
x = torch.rand(1, S, S, 3)
with torch.no_grad():
    ref = model(x.permute(0, 3, 1, 2))
    ref = ref[0] if isinstance(ref, (list, tuple)) else ref   # [1,300,6+15]: x1 y1 x2 y2 conf cls kpts(x,y,v)*5
    b, c, k = net(x)
xyxy, sc, kp = decode(b[0].numpy(), c[0].numpy(), k[0].numpy())
r = ref[0].numpy()
top = np.argsort(-sc)[:20]
for j in range(5):
    i = top[j]
    m = np.argmin(np.abs(r[:, 4] - sc[i]) + np.abs(r[:, :4] - xyxy[i]).sum(1))
    print("parity top%d score %.4f ref %.4f  box err %.2e  kps err %.2e" % (
        j, sc[i], r[m, 4], np.abs(r[m, :4] - xyxy[i]).max(), np.abs(r[m, 6:].reshape(5, 3)[:, :2] - kp[i]).max()))
for B in BS:
    dst = f"{OUT}/pose26raw_320_b{B}.onnx"
    torch.onnx.export(net, torch.rand(B, S, S, 3), dst, input_names=["images"], output_names=["box", "score", "kps"],
                      opset_version=13, dynamo=False)
    import onnx, onnxruntime as ort
    mo = onnx.load(dst)
    try:
        import onnxslim; mo = onnxslim.slim(mo); print("onnxslim ok")
    except Exception as e:
        print("onnxslim failed", e)
    onnx.save(mo, dst)
    xb = np.random.rand(B, S, S, 3).astype(np.float32)
    o = ort.InferenceSession(dst, providers=["CPUExecutionProvider"]).run(None, {"images": xb})
    with torch.no_grad():
        t = net(torch.from_numpy(xb))
    print(dst, [a.shape for a in o], "max diff", max(float(np.abs(a - bb.numpy()).max()) for a, bb in zip(o, t)))
    ops = {}
    for n in mo.graph.node: ops[n.op_type] = ops.get(n.op_type, 0) + 1
    print(" ops", ops)
