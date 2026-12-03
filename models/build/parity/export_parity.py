#!/usr/bin/env python3
"""Export the vehicle-deepstream (server_aioc) checkpoints to NPU ONNX graphs in the layouts the box engine decodes.

Checkpoints (D:/Downloads/model/model, scanned first with a pickle-opcode lister: only torch / ultralytics / numpy /
collections globals, nothing else is called while loading):
  vehicle/general/vehicle_n_best.pt                YOLO11n det, 4 classes (bus car motobike truck)
  vehicle/general/digit_e201_yl11s.pt              YOLO11s det, 36 classes (0-9 A-Z)
  vehicle/general/keypoint_plate_yolo11n_320.pt    YOLO11n-pose, 1 class, 4 kpts (TL TR BR BL)
  vehicle/violation/helmet_yolo26n_*.pt            YOLO26n det end2end (one2one head, reg_max 1): helmet no_helmet unk
  vehicle/violation/helmet_overload_yolo11n_320.pt YOLO11n det: helmet no_helmet unk
  vehicle/violation/bad_good_bike_b0.pt            EfficientNet-B0 classifier: bad good unk
  vehicle/att/{brand,color,seat}_b0_last.pt        EfficientNet-B0 classifiers, merged into one graph (3 outputs)

Graph layouts (input `images` float32 NHWC [1,H,W,3] RGB in [0,1] -> Transpose; models/build-rknn/convert.py drops
the Transpose and bakes mean 0 / std 255 so the runtime feeds raw RGB bytes):
  det (yolo11_dfl_int8): box [1,64,A] raw DFL logits (side*16+bin) + cls [1,nc,A] sigmoid, strides 8/16/32
  det26 (yolo26_det, new): box [1,4,A] one2one raw l,t,r,b distances in strides (no DFL) + cls [1,nc,A] sigmoid
  pose (yolo11_pose_kpt4, as the pi5 ALPR kpt_plate_320 graph): per stride 8/16/32: box [1,64,h,w], conf [1,1,h,w]
      sigmoid, kpt [1,12,h,w] raw (x, y, vis per corner)
  cls (classify): logits [1,C] per head (no softmax); ImageNet mean/std inside the graph
Every export is checked against the checkpoint's own PyTorch output.

usage (Windows, uv):
  uv run --no-project --with ultralytics --with onnx --with onnxruntime --with onnxslim python -I export_parity.py \
      D:/Downloads/model/model OUTDIR
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vehicle_det"))
import export_vehicle as ev  # noqa: E402  (det DFL cut + parity vs ultralytics)

from ultralytics.nn.modules.block import C2f  # noqa: E402
from ultralytics.nn.modules.head import Pose  # noqa: E402


def slim(path: Path) -> None:
    try:
        import onnxslim
        onnx.save(onnxslim.slim(onnx.load(str(path))), str(path))
    except Exception as e:  # keep the plain export
        print("  onnxslim skipped:", e)


def load_yolo(weights: Path):
    ck = torch.load(str(weights), map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"]).float().eval()
    for p in model.parameters():
        p.requires_grad = False
    model.fuse()
    for m in model.modules():
        if isinstance(m, C2f):
            m.forward = m.forward_split
    return model


def backbone_run(model, x):
    """the model up to (not including) the head; returns the head's input feature maps"""
    y = []
    for m in model.model[:-1]:
        if m.f != -1:
            x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        x = m(x)
        y.append(x if m.i in model.save else None)
    head = model.model[-1]
    return [y[j] for j in head.f]


def grid(h, w, strides):
    out = []
    for s in strides:
        gy, gx = np.mgrid[:h // s, :w // s]
        out.append(np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, s)], 1))
    return np.concatenate(out).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------- det26
def export_det26(weights: Path, s: int, out: Path) -> None:
    """YOLO26 det (reg_max 1, no DFL). end2end checkpoints: the one2one head (NMS-free); otherwise the plain head
    (the box applies NMS). Either way box [1,4,A] raw l,t,r,b in strides + cls [1,nc,A] sigmoid."""
    model = load_yolo(weights)
    head = model.model[-1]
    assert head.reg_max == 1, head.reg_max
    e2e = bool(getattr(head, "end2end", False))
    cv2, cv3 = (head.one2one_cv2, head.one2one_cv3) if e2e else (head.cv2, head.cv3)
    strides = tuple(int(v) for v in head.stride)
    nc = head.nc

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model

        def forward(self, x):
            f = backbone_run(self.m, x.permute(0, 3, 1, 2))
            bs = f[0].shape[0]
            box = torch.cat([cv2[i](f[i]).view(bs, 4, -1) for i in range(head.nl)], 2)
            cls = torch.cat([cv3[i](f[i]).view(bs, nc, -1) for i in range(head.nl)], 2).sigmoid()
            return box, cls

    net = Net().eval()
    torch.manual_seed(0)
    x = torch.rand(1, s, s, 3)
    with torch.no_grad():
        ref = model(x.permute(0, 3, 1, 2))
        ref = (ref[0] if isinstance(ref, (list, tuple)) else ref)[0].numpy()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net, x, str(out), opset_version=13, input_names=["images"], output_names=["box", "cls"],
                      dynamo=False)
    slim(out)
    box, cls = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"images": x.numpy()})
    g = grid(s, s, strides)
    cx, cy, st = (g[:, 0] + .5) * g[:, 2], (g[:, 1] + .5) * g[:, 2], g[:, 2]
    b = box[0]
    xyxy = np.stack([cx - b[0] * st, cy - b[1] * st, cx + b[2] * st, cy + b[3] * st], 1)
    if e2e:  # ref [300, 6] x1 y1 x2 y2 conf cls: match the top cells
        sc, ci = cls[0].max(0), cls[0].argmax(0)
        errs = []
        for i in np.argsort(-sc)[:10]:
            m = np.argmin(np.abs(ref[:, 4] - sc[i]) + np.abs(ref[:, :4] - xyxy[i]).sum(1))
            errs.append((abs(ref[m, 4] - sc[i]), np.abs(ref[m, :4] - xyxy[i]).max(), int(ref[m, 5]) == int(ci[i])))
        e_sc, e_box = max(e[0] for e in errs), max(e[1] for e in errs)
        assert all(e[2] for e in errs), errs
    else:  # ref [4+nc, A] xywh px + scores, anchor order = ours
        xywh = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2,
                         xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]])
        e_box, e_sc = np.abs(xywh - ref[:4]).max(), np.abs(cls[0] - ref[4:]).max()
    assert e_sc < 1e-4 and e_box < 1e-2, (e_sc, e_box)
    print(f"OK {out.name}: box {box.shape} cls {cls.shape} strides {strides} nc {nc} end2end {e2e}; parity: "
          f"score {e_sc:.1e} box {e_box:.1e} px")


# ----------------------------------------------------------------------------------------------------------------- pose
def export_pose(weights: Path, s: int, out: Path) -> None:
    model = load_yolo(weights)
    head = model.model[-1]
    assert isinstance(head, Pose) and tuple(head.kpt_shape) == (4, 3) and head.nc == 1, head.kpt_shape
    strides = tuple(int(v) for v in head.stride)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model

        def forward(self, x):
            f = backbone_run(self.m, x.permute(0, 3, 1, 2))
            outs = []
            for i in range(head.nl):
                outs += [head.cv2[i](f[i]), head.cv3[i](f[i]).sigmoid(), head.cv4[i](f[i])]
            return tuple(outs)

    net = Net().eval()
    torch.manual_seed(0)
    x = torch.rand(1, s, s, 3)
    with torch.no_grad():
        ref = model(x.permute(0, 3, 1, 2))
        ref = (ref[0] if isinstance(ref, (list, tuple)) else ref)[0].numpy()  # [5+12, A]: xywh conf kpts
    names = [f"{k}{st}" for st in strides for k in ("box", "conf", "kpt")]
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net, x, str(out), opset_version=12, input_names=["images"], output_names=names, dynamo=False)
    slim(out)
    o = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"images": x.numpy()})
    conf = np.concatenate([o[3 * i + 1].reshape(-1) for i in range(head.nl)])
    kpt = np.concatenate([o[3 * i + 2].reshape(12, -1) for i in range(head.nl)], 1)
    g = grid(s, s, strides)
    kx = (kpt[0::3] * 2 + g[:, 0]) * g[:, 2]
    ky = (kpt[1::3] * 2 + g[:, 1]) * g[:, 2]
    i = int(conf.argmax())
    rk = ref[5:].reshape(4, 3, -1)
    e_conf = np.abs(ref[4] - conf).max()
    e_k = max(np.abs(rk[:, 0, i] - kx[:, i]).max(), np.abs(rk[:, 1, i] - ky[:, i]).max())
    assert e_conf < 1e-4 and e_k < 1e-2, (e_conf, e_k)
    print(f"OK {out.name}: {[a.shape for a in o]}; parity: conf {e_conf:.1e}, best-cell kpts {e_k:.1e} px")


# ------------------------------------------------------------------------------------------------------------ classify
def load_b0(weights: Path):
    from torchvision.models import efficientnet_b0
    ck = torch.load(str(weights), map_location="cpu", weights_only=False)
    assert ck.get("model_name") == "efficientnet_b0", ck.get("model_name")
    names = list(ck["class_names"])
    net = efficientnet_b0(weights=None)
    net.classifier[1] = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.classifier[1].in_features, len(names)))
    net.load_state_dict(ck["model_state_dict"])
    info = ck.get("transform_info", {})
    size = tuple(info.get("image_size", (240, 240)))
    mean = info.get("normalize_mean", [0.485, 0.456, 0.406])
    std = info.get("normalize_std", [0.229, 0.224, 0.225])
    return net.eval(), names, size, mean, std


def export_classify(weights: list, heads: list, out: Path) -> list:
    loaded = [load_b0(w) for w in weights]
    size, mean, std = loaded[0][2], loaded[0][3], loaded[0][4]
    assert all(m[2] == size and m[3] == mean and m[4] == std for m in loaded), "different input size / normalisation"

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.nets = nn.ModuleList(m[0] for m in loaded)
            self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

        def forward(self, x):
            x = (x.permute(0, 3, 1, 2) - self.mean) / self.std
            return tuple(n(x) for n in self.nets)

    net = Net().eval()
    h, w = size
    x = torch.rand(1, h, w, 3)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net, x, str(out), opset_version=13, input_names=["images"], output_names=heads, dynamo=False)
    slim(out)
    o = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"images": x.numpy()})
    with torch.no_grad():
        xr = (x.permute(0, 3, 1, 2) - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)
        ref = [m[0](xr).numpy() for m in loaded]
    # relative: random input gives logits in the thousands, where float32 rounding alone is ~0.1-1
    e = max(float(np.abs(a - b).max() / max(1.0, np.abs(b).max())) for a, b in zip(o, ref))
    assert e < 1e-3 and all((a.argmax(1) == b.argmax(1)).all() for a, b in zip(o, ref)), e
    labels = [m[1] for m in loaded]
    print(f"OK {out.name}: {h}x{w} heads {heads} classes {[len(n) for n in labels]}; parity {e:.1e}")
    for hd, n in zip(heads, labels):
        print(f"  {hd}: {n}")
    return labels


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    only = set(sys.argv[3:])
    want = lambda k: not only or k in only  # noqa: E731
    gen, att, vio = src / "vehicle/general", src / "vehicle/att", src / "vehicle/violation"
    if want("vehicle"):
        for w, h in ((416, 256), (640, 384), (640, 640)):
            ev.export(gen / "vehicle_n_best.pt", h, w, 1, dst / f"veh4c_{w}x{h}_b1.onnx",
                      order=["car", "motobike", "bus", "truck"])
    if want("digit"):
        ev.export(gen / "digit_e201_yl11s.pt", 320, 320, 1, dst / "digit_yl11s_320_b1.onnx")
    if want("kpt"):
        export_pose(gen / "keypoint_plate_yolo11n_320.pt", 320, dst / "kpt_plate_aioc_320_b1.onnx")
    if want("helmet26"):
        export_det26(next(vio.glob("helmet_yolo26n_*.pt")), 320, dst / "helmet_y26n_320_b1.onnx")
    if want("helmet11"):
        ev.export(vio / "helmet_overload_yolo11n_320.pt", 320, 320, 1, dst / "helmet_y11n_320_b1.onnx")
    if want("bike"):
        export_classify([vio / "bad_good_bike_b0.pt"], ["bike"], dst / "bike_b0_240_b1.onnx")
    if want("attr"):
        export_classify([att / "brand_b0_last.pt", att / "color_b0_last.pt", att / "seat_b0_last.pt"],
                        ["brand", "color", "seat"], dst / "attr_b0_240_b1.onnx")


if __name__ == "__main__":
    main()
