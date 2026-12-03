"""yolov8n-face (derronqi fork, ultralytics 8.0.134) -> NPU-friendly ONNX:
input `images` NHWC float RGB [0,1] [B,S,S,3]; output `face_output` [B,20,A] = x1,y1,x2,y2 (/S), score, 5 x (kx/S, ky/S, kvis),
every channel in [0,1] so one per-tensor INT8 scale keeps scores (no conf collapse)."""
import sys, os, numpy as np, torch, torch.nn as nn
REPO = sys.argv[1]; W = sys.argv[2]; S = int(sys.argv[3]); out_dir = sys.argv[4]
sys.path.insert(0, REPO)
spec = __import__("importlib.util").util.spec_from_file_location("exp", os.path.join(REPO, "export_yoloV8_face.py"))
exp = __import__("importlib.util").util.module_from_spec(spec); spec.loader.exec_module(exp)
exp.suppress_warnings()
model = exp.yolov8_face_export(W, "cpu")
norm = torch.tensor([1 / S] * 4 + [1.0] + [1 / S, 1 / S, 1.0] * 5).view(1, 20, 1)
class Wrap(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m; s.register_buffer("norm", norm)
    def forward(s, x): return s.m(x.permute(0, 3, 1, 2))[0] * s.norm
w = Wrap(model).eval()
for b in (1, 8):
    x = torch.rand(b, S, S, 3)
    with torch.no_grad(): y = w(x)
    path = os.path.join(out_dir, f"yolov8n_face_p1_{S}_b{b}.onnx")
    torch.onnx.export(w, x, path, input_names=["images"], output_names=["face_output"], opset_version=12, do_constant_folding=True)
    print(path, tuple(y.shape), "range", float(y.min()), float(y.max()))
