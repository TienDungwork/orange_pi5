"""NPU vs FP32 parity of a .rknn graph, in two steps (the toolkit host has onnxruntime, the box has the NPU).

  host:  python parity.py ref  <out.rknn.src.onnx> <calib .npy (stacked, like convert.py)> <kind> <ref.npz> [N=24]
         -> ref.npz: inputs (uint8 NHWC) + FP32 outputs of the ONNX actually converted (mean/std applied here)
  box:   python3 parity.py run <model.rknn> <ref.npz> [mean std]
         -> per output: cosine and max |d| of the NPU result (rknnlite, dequantised) vs FP32

Samples are taken from the far end of the calibration file (convert.py takes evenly spaced ones), so most were
not seen by the quantiser."""
import sys

import numpy as np


def ref(onnx_path, calib, kind, out, n=24):
    import onnxruntime as ort
    a = np.load(calib, mmap_mode="r")
    idx = np.arange(len(a) - 1, -1, -max(1, len(a) // (3 * n)))[:n]
    xs = []
    for i in idx:
        x = np.asarray(a[i])
        if kind == "unit":
            x = np.clip(np.rint(x * 255), 0, 255).astype(np.uint8)
        elif kind == "arcface":
            x = np.clip(np.rint(x.transpose(1, 2, 0) * 127.5 + 127.5), 0, 255).astype(np.uint8)
        xs.append(x.astype(np.uint8))
    X = np.stack(xs)
    mean = 127.5 if kind == "arcface" else 0.0
    std = 127.5 if kind == "arcface" else 255.0
    s = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    nm = s.get_inputs()[0].name
    outs = [[] for _ in s.get_outputs()]
    for x in X:
        y = s.run(None, {nm: ((x.astype(np.float32) - mean) / std).transpose(2, 0, 1)[None]})
        for k, v in enumerate(y):
            outs[k].append(v[0])
    np.savez(out, X=X, **{f"o{k}": np.stack(v) for k, v in enumerate(outs)})
    print("ref", out, X.shape, [np.stack(v).shape for v in outs])


def run(model, refp):
    from rknnlite.api import RKNNLite
    R = np.load(refp)
    X = R["X"]
    r = RKNNLite(verbose=False)
    assert r.load_rknn(model) == 0
    assert r.init_runtime(core_mask=RKNNLite.NPU_CORE_0) == 0
    ys = []
    for x in X:
        ys.append(r.inference(inputs=[x[None]], data_format=["nhwc"]))
    r.release()
    k = 0
    while f"o{k}" in R:
        ref = R[f"o{k}"].reshape(len(X), -1).astype(np.float64)
        got = np.stack([y[k].reshape(-1) for y in ys]).astype(np.float64)
        cos = (ref * got).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(got, axis=1) + 1e-12)
        print(f"out{k} {R[f'o{k}'].shape[1:]}: cosine mean {cos.mean():.4f} min {cos.min():.4f}  "
              f"max|d| {np.abs(ref - got).max():.3f}  ref range [{ref.min():.2f},{ref.max():.2f}]")
        if ref.min() >= 0 and ref.max() <= 1:  # scores: what a 0.3 threshold sees
            pos, hit = ref >= 0.3, got >= 0.3
            print(f"      scores >= 0.3: FP32 {pos.sum()}, NPU {hit.sum()}, both {(pos & hit).sum()}; "
                  f"|d| on FP32 positives mean {np.abs(ref - got)[pos].mean() if pos.any() else 0:.3f}")
        k += 1


if __name__ == "__main__":
    if sys.argv[1] == "ref":
        ref(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 24)
    else:
        run(sys.argv[2], sys.argv[3])
