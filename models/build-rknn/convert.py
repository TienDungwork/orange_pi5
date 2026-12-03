"""ONNX (the graphs of models/build, cut before the box decode) -> .rknn for the RK3588 NPU (rknn-toolkit2 2.3.2,
same version as librknnrt on the box).

    python convert.py --onnx model.onnx --out model.rknn --calib calib.npy --calib-kind unit \
        [--mean 0 --std 255] [--quant i8|fp16] [--algo normal|mmse|kl_divergence] [--n 200] [--batch 1]

The engine feeds every graph raw RGB bytes (uint8, NHWC) and lets the graph normalise (mean/std baked in here), so:
  * the NHWC float input wrapper of the pi6 graphs (input [B,H,W,3] -> Transpose -> conv) is removed: the RKNN
    graph input is the NCHW tensor behind the Transpose; mean/std map bytes to what the ONNX expects
    (pi6 detectors: [0,1] -> mean 0, std 255; ArcFace: (x-127.5)/127.5 -> mean 127.5, std 127.5);
  * the batch of the ONNX is rewritten to --batch (graphs exported for a fixed B whose reshapes use -1 / B).
Calibration (--calib, stacked .npy as models/build makes them):
  unit     float32 [N,H,W,3] in [0,1] (pi6 detector sets)        u8   uint8 [N,H,W,3] (pi6 fire/smoke set)
  arcface  float32 [N,3,112,112] = (x-127.5)/127.5 (pi6 ArcFace)  glob "dir/*.npy" of uint8 [H,W,3] samples
Each sample is written as uint8 [1,3,H,W] .npy (raw bytes, before mean/std) into <out>.calib/ and listed in dataset.txt (what rknn.build reads)."""
import argparse, glob, os, sys

import numpy as np
import onnx
from onnx import helper


def strip_nhwc(src: str, dst: str, batch: int) -> tuple:
    m = onnx.load(src)
    g = m.graph
    inits = {i.name for i in g.initializer}
    ins = [i for i in g.input if i.name not in inits]
    assert len(ins) == 1, "one input expected"
    inp = ins[0]
    dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    first = [n for n in g.node if inp.name in n.input]
    if len(first) == 1 and first[0].op_type == "Transpose" and \
            list(next(a for a in first[0].attribute if a.name == "perm").ints) == [0, 3, 1, 2]:
        t = first[0]
        _, h, w, c = dims
        out = t.output[0]
        for n in g.node:
            for k, x in enumerate(n.input):
                if x == out:
                    n.input[k] = inp.name
        g.node.remove(t)
        nchw = [batch, c, h, w]
    else:
        nchw = [batch] + dims[1:]
    inp.type.tensor_type.shape.ClearField("dim")
    for v in nchw:
        inp.type.tensor_type.shape.dim.add().dim_value = v
    for o in g.output:  # leading batch dim of the outputs
        d = o.type.tensor_type.shape.dim
        if len(d):
            d[0].ClearField("dim_param")
            d[0].dim_value = batch
    # fixed-B reshape targets (exported at B): replace a leading B by the new batch
    for i in g.initializer:
        if i.data_type == onnx.TensorProto.INT64 and len(i.dims) == 1 and 2 <= i.dims[0] <= 5:
            a = onnx.numpy_helper.to_array(i).copy()
            if a[0] == dims[0] and dims[0] != batch and dims[0] > 0:
                a[0] = batch
                i.CopyFrom(onnx.numpy_helper.from_array(a, i.name))
    for n in g.node:
        if n.op_type == "Constant":
            for at in n.attribute:
                if at.name == "value" and at.t.data_type == onnx.TensorProto.INT64 and len(at.t.dims) == 1 \
                        and 2 <= at.t.dims[0] <= 5:
                    a = onnx.numpy_helper.to_array(at.t).copy()
                    if a[0] == dims[0] and dims[0] != batch and dims[0] > 0:
                        a[0] = batch
                        at.t.CopyFrom(onnx.numpy_helper.from_array(a))
    m = onnx.shape_inference.infer_shapes(m)
    onnx.save(m, dst)
    return inp.name, nchw


def calib_samples(spec: str, kind: str, n: int, seed: int = 0):
    if kind == "glob":
        fs = sorted(glob.glob(spec))
        rng = np.random.default_rng(seed)
        for f in (rng.choice(fs, min(n, len(fs)), replace=False) if len(fs) > n else fs):
            yield np.load(f).astype(np.uint8)
        return
    a = np.load(spec, mmap_mode="r")
    idx = np.linspace(0, len(a) - 1, min(n, len(a))).round().astype(int)
    for i in idx:
        x = np.asarray(a[i])
        if kind == "unit":
            yield np.clip(np.rint(x * 255), 0, 255).astype(np.uint8)
        elif kind == "u8":
            yield x.astype(np.uint8)
        elif kind == "arcface":
            yield np.clip(np.rint(x.transpose(1, 2, 0) * 127.5 + 127.5), 0, 255).astype(np.uint8)
        else:
            sys.exit("unknown --calib-kind " + kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", help="stacked .npy, or a glob of per-sample uint8 HWC .npy with --calib-kind glob")
    ap.add_argument("--calib-kind", default="unit", choices=["unit", "u8", "arcface", "glob"])
    ap.add_argument("--mean", type=float, default=0.0)
    ap.add_argument("--std", type=float, default=255.0)
    ap.add_argument("--quant", default="i8", choices=["i8", "fp16"])
    ap.add_argument("--algo", default="normal", choices=["normal", "mmse", "kl_divergence"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--target", default="rk3588")
    ap.add_argument("--hybrid", default="", help="float16 subgraphs, 'in_tensor>out_tensor' comma separated (hybrid quant)")
    a = ap.parse_args()
    from rknn.api import RKNN

    tmp = a.out + ".src.onnx"
    in_name, nchw = strip_nhwc(a.onnx, tmp, a.batch)
    print(f"input {in_name} {nchw}")
    ds = None
    if a.quant == "i8":
        cdir = a.out + ".calib"
        os.makedirs(cdir, exist_ok=True)
        lines = []
        for k, x in enumerate(calib_samples(a.calib, a.calib_kind, a.n)):
            assert x.shape == (nchw[2], nchw[3], 3), (x.shape, nchw)
            p = os.path.abspath(os.path.join(cdir, f"{k:04d}.npy"))
            np.save(p, x.transpose(2, 0, 1)[None])  # raw bytes as the ONNX input layout [1,3,H,W]
            lines.append(p)
        ds = os.path.abspath(os.path.join(cdir, "dataset.txt"))
        open(ds, "w").write("\n".join(lines) + "\n")
        print(f"calibration: {len(lines)} samples")
    r = RKNN(verbose=False)
    r.config(mean_values=[[a.mean] * 3], std_values=[[a.std] * 3], target_platform=a.target,
             quantized_algorithm=a.algo, quantized_dtype="w8a8", optimization_level=3)
    assert r.load_onnx(model=tmp) == 0, "load_onnx"
    if a.hybrid and a.quant == "i8":
        # hybrid quantisation: the listed subgraphs stay float16 (e.g. a class branch whose low scores INT8 loses)
        pairs = [x.split(">") for x in a.hybrid.split(",")]
        cwd = os.getcwd()
        os.chdir(os.path.dirname(os.path.abspath(tmp)))
        try:
            assert r.hybrid_quantization_step1(dataset=ds, proposal=False, custom_hybrid=pairs) == 0, "hybrid step1"
            base = os.path.splitext(os.path.basename(tmp))[0]
            r.release()
            r = RKNN(verbose=False)
            assert r.hybrid_quantization_step2(model_input=base + ".model", data_input=base + ".data",
                                               model_quantization_cfg=base + ".quantization.cfg") == 0, "hybrid step2"
        finally:
            os.chdir(cwd)
    else:
        assert r.build(do_quantization=a.quant == "i8", dataset=ds, rknn_batch_size=None) == 0, "build"
    assert r.export_rknn(a.out) == 0, "export"
    r.release()
    print("OK", a.out, os.path.getsize(a.out))


if __name__ == "__main__":
    main()
