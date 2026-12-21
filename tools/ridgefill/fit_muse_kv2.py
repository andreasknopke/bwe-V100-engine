#!/usr/bin/env python3
"""Fit direct K/V RidgeFill projectors for Muse-Glimmer from multi-split captures.

Capture layout (capture_muse_rf2): u32 n, then F16 [n, D] per captured tensor:
  first the split h_S tensors named in --splits, then every global layer input for
  global layers >= 16 ([L,L,L,G] pattern: 19,23,...,51).
Each split S gets its own projector: X = h_S, targets = K(attn_k_norm applied) and V of
every global layer g >= S, computed from the captured layer-g input with the GGUF weights.
"""
import argparse, glob, os, time
import numpy as np
import torch
import gguf
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--chunks", default="/home/andre/rf_capture2")
ap.add_argument("--model", default="/home/andre/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
ap.add_argument("--splits", default="16,24,28")
ap.add_argument("--n-layer", type=int, default=52)
ap.add_argument("--n-embd", type=int, default=6656)
ap.add_argument("--n-kv", type=int, default=256)
ap.add_argument("--val-mod", type=int, default=10)
ap.add_argument("--lambdas", default="0.01,0.03,0.1,0.3,1.0,3.0")
ap.add_argument("--out-prefix", default="/home/andre/models/ridgefill-projector-muse-q4-kv")
ap.add_argument("--max-chunks", type=int, default=0)
args = ap.parse_args()

D = args.n_embd
KV = args.n_kv
NL = KV * 2
splits = [int(x) for x in args.splits.split(",")]
globals_all = [il for il in range(args.n_layer) if il % 4 == 3]  # 3,7,...,51
globals_all = [g for g in globals_all if g >= min(splits)]       # captured: those >= min split (19..51)
cap_layers = splits + globals_all
print("captured layers:", cap_layers)

files = sorted(glob.glob(os.path.join(args.chunks, "chunk_*.bin")))
if args.max_chunks:
    files = files[: args.max_chunks]
print("chunks:", len(files))
if not files:
    raise SystemExit("no chunks")
# the capture writes F16 per tensor
row_bytes = 2
rec_bytes = 4 + len(cap_layers) * 2048 * D * row_bytes  # informational only

val_files = [f for i, f in enumerate(files) if i % args.val_mod == args.val_mod - 1]
train_files = [f for f in files if f not in set(val_files)]
print("train chunks", len(train_files), "val chunks", len(val_files))

torch.set_num_threads(12)
dev = torch.device("cuda")

reader = gguf.GGUFReader(args.model)
tensors = {t.name: t for t in reader.tensors}

def get_tensor(name, shape):
    t = tensors[name]
    d = gguf.quants.dequantize(t.data, t.tensor_type)
    return torch.from_numpy(np.ascontiguousarray(d.reshape(shape)).copy()).to(dev)

eps = 1e-5
norm_w, k_w, v_w, kn_w = {}, {}, {}, {}
for il in globals_all:
    norm_w[il] = get_tensor(f"blk.{il}.attn_norm.weight", (D,))
    k_w[il] = get_tensor(f"blk.{il}.attn_k.weight", (KV, D))
    v_w[il] = get_tensor(f"blk.{il}.attn_v.weight", (KV, D))
    kn_w[il] = get_tensor(f"blk.{il}.attn_k_norm.weight", (128,))
head_dim = kn_w[globals_all[0]].shape[0]
n_head_kv = KV // head_dim
print("head_dim", head_dim, "n_head_kv", n_head_kv)
del reader


def kv_target(il, x):
    xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * norm_w[il]
    K = xn @ k_w[il].T
    K3 = K.view(K.shape[0], n_head_kv, head_dim)
    K3 = K3 * torch.rsqrt(K3.pow(2).mean(-1, keepdim=True) + eps) * kn_w[il]
    V = xn @ v_w[il].T
    return torch.cat([K3.reshape(K.shape[0], KV), V], dim=1)


def read_chunk(path):
    with open(path, "rb") as f:
        n = int(np.frombuffer(f.read(4), dtype=np.uint32)[0])
        arr = np.fromfile(f, dtype=np.float16)
    arr = arr.reshape(len(cap_layers), n, D).astype(np.float32)
    return arr


def cap_index(layer):
    return cap_layers.index(layer)


# per split accumulators
Sxx = {s: torch.zeros((D, D), dtype=torch.float32, device=dev) for s in splits}
sx = {s: torch.zeros(D, dtype=torch.float64, device=dev) for s in splits}
Sxy = {}
sy = {}
for s in splits:
    for g in globals_all:
        if g >= s:
            Sxy[(s, g)] = torch.zeros((D, NL), dtype=torch.float32, device=dev)
            sy[(s, g)] = torch.zeros(NL, dtype=torch.float64, device=dev)

n_total = 0
t0 = time.time()
for ci, path in enumerate(train_files):
    arr = read_chunk(path)
    n = arr.shape[1]
    xs = {s: torch.from_numpy(arr[cap_index(s)]).to(dev) for s in splits}
    for s in splits:
        Sxx[s] += xs[s].T @ xs[s]
        sx[s] += xs[s].sum(0, dtype=torch.float64)
    for g in globals_all:
        xg = torch.from_numpy(arr[cap_index(g)]).to(dev)
        Y = kv_target(g, xg)
        for s in splits:
            if g >= s:
                Sxy[(s, g)] += xs[s].T @ Y
                sy[(s, g)] += Y.sum(0, dtype=torch.float64)
        del xg, Y
    n_total += n
    del xs, arr
    if ci % 10 == 0 or ci == len(train_files) - 1:
        print(f"train chunk {ci+1}/{len(train_files)} rows={n_total} {time.time()-t0:.1f}s", flush=True)

n = float(n_total)
print("train rows", n_total, "elapsed", round(time.time() - t0, 1), flush=True)

# validation on GPU
val = []
for path in val_files:
    arr = read_chunk(path)
    val.append(arr)
val_rows = sum(a.shape[1] for a in val)
print("val rows", val_rows, flush=True)

lambdas = [float(x) for x in args.lambdas.split(",")]
I = torch.eye(D, dtype=torch.float32, device=dev)


def eval_split(s, W, b):
    gs = [g for g in globals_all if g >= s]
    cos_sum = torch.zeros(len(gs), dtype=torch.float64, device=dev)
    mse = torch.zeros(len(gs), dtype=torch.float64, device=dev)
    yvar = torch.zeros(len(gs), dtype=torch.float64, device=dev)
    for arr in val:
        X = torch.from_numpy(arr[cap_index(s)]).to(dev)
        for k, g in enumerate(gs):
            xg = torch.from_numpy(arr[cap_index(g)]).to(dev)
            Y = kv_target(g, xg)
            P = X @ W[k].T + b[k]
            cos_sum[k] += torch.nn.functional.cosine_similarity(P, Y, dim=1).sum(dtype=torch.float64)
            d = P - Y
            mse[k] += (d * d).sum(dtype=torch.float64)
            yvar[k] += ((Y - Y.mean(0)) ** 2).sum(dtype=torch.float64)
            del P, d, Y, xg
        del X
    return (cos_sum / val_rows).cpu().numpy(), (1.0 - mse / yvar).cpu().numpy()


results = {}
for s in splits:
    mux = (sx[s] / n).to(torch.float32)
    Cxx = Sxx[s] / n - torch.outer(mux, mux)
    gs = [g for g in globals_all if g >= s]
    Cxy = []
    muy = []
    for g in gs:
        mug = (sy[(s, g)] / n).to(torch.float32)
        Cxy.append(Sxy[(s, g)] / n - torch.outer(mux, mug))
        muy.append(mug)
    best = None
    for lam in lambdas:
        A = Cxx + lam * I
        L = torch.linalg.cholesky(A)
        W, b = [], []
        for k, g in enumerate(gs):
            Wt = torch.cholesky_solve(Cxy[k], L)  # [D, NL]
            Wk = Wt.T.contiguous()                # [NL, D]
            bk = muy[k] - Wk @ mux
            W.append(Wk)
            b.append(bk)
        cos, r2 = eval_split(s, W, b)
        print(f"split {s} lam {lam:g}: mean_cos {cos.mean():.5f} mean_r2 {r2.mean():.5f} per-layer " +
              " ".join(f"{g}:{c:.4f}" for g, c in zip(gs, cos)), flush=True)
        if best is None or cos.mean() > best[0]:
            best = (cos.mean(), lam, W, b, cos, r2)
    score, lam, W, b, cos, r2 = best
    results[s] = (score, lam, W, b, cos, r2, gs)
    print(f"== split {s}: chosen lambda {lam}, mean val cos {score:.5f}", flush=True)

# write projectors
out_paths = {}
for s in splits:
    score, lam, W, b, cos, r2, gs = results[s]
    out = Path(f"{args.out_prefix}-S{s}.gguf")
    writer = gguf.GGUFWriter(out, "muse-glimmer", use_temp_file=True)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "ridgefill")
    writer.add_uint32("adapter.ridgefill.split", s)
    writer.add_uint32("adapter.ridgefill.n_layer", args.n_layer)
    writer.add_uint32("adapter.ridgefill.n_embd", D)
    writer.add_string("adapter.ridgefill.source_file", f"muse-q4-kv-{n_total}rows-lam{lam:g}")
    qtype = gguf.GGMLQuantizationType.Q8_0
    for k, g in enumerate(gs):
        w = W[k].detach().cpu().numpy().astype(np.float32)
        bk = b[k].detach().cpu().numpy().astype(np.float32)
        wq = gguf.quants.quantize(np.ascontiguousarray(w), qtype)
        writer.add_tensor(f"blk.{g}.ridgefill.weight", wq, raw_dtype=qtype)
        writer.add_tensor(f"blk.{g}.ridgefill.bias", bk)
        print(f"S{s} blk.{g}: cos={cos[k]:.5f} r2={r2[k]:.5f} |w|max={np.abs(w).max():.4g}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=False)
    writer.close()
    out_paths[s] = (str(out), out.stat().st_size)
    print(f"wrote {out} ({out.stat().st_size} bytes) split {s} lambda {lam}")
print("done:", out_paths)
