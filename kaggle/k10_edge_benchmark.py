# =============================================================================
# k10  CPU efficiency benchmark for the paper (Section 9 / Table 10)
# -----------------------------------------------------------------------------
# Kaggle: Notebook -> Settings -> Accelerator: None (CPU). No dataset needed.
# Paste this whole file into one cell and run (about 10-20 min).
#
# One CSI-Bench window [1, 1, 56, 500], batch 1, fp32, the input transform
# included in every timed forward pass. Weights are random: latency and FLOPs
# do not depend on trained values, so no checkpoints are needed.
#
# Per model:
#   params, size_fp32_kb (state_dict), size_int8_kb (1 byte per parameter)
#   MFLOPs        all ops incl. attention (torch FlopCounterMode, fast path off);
#                 LSTM models: 2 x MACs from the layer formula (FlopCounter misses LSTM)
#   MMACs_hook    Conv/Linear/LSTM MACs (same counter as the earlier c18 table)
#   lat_{1,2,4}thr_ms   median latency; models are interleaved over ROUNDS rounds
#                 and the lowest round median is reported (p95 of that round too)
#   lat_int8_1thr_ms    dynamic int8 (Linear/LSTM layers), 1 thread
# Datasets: CSI-Bench window [1,1,56,500], 5 classes (all models) and
#           MM-Fi window [1,3,114,500], 27 classes (CNN_w8, ResNet-18, transforms).
#           Both run in the same session, so the numbers are comparable.
#           To run only one, set RUN_DATASETS below, e.g. ["mmfi"].
# Outputs: /kaggle/working/edge_benchmark_k10/{edge_k10_csibench.csv, edge_k10_mmfi.csv, hardware.json}
# =============================================================================
import io, json, os, platform, random, subprocess, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

C, K, T, NC = 1, 56, 500, 5            # set per dataset in main(); models read these when built
DATASETS = {
    "csibench": {"shape": (1, 56, 500, 5), "models": None},          # None = all models
    "mmfi":     {"shape": (3, 114, 500, 27),
                 "models": ["CNN_w8 / CNN_w8_robust (sc_z)", "ResNet-18 (sc_z)",
                            "sc_z transform only", "global-z transform only"]},
}
RUN_DATASETS = ["csibench", "mmfi"]
ROUNDS = int(os.environ.get("ROUNDS", 7))
WARMUP, RUNS = 20, 100
THREADS = [1, 2, 4]
OUT_DIR = "/kaggle/working/edge_benchmark_k10" if os.path.isdir("/kaggle/working") else "./edge_benchmark_k10"
SCZ_EPS = 1e-2


# ----------------------------------------------------------------------------- transforms
def sc_z(x, eps=SCZ_EPS):
    return (x - x.mean(dim=3, keepdim=True)) / (x.std(dim=3, keepdim=True) + eps)


def global_z(x):
    return (x - x.mean(dim=(1, 2, 3), keepdim=True)) / (x.std(dim=(1, 2, 3), keepdim=True) + 1e-6)


class Transform(nn.Module):
    def __init__(self, fn, model=None):
        super().__init__()
        self.fn, self.model = fn, model

    def forward(self, x):
        x = self.fn(x)
        return x if self.model is None else self.model(x)


# ----------------------------------------------------------------------------- our models (c18)
class Gate(nn.Module):
    def __init__(self, k, mode, hidden=8):
        super().__init__()
        self.mode = mode
        self.fc1 = nn.Linear(k * (2 if mode == "motion" else 1), hidden)
        self.fc2 = nn.Linear(hidden, k)

    def forward(self, x):
        b, c, k, t = x.shape
        if self.mode == "mean":
            s = x.mean(dim=(1, 3))
        else:
            sd = x.std(dim=3).mean(1)
            dd = (x[..., 1:] - x[..., :-1]).std(dim=3).mean(1)
            s = torch.cat([torch.log(sd + 1e-4), torch.log(dd + 1e-4)], 1)
            s = s - s.mean(1, keepdim=True)
        return x * torch.sigmoid(self.fc2(F.gelu(self.fc1(s)))).view(b, 1, k, 1)


class SEBlock1D(nn.Module):
    def __init__(self, f, r=4):
        super().__init__()
        h = max(4, f // r)
        self.fc1, self.fc2 = nn.Linear(f, h), nn.Linear(h, f)

    def forward(self, x):
        return x * torch.sigmoid(self.fc2(F.gelu(self.fc1(x.mean(1))))).unsqueeze(1)


class GatedLSTM(nn.Module):
    def __init__(self, gate_mode, hidden=64):
        super().__init__()
        self.gate = Gate(K, gate_mode)
        self.input_proj = nn.Sequential(nn.Linear(C * K, 32), nn.GELU(), nn.Dropout(0.2))
        self.lstm = nn.LSTM(32, hidden, batch_first=True, bidirectional=True)
        self.se = SEBlock1D(2 * hidden)
        self.classifier = nn.Sequential(nn.Linear(4 * hidden, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, NC))

    def forward(self, x):
        b, c, k, t = x.shape
        h, _ = self.lstm(self.input_proj(self.gate(x).permute(0, 3, 1, 2).reshape(b, t, c * k)))
        h = self.se(h)
        return self.classifier(torch.cat([h.mean(1), h.max(1).values], 1))


class SmallCNN(nn.Module):
    def __init__(self, w):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, (3, 5), padding=(1, 2), bias=False), nn.BatchNorm2d(o), nn.GELU())

        self.encoder = nn.Sequential(block(C, w), nn.MaxPool2d((2, 2)), block(w, 2 * w), nn.MaxPool2d((2, 4)),
                                     block(2 * w, 4 * w), nn.MaxPool2d((2, 4)), block(4 * w, 8 * w))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Linear(8 * w, 4 * w), nn.GELU(), nn.Dropout(0.2), nn.Linear(4 * w, NC))

    def forward(self, x):
        return self.classifier(self.pool(self.encoder(x)).flatten(1))


# ----------------------------------------------------------------------------- leaderboard models (k03/c22)
D_MODEL, N_HEADS, FF_DIM, ATTN_DROPOUT, DROPOUT = 128, 4, 256, 0.1, 0.2
TF_LAYERS, TF_TIME_PATCH = 4, 10
VIT_LAYERS, VIT_PATCH = 6, (8, 25)


class BasicBlock(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o)
        self.c2, self.b2 = nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o)
        self.down = (nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
                     if stride != 1 or i != o else nn.Identity())

    def forward(self, x):
        return torch.relu(self.b2(self.c2(torch.relu(self.b1(self.c1(x))))) + self.down(x))


class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(C, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                  nn.MaxPool2d(3, 2, 1))
        layers, i = [], 64
        for o, s in [(64, 1), (128, 2), (256, 2), (512, 2)]:
            layers += [BasicBlock(i, o, s), BasicBlock(o, o, 1)]
            i = o
        self.layers, self.pool = nn.Sequential(*layers), nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, NC)

    def forward(self, x):
        return self.fc(self.pool(self.layers(self.stem(x))).flatten(1))


def _encoder(layers):
    layer = nn.TransformerEncoderLayer(D_MODEL, N_HEADS, FF_DIM, ATTN_DROPOUT, activation="gelu",
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class _TokenClassifier(nn.Module):
    def __init__(self, n_tokens, layers):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, D_MODEL))
        self.pos = nn.Parameter(torch.randn(1, n_tokens + 1, D_MODEL) * 0.02)
        self.encoder, self.norm = _encoder(layers), nn.LayerNorm(D_MODEL)
        self.head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(D_MODEL, NC))

    def classify(self, tok):
        tok = torch.cat([self.cls.expand(tok.shape[0], -1, -1), tok], 1) + self.pos
        return self.head(self.norm(self.encoder(tok))[:, 0])


class Transformer(_TokenClassifier):
    def __init__(self):
        super().__init__(T // TF_TIME_PATCH, TF_LAYERS)
        self.p = TF_TIME_PATCH
        self.embed = nn.Linear(C * K * self.p, D_MODEL)

    def forward(self, x):
        b, c, k, t = x.shape
        t = (t // self.p) * self.p
        x = x[..., :t].reshape(b, c, k, t // self.p, self.p).permute(0, 3, 1, 2, 4).reshape(b, t // self.p, -1)
        return self.classify(self.embed(x))


class ViT(_TokenClassifier):
    def __init__(self):
        pk, pt = VIT_PATCH
        super().__init__((K // pk) * (T // pt), VIT_LAYERS)
        self.embed = nn.Conv2d(C, D_MODEL, kernel_size=VIT_PATCH, stride=VIT_PATCH)

    def forward(self, x):
        return self.classify(self.embed(x).flatten(2).transpose(1, 2))


MODELS = {
    # name in table                     : builder (transform included)
    "BiLSTM global-z (conference)":       lambda: Transform(global_z, GatedLSTM("mean")),
    "BiLSTM sc_z + motion gate (R1)":     lambda: Transform(sc_z, GatedLSTM("motion")),
    "CNN_w8 / CNN_w8_robust (sc_z)":      lambda: Transform(sc_z, SmallCNN(8)),
    "CNN_w16 (sc_z)":                     lambda: Transform(sc_z, SmallCNN(16)),
    "CNN_w32 (sc_z)":                     lambda: Transform(sc_z, SmallCNN(32)),
    "ResNet-18 (sc_z)":                   lambda: Transform(sc_z, ResNet18()),
    "Transformer (sc_z)":                 lambda: Transform(sc_z, Transformer()),
    "ViT (sc_z)":                         lambda: Transform(sc_z, ViT()),
    "sc_z transform only":                lambda: Transform(sc_z),
    "global-z transform only":            lambda: Transform(global_z),
}


# ----------------------------------------------------------------------------- measurements
def hook_mmacs(model, x):
    macs = [0]

    def conv(m, i, o):
        macs[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def lin(m, i, o):
        macs[0] += (i[0].numel() // m.in_features) * m.in_features * m.out_features

    def lstm(m, i, o):
        xi = i[0]
        steps, batch = (xi.shape[1], xi.shape[0]) if m.batch_first else (xi.shape[0], xi.shape[1])
        dirs, h = (2 if m.bidirectional else 1), m.hidden_size
        tot = sum(dirs * 4 * h * ((m.input_size if l == 0 else h * dirs) + h) for l in range(m.num_layers))
        macs[0] += tot * steps * batch

    hs = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hs.append(m.register_forward_hook(conv))
        elif isinstance(m, nn.Linear):
            hs.append(m.register_forward_hook(lin))
        elif isinstance(m, nn.LSTM):
            hs.append(m.register_forward_hook(lstm))
    with torch.no_grad():
        model(x)
    for h in hs:
        h.remove()
    return macs[0] / 1e6


def total_mflops(model, x):
    # train() switches off the fused transformer fast path, which FlopCounterMode cannot see;
    # dropout/BN mode does not change the FLOP count. no_grad: forward only.
    model.train()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    model.eval()
    fl = fc.get_total_flops() / 1e6
    if any(isinstance(m, nn.LSTM) for m in model.modules()):
        fl = max(fl, 2 * hook_mmacs(model, x))      # FlopCounterMode does not count the CPU LSTM kernel
    if not any(True for _ in model.parameters()):
        fl = 5 * x.numel() / 1e6                     # transform only: ~5 elementwise ops per value
    return fl


def state_kb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1024


@torch.no_grad()
def one_round(model, x):
    for _ in range(WARMUP):
        model(x)
    ts = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        model(x)
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 95))


def cpu_info():
    try:
        return subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    except Exception:
        return platform.processor()


def bench(name_ds, threads):
    global C, K, T, NC
    C, K, T, NC = DATASETS[name_ds]["shape"]
    wanted = DATASETS[name_ds]["models"] or list(MODELS)
    print(f"\n===== {name_ds}: input [1, {C}, {K}, {T}], {NC} classes =====", flush=True)
    torch.set_num_threads(1)
    x = torch.randn(1, C, K, T)
    models, rows = {}, {}
    for name in wanted:
        torch.manual_seed(0)
        m = MODELS[name]().eval()
        params = sum(p.numel() for p in m.parameters())
        rows[name] = {"dataset": name_ds, "input": f"{C}x{K}x{T}", "model": name, "params": params,
                      "size_fp32_kb": state_kb(m) if params else 0.0,
                      "size_int8_kb": params / 1024,
                      "MFLOPs": total_mflops(m, x),
                      "MMACs_hook": hook_mmacs(m, x)}
        models[name] = m
        print(f"{name:<34s} params {params:>11,} | {rows[name]['MFLOPs']:9.1f} MFLOPs", flush=True)

    lat = {(n, t): [] for n in models for t in threads}
    for r in range(ROUNDS):
        for t in threads:
            torch.set_num_threads(t)
            order = list(models)
            random.Random(100 * r + t).shuffle(order)
            for n in order:
                lat[(n, t)].append(one_round(models[n], x))
        print(f"round {r + 1}/{ROUNDS} done", flush=True)
    for n in models:
        for t in threads:
            meds = [a for a, _ in lat[(n, t)]]
            j = int(np.argmin(meds))
            rows[n][f"lat_{t}thr_ms"] = meds[j]
            rows[n][f"lat_{t}thr_p95_ms"] = lat[(n, t)][j][1]
            rows[n][f"lat_{t}thr_ms_median_rounds"] = float(np.median(meds))

    # dynamic int8 (Linear/LSTM only; convolutions stay fp32), 1 thread
    torch.set_num_threads(1)
    for n, m in models.items():
        if rows[n]["params"] == 0:
            continue
        try:
            qm = torch.ao.quantization.quantize_dynamic(m, {nn.Linear, nn.LSTM}, dtype=torch.qint8)
            rows[n]["lat_int8_1thr_ms"] = min(one_round(qm, x)[0] for _ in range(3))
        except Exception as e:
            print("int8 failed:", n, e)

    df = pd.DataFrame(list(rows.values()))
    pd.set_option("display.width", 250)
    print(df.round(2).to_string(index=False))
    df.round(3).to_csv(os.path.join(OUT_DIR, f"edge_k10_{name_ds}.csv"), index=False)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    info = cpu_info()
    print(info)
    print(f"torch {torch.__version__} | os.cpu_count {os.cpu_count()} | {platform.platform()}")
    threads = [t for t in THREADS if t <= (os.cpu_count() or 1)]
    for ds in RUN_DATASETS:
        bench(ds, threads)
    with open(os.path.join(OUT_DIR, "hardware.json"), "w") as f:
        json.dump({"lscpu": info, "torch": torch.__version__, "cpu_count": os.cpu_count(),
                   "platform": platform.platform(), "rounds": ROUNDS, "runs_per_round": RUNS,
                   "warmup": WARMUP, "threads": threads, "datasets": RUN_DATASETS}, f, indent=2)
    print("saved", OUT_DIR)

main()
