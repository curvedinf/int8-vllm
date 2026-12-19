#!/usr/bin/env python3
"""GEMM throughput on the serving stack (torch 2.13 + bundled ROCm, aiter CK)
at the Muse Glimmer 1.5 TP4 shapes, with clock/power telemetry.

Kinds:
  ck      aiter.gemm_a8w8_CK   x_q[M,K] i8 x w_q[N,K] i8, per-token x per-channel scales
  lt      torch._int_mm       x_q[M,K] i8 x w_q[N,K].t()  -> i32 (hipBLASLt, gfx908 I8 kernels)
  mm_bf16 torch.mm            x[M,K] bf16 x w[N,K].t()
  mm_fp16 torch.mm            x[M,K] f16  x w[N,K].t()
Each timed run: 0.6 s idle, 0.15 s warm-up, 0.5 s timed loop replayed from a CUDA
graph; median of 3. Telemetry: rocm_smi sampled in-process every 10 ms.
"""
import ctypes, os, sys, time, math, threading, statistics, json

GPU = int(os.environ.get("ROCR_VISIBLE_DEVICES", "0").split(",")[0])
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"gemm_gpu{GPU}.log")
log = open(OUT, "a")

def emit(s=""):
    print(s, flush=True); log.write(s + "\n"); log.flush()
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, "reconfigure") else None

# ---- telemetry ----
rsmi = ctypes.CDLL("/opt/rocm/lib/librocm_smi64.so")
rsmi.rsmi_init.argtypes = [ctypes.c_uint64]; rsmi.rsmi_init.restype = ctypes.c_int
rsmi.rsmi_num_monitor_devices.argtypes = [ctypes.POINTER(ctypes.c_uint32)]; rsmi.rsmi_num_monitor_devices.restype = ctypes.c_int
class Freq(ctypes.Structure):  # rsmi_frequencies_t (bool, uint32 num_supported, uint32 current, uint64 frequency[33])
    _fields_ = [("has_deep_sleep", ctypes.c_bool), ("num_supported", ctypes.c_uint32), ("current", ctypes.c_uint32), ("frequency", ctypes.c_uint64 * 33)]
rsmi.rsmi_dev_gpu_clk_freq_get.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(Freq)]; rsmi.rsmi_dev_gpu_clk_freq_get.restype = ctypes.c_int
rsmi.rsmi_dev_power_ave_get.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64)]; rsmi.rsmi_dev_power_ave_get.restype = ctypes.c_int
rsmi.rsmi_dev_pci_id_get.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64)]; rsmi.rsmi_dev_pci_id_get.restype = ctypes.c_int
rsmi.rsmi_dev_power_cap_get.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64)]; rsmi.rsmi_dev_power_cap_get.restype = ctypes.c_int

import torch
rsmi_init_ok = (rsmi.rsmi_init(0) == 0); assert rsmi_init_ok
n = ctypes.c_uint32(); rsmi.rsmi_num_monitor_devices(ctypes.byref(n))
bus = None
try:
    import glob
    hip = glob.glob(os.path.join(os.path.dirname(torch.__file__), "..", "_rocm_sdk_core", "lib", "libamdhip64.so*"))[0]
    h = ctypes.CDLL(hip)
    f = h.hipDeviceGetPCIBusId
    f.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]; f.restype = ctypes.c_int
    buf = ctypes.create_string_buffer(64); f(buf, 64, 0); bus = buf.value.decode()
except Exception as e:
    emit(f"bus id lookup failed: {e}")
DV = GPU
if bus:
    hb = int(bus[5:7], 16)
    for i in range(n.value):
        b = ctypes.c_uint64(); rsmi.rsmi_dev_pci_id_get(i, ctypes.byref(b))
        if ((b.value >> 8) & 0xFF) == hb:
            DV = i; break
f = Freq(); rsmi.rsmi_dev_gpu_clk_freq_get(DV, 0, ctypes.byref(f))
cap = ctypes.c_uint64(); rsmi.rsmi_dev_power_cap_get(DV, 0, ctypes.byref(cap))
samples = []; stop = False; lk = threading.Lock()
def sampler():
    while not stop:
        f = Freq(); p = ctypes.c_uint64()
        rsmi.rsmi_dev_gpu_clk_freq_get(DV, 0, ctypes.byref(f)); rsmi.rsmi_dev_power_ave_get(DV, 0, ctypes.byref(p))
        with lk:
            samples.append((time.monotonic(), f.frequency[f.current] / 1e6, p.value / 1e6))
        time.sleep(0.01)
threading.Thread(target=sampler, daemon=True).start()

def tele(t0, t1):
    with lk:
        s = [x for x in samples if t0 <= x[0] <= t1]
    if not s:
        return (-1, -1, -1, -1, -1)
    c = [x[1] for x in s]; p = [x[2] for x in s]
    return (sum(c) / len(c), min(c), max(c), statistics.median(p), max(p))

def timed(fn, run_s=0.5, reps=3, use_graph=True):
    fn(); torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(3):
        e0.record(); fn(); e1.record(); e1.synchronize(); ts.append(e0.elapsed_time(e1))
    t_ms = max(statistics.median(ts), 1e-3)
    graph = False
    run = fn
    calls = 1
    if use_graph:
        # prime hipBLASLt/aiter pools on the stream that will capture
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.synchronize()
        calls = max(1, min(2000, int(30.0 / t_ms)))      # ~30 ms of work per replay
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for _ in range(calls):
                fn()
        torch.cuda.synchronize()
        run = g.replay
        graph = True
    replays = max(1, int(run_s / (t_ms * calls / 1e3)))
    res = []
    for _ in range(reps):
        time.sleep(0.6)
        for _ in range(max(1, int(0.15 / (t_ms * calls / 1e3)))):
            run()
        torch.cuda.synchronize()
        t0 = time.monotonic(); e0.record()
        for _ in range(replays):
            run()
        e1.record(); e1.synchronize(); t1 = time.monotonic()
        ms = e0.elapsed_time(e1) / (replays * calls)
        res.append((ms, tele(t0, t1)))
    res.sort(key=lambda r: r[0])
    ms, (avg, lo, hi, pw, pmax) = res[1]
    return ms, avg, lo, hi, pw, pmax, graph

SHAPES = [("qkv", 1280, 6656), ("o_proj", 6656, 1024), ("gate_up", 9984, 6656), ("down", 6656, 4992), ("lm_head", 50512, 6656)]
MS = [8, 32, 128, 512, 2048, 8192]
KINDS = os.environ.get("KINDS", "ck,lt,mm_bf16,mm_fp16").split(",")
MODE = os.environ.get("MODE", "msweep")   # msweep | config
torch.manual_seed(0)
dev = "cuda"
emit(f"gfx908 GEMM bench  {time.strftime('%Y-%m-%d %H:%M:%S')}  ROCR GPU {GPU}  PCI {bus}  rsmi idx {DV}  torch {torch.__version__}  hip {torch.version.hip}  "
     f"cap {cap.value / 1e6:.0f} W  idle sclk {f.frequency[f.current] / 1e6:.0f} MHz  levels {f.num_supported}")
emit(f"{'kind':8s} {'shape':8s} {'M':>5s} {'N':>6s} {'K':>5s} | {'ms':>9s} | {'TOPS':>7s} {'GB/s':>7s} | {'meanMHz':>7s} {'min':>5s} {'max':>5s} | {'W':>5s} {'Wmax':>5s} | graph  note")

ck = None
if "ck" in KINDS:
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "int8-aiter"))
        from aiter import gemm_a8w8_CK
        from aiter.ops.gemm_op_a8w8 import get_GEMM_config_with_quant_type, AITER_CONFIGS
        ck = gemm_a8w8_CK
    except Exception as e:
        emit(f"aiter import failed: {str(e)[:200]}")

if MODE == "config":
    # report the CK config table entry for each (M,N,K)
    for name, N, K in SHAPES:
        for M in MS:
            c = get_GEMM_config_with_quant_type(M, N, K, torch.int8, AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_FILE) if ck else None
            emit(f"ck-config {name:8s} M={M:5d} N={N:6d} K={K:5d}: {json.dumps(c) if c else 'NO TUNED CONFIG -> splitK=0 heuristic tile'}")
    sys.exit(0)

for name, N, K in SHAPES:
    for M in MS:
        xq = torch.randint(-127, 127, (M, K), device=dev, dtype=torch.int8)
        wq = torch.randint(-127, 127, (N, K), device=dev, dtype=torch.int8)
        xb = torch.randn(M, K, device=dev, dtype=torch.bfloat16) / 10
        wb = torch.randn(N, K, device=dev, dtype=torch.bfloat16) / 10
        xf = xb.half(); wf = wb.half()
        xs = torch.full((M, 1), 0.01, device=dev, dtype=torch.float32)
        ws = torch.full((N, 1), 0.001, device=dev, dtype=torch.float32)
        flops = 2.0 * M * N * K
        for kind in KINDS:
            note = ""
            if kind == "ck" and ck:
                fn = lambda: ck(xq, wq, xs, ws, None, torch.bfloat16)
                c = get_GEMM_config_with_quant_type(M, N, K, torch.int8, AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_FILE)
                note = (f"kernelId={c['kernelId']} splitK={c['splitK']}" if c else "untuned -> splitK=0 heuristic")
                nb = M * K + N * K + 2 * M * N
            elif kind == "lt":
                fn = lambda: torch._int_mm(xq, wq.t()); nb = M * K + N * K + 4 * M * N
            elif kind == "mm_bf16":
                fn = lambda: torch.mm(xb, wb.t()); nb = 2 * (M * K + N * K + M * N)
            elif kind == "mm_fp16":
                fn = lambda: torch.mm(xf, wf.t()); nb = 2 * (M * K + N * K + M * N)
            else:
                continue
            try:
                if kind == "lt" and M <= 16:
                    emit(f"{kind:8s} {name:8s} {M:5d} {N:6d} {K:5d} | unsupported: torch._int_mm needs M > 16")
                    continue
                ms, avg, lo, hi, pw, pmax, graph = timed(fn, use_graph=(kind != "lt"))
            except Exception as e:
                emit(f"{kind:8s} {name:8s} {M:5d} {N:6d} {K:5d} | FAILED {str(e)[:120]}")
                continue
            emit(f"{kind:8s} {name:8s} {M:5d} {N:6d} {K:5d} | {ms * 1e3:9.1f} | {flops / ms / 1e9:7.2f} {nb / ms / 1e6:7.1f} | {avg:7.0f} {lo:5.0f} {hi:5.0f} | {pw:5.0f} {pmax:5.0f} | {'yes' if graph else 'no ':3s}    {note}")
    emit()
stop = True
emit(f"log: {OUT}")
