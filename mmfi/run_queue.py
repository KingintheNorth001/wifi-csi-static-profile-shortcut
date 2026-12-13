"""Run the full MM-Fi experiment queue for the official settings (one worker process per setting, in parallel).

usage:  python run_queue.py                     all settings s1 s2 s3
        python run_queue.py --settings s1 s2 s3 t1   official settings + within-recording diagnostic t1
        python run_queue.py --settings s3       one setting
        python run_queue.py --only c06 c17      only some scripts (prefix match)

Each script is resumable (finished config/seed pairs are skipped), so re-running the queue after a crash
or reboot continues where it stopped. A stage that finished cleanly writes a .done marker and is skipped.
Logs: <runs>/<setting>/logs/<script>.log ; queue status: <runs>/<setting>/logs/queue.log
"""
import argparse, datetime, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import mmfi_data as MD  # noqa: E402

PY = os.environ.get("MMFI_PY", sys.executable)
# (script, config overrides, tier): the MM-Fi runs reported in the paper (Section 8).
QUEUE = [
    ("c06_input_ablation_r2", {"RUN_ONLY": ["A_globalz_meangate", "C_scz_motiongate_timeaug"]}, "core"),  # BiLSTM global-z / sc_z (R1)
    ("c17_lightweight_cnn_robust", {"RUN_ONLY": ["CNN_w8", "CNN_w8_robust"], "EVAL_BATCH_SIZE": 64}, "core"),  # proposed CNN
    ("c19_dg_baselines", {}, "core"),                                                # ERM / DANN / MixStyle / GroupDRO / CORAL x inputs, static-only control
    ("c22_strong_baselines_scz", {"RUN_ONLY_ARCHS": ["ResNet18"]}, "core"),          # ResNet-18 global-z vs sc_z
]


def stamp():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run_setting(st, scripts):
    logdir = MD.out_dir("logs", st)
    q = open(os.path.join(logdir, "queue.log"), "a", buffering=1)
    # 4 CPU threads per worker: torch's default (24) oversubscribes this shared 48-core server and made
    # batch collation ~10x slower. Pure environment setting; the scripts are unchanged.
    env = dict(os.environ, MMFI_SETTING=st, TQDM_DISABLE="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    for sc, ov, tier in scripts:
        tag = sc + ("" if tier == "core" else "__full")
        done = os.path.join(logdir, f"{tag}.done")
        if os.path.exists(done):
            q.write(f"{stamp()} [skip] {tag} (done)\n")
            continue
        q.write(f"{stamp()} [start] {tag} overrides {ov}\n")
        t0 = time.time()
        args = [f"{k}={v!r}" for k, v in ov.items()]
        with open(os.path.join(logdir, f"{sc}.log"), "a", encoding="utf-8") as lf:
            lf.write(f"\n===== {stamp()} start {tag} setting {st} overrides {ov} =====\n"); lf.flush()
            rc = subprocess.call([PY, os.path.join(ROOT, "tools", "run_exp.py"), sc] + args, cwd=ROOT, env=env,
                                 stdout=lf, stderr=subprocess.STDOUT)
        dt = (time.time() - t0) / 3600
        if rc == 0:
            json.dump({"finished": stamp(), "hours": round(dt, 2)}, open(done, "w"))
            q.write(f"{stamp()} [done] {tag} in {dt:.2f} h\n")
        else:
            q.write(f"{stamp()} [FAIL rc={rc}] {tag} after {dt:.2f} h - see {sc}.log; continuing\n")
    q.write(f"{stamp()} [queue finished]\n")
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", default=MD.SETTINGS)
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--tier", choices=["core", "full"], default="core", help="full = core + extras")
    a = ap.parse_args()
    scripts = [q for q in QUEUE if (a.tier == "full" or q[2] == "core")
               and (not a.only or any(q[0].startswith(o) for o in a.only))]
    # record the configuration of this queue run
    cfg = dict(started=stamp(), python=PY, settings=a.settings, tier=a.tier, scripts=[list(s) for s in scripts], index_root=MD.INDEX_ROOT,
               cache=MD.CACHE_DIR, window=dict(packets=MD.T, stride_packets=MD.STRIDE_FRAMES * MD.N_PKT),
               split_fracs=MD.SPLIT_FRACS, split_seed=MD.SPLIT_SEED)
    os.makedirs(MD.RUNS_ROOT, exist_ok=True)
    with open(os.path.join(MD.RUNS_ROOT, f"queue_config_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    print(f"{stamp()} queue: settings {a.settings} | {len(scripts)} scripts | logs in {MD.RUNS_ROOT}\\<setting>\\logs")
    with ThreadPoolExecutor(len(a.settings)) as ex:
        for st in ex.map(lambda s: run_setting(s, scripts), a.settings):
            print(f"{stamp()} setting {st} finished")


if __name__ == "__main__":
    main()
