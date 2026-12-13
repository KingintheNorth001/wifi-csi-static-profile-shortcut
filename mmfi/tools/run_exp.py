"""Run one ported experiment script with configuration overrides (e.g. a subset of configs), without editing it.

usage: python tools/run_exp.py <script stem> [ATTR=python_literal ...]      (setting from MMFI_SETTING)
The overrides are saved to <OUT_DIR>/run_overrides.json for the record. Results go to the normal OUT_DIR,
so later runs with more configs simply add to the same results file (scripts skip finished config/seed pairs).
"""
import ast, datetime, importlib, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
stem = sys.argv[1]
m = importlib.import_module(stem)
ov = {}
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    try:
        v = ast.literal_eval(v)
    except Exception:
        pass
    if not hasattr(m, k):
        sys.exit(f"[run_exp] {stem} has no attribute {k}")
    setattr(m, k, v)
    ov[k] = v
# live overrides: <ROOT>/queue_live_overrides.json {"<stem>": {ATTR: value}} - read when a stage starts,
# so a running queue can be changed without restarting it (e.g. c14 cut to 2 architectures, 2026-12-02)
live = os.path.join(ROOT, "queue_live_overrides.json")
if os.path.exists(live):
    lv = dict(json.load(open(live)).get(stem, {}))
    if lv.pop("SKIP", False):   # stage dropped from the plan: exit cleanly so the queue moves on
        print(f"[run_exp] {stem} SKIPPED by queue_live_overrides.json (dropped from the plan)", flush=True)
        sys.exit(0)
    for k, v in lv.items():
        if not hasattr(m, k):
            sys.exit(f"[run_exp] live override: {stem} has no attribute {k}")
        setattr(m, k, v)
        ov[k] = v
out = getattr(m, "OUT_DIR", None)
if out:
    os.makedirs(out, exist_ok=True)
    log = os.path.join(out, "run_overrides.json")
    hist = json.load(open(log)) if os.path.exists(log) else []
    hist.append({"time": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "setting": os.environ.get("MMFI_SETTING"),
                 "overrides": {k: repr(v) for k, v in ov.items()}})
    json.dump(hist, open(log, "w"), indent=1)
print(f"[run_exp] {stem} | setting {os.environ.get('MMFI_SETTING')} | overrides {ov}", flush=True)
m.main()
