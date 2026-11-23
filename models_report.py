"""列出所有训练产物：adapter / 合并模型 / 训练元数据 / 评测分数。"""
import json, os, glob
from pathlib import Path
from datetime import datetime

ROOT = Path.home() / "chat-llm/outputs"
rows = []
for d in sorted(ROOT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
    if not d.is_dir():
        continue
    mtime = datetime.fromtimestamp(d.stat().st_mtime).strftime("%m-%d %H:%M")
    size = round(sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e9, 2)
    info = {"name": d.name, "size": size, "mtime": mtime, "kind": "?", "base": "", "data": "", "steps": "", "loss": "", "sec": ""}
    if (d / "run_config.json").exists():
        c = json.loads((d / "run_config.json").read_text())
        info["kind"] = "agentloom"
        info["base"] = Path(str(c.get("base_model") or "")).name
        info["data"] = Path(str(c.get("data") or c.get("data_file") or "")).name
        m = d / "train_meta.json"
        if m.exists():
            mm = json.loads(m.read_text())
            info["steps"] = mm.get("steps", "")
            info["loss"] = round(mm.get("last_loss", 0), 3)
            info["sec"] = int(mm.get("seconds", 0))
    elif (d / "adapter_config.json").exists():
        c = json.loads((d / "adapter_config.json").read_text())
        info["kind"] = "adapter"
        info["base"] = Path(str(c.get("base_model_name_or_path", ""))).name
        s = d / "train_summary.json"
        if s.exists():
            ss = json.loads(s.read_text())
            info["loss"] = round(ss.get("train_loss", 0), 3)
            info["steps"] = ss.get("metrics", {}).get("train_runtime", "")
    elif (d / "config.json").exists():
        info["kind"] = "merged"
    rows.append(info)

print(f"{'name':30} {'kind':10} {'base/date':22} {'steps':6} {'loss':7} {'min':6} {'GB':6}")
print("-" * 92)
for r in rows:
    label = r["base"] or r["mtime"]
    mins = f"{r['sec']//60}" if r["sec"] else ""
    print(f"{r['name']:30} {r['kind']:10} {label:22} {str(r['steps']):6} {str(r['loss']):7} {mins:6} {r['size']:<6}")

print("\n=== 评测记录（llm-eval） ===")
for p in sorted(glob.glob(str(Path.home() / "llm-eval/runs/*/summary.json")), key=os.path.getmtime, reverse=True)[:6]:
    try:
        s = json.loads(Path(p).read_text())
    except Exception:
        continue
    models = s.get("models") or {}
    items = [(m.get("name"), m.get("overall10")) for m in models] if isinstance(models, list) else list(models.items())
    ts = datetime.fromtimestamp(os.path.getmtime(p)).strftime("%m-%d %H:%M")
    print(f"{ts}  " + ", ".join(f"{n}:{v}" for n, v in items if v is not None))
