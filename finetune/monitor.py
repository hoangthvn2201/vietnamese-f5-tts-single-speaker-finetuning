#!/usr/bin/env python
"""
Quick status snapshot for an in-progress F5-TTS training run.

Shows:
  - Available checkpoints and their sizes/times
  - Latest training log entries
  - Validation reports if synth_validation.py has been run
  - Best/worst checkpoints by UTMOS or WER (if metrics computed)

Usage:
    python monitor.py --config config_finetune.yaml
    python monitor.py --config config_finetune.yaml --tail 50
    python monitor.py --config config_finetune.yaml --leaderboard
"""

from __future__ import annotations
 
import argparse
import datetime
import json
import sys
from pathlib import Path
 
import yaml
 
 
def load_manifest() -> dict:
    manifest_path = Path(".f5tts_manifest.json").resolve()
    if not manifest_path.exists():
        print(f"Manifest not found: {manifest_path}")
        print("Run prepare_for_training.py first.")
        sys.exit(1)
    with open(manifest_path) as f:
        return json.load(f)
 
 
def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
 
 
def fmt_size(n_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024 or unit == "GB":
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} GB"
 
 
def fmt_age(mtime: float) -> str:
    delta = datetime.datetime.now() - datetime.datetime.fromtimestamp(mtime)
    secs = int(delta.total_seconds())
    if secs < 60:    return f"{secs}s ago"
    if secs < 3600:  return f"{secs // 60}m ago"
    if secs < 86400: return f"{secs // 3600}h ago"
    return f"{secs // 86400}d ago"
 
 
def show_checkpoints(ckpts_dir: Path) -> None:
    print(f"\n=== Checkpoints in {ckpts_dir} ===")
    if not ckpts_dir.exists():
        print("  (no checkpoints yet — training hasn't saved any)")
        return
 
    files = sorted(
        list(ckpts_dir.glob("*.pt")) + list(ckpts_dir.glob("*.safetensors")),
        key=lambda p: p.stat().st_mtime,
    )
    if not files:
        print("  (empty)")
        return
 
    for f in files[-15:]:
        st = f.stat()
        marker = "  *" if "last" in f.stem else "   "
        print(f"{marker} {f.name:<45} {fmt_size(st.st_size):>10}   {fmt_age(st.st_mtime)}")
    if len(files) > 15:
        print(f"     ... and {len(files) - 15} older")
 
 
def show_log_tail(ckpts_dir: Path, n: int) -> None:
    candidates: list[Path] = []
    if ckpts_dir.exists():
        candidates.extend(ckpts_dir.glob("*.log"))
    candidates.extend(Path(".").glob("*.log"))
    candidates.extend(Path(".").glob("nohup.out"))
    candidates = [c for c in candidates if c.exists()]
    if not candidates:
        print(f"\n=== Log tail ===\n  (no log files found)")
        return
 
    log = max(candidates, key=lambda p: p.stat().st_mtime)
    print(f"\n=== Last {n} lines of {log} ===")
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines[-n:]:
            print(f"  {line}")
    except Exception as e:
        print(f"  (error reading log: {e!r})")
 
 
def show_validation_reports(cfg: dict) -> None:
    val_dir = Path(cfg["validation"]["output_dir"])
    print(f"\n=== Validation runs in {val_dir} ===")
    if not val_dir.exists():
        print("  (no validation runs yet — run synth_validation.py to create)")
        return
 
    reports = sorted(val_dir.glob("*/validation_report.json"))
    if not reports:
        print("  (no reports found)")
        return
 
    for report_path in reports[-10:]:
        try:
            with open(report_path) as f:
                report = json.load(f)
        except Exception as e:
            print(f"  ERROR reading {report_path}: {e!r}")
            continue
        ckpt = Path(report.get("checkpoint", "?")).name
        n = report.get("n_samples", "?")
        m = report.get("metrics", {})
        line = f"  {ckpt:<45} samples={n}"
        if "utmos_mean" in m: line += f"  UTMOS={m['utmos_mean']:.2f}"
        if "wer_mean" in m:   line += f"  WER={m['wer_mean']:.3f}"
        print(line)
 
 
def show_leaderboard(cfg: dict) -> None:
    val_dir = Path(cfg["validation"]["output_dir"])
    if not val_dir.exists():
        print("\n=== Leaderboard ===\n  (no validation runs yet)")
        return
 
    rows = []
    for report_path in val_dir.glob("*/validation_report.json"):
        try:
            with open(report_path) as f:
                report = json.load(f)
        except Exception:
            continue
        m = report.get("metrics", {})
        rows.append({
            "checkpoint": Path(report.get("checkpoint", "?")).name,
            "utmos": m.get("utmos_mean"),
            "wer":   m.get("wer_mean"),
        })
    if not rows:
        print("\n=== Leaderboard ===\n  (no metrics computed)")
        return
 
    by_utmos = sorted([r for r in rows if r["utmos"] is not None],
                      key=lambda r: -r["utmos"])
    if by_utmos:
        print("\n=== Top 5 by UTMOS (higher = better) ===")
        for r in by_utmos[:5]:
            extra = f"  WER={r['wer']:.3f}" if r["wer"] is not None else ""
            print(f"  {r['checkpoint']:<45} UTMOS={r['utmos']:.3f}{extra}")
 
    by_wer = sorted([r for r in rows if r["wer"] is not None],
                    key=lambda r: r["wer"])
    if by_wer:
        print("\n=== Top 5 by WER (lower = better) ===")
        for r in by_wer[:5]:
            extra = f"  UTMOS={r['utmos']:.3f}" if r["utmos"] is not None else ""
            print(f"  {r['checkpoint']:<45} WER={r['wer']:.3f}{extra}")
 
 
def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect F5-TTS training status.")
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    parser.add_argument("--tail", type=int, default=20, help="Lines of log to show")
    parser.add_argument("--leaderboard", action="store_true",
                        help="Rank checkpoints by validation metrics")
    args = parser.parse_args()
 
    cfg = load_config(args.config)
    manifest = load_manifest()
    ckpts_dir = Path(manifest["f5tts_ckpts_dir"])
 
    print(f"F5-TTS root:    {manifest['f5tts_root']}")
    print(f"Dataset:        {manifest['dataset_name']}")
    print(f"Checkpoint dir: {ckpts_dir}")
 
    show_checkpoints(ckpts_dir)
    show_log_tail(ckpts_dir, args.tail)
    show_validation_reports(cfg)
    if args.leaderboard:
        show_leaderboard(cfg)
 
 
if __name__ == "__main__":
    main()
 