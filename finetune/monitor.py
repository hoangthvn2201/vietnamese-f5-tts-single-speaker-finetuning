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


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fmt_size(bytes_: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if bytes_ < 1024 or unit == "GB":
            return f"{bytes_:.1f} {unit}"
        bytes_ /= 1024
    return f"{bytes_:.1f} GB"


def fmt_age(mtime: float) -> str:
    delta = datetime.datetime.now() - datetime.datetime.fromtimestamp(mtime)
    secs = int(delta.total_seconds())
    if secs < 60:    return f"{secs}s ago"
    if secs < 3600:  return f"{secs // 60}m ago"
    if secs < 86400: return f"{secs // 3600}h ago"
    return f"{secs // 86400}d ago"


# -----------------------------------------------------------------------------
# Sections
# -----------------------------------------------------------------------------

def show_checkpoints(cfg: dict) -> None:
    ckpts_dir = Path(cfg["checkpointing"]["ckpts_dir"])
    print(f"\n=== Checkpoints in {ckpts_dir} ===")
    if not ckpts_dir.exists():
        print("  (no checkpoints directory yet — training hasn't saved any)")
        return

    files = sorted(
        list(ckpts_dir.glob("*.pt")) + list(ckpts_dir.glob("*.safetensors")),
        key=lambda p: p.stat().st_mtime,
    )
    if not files:
        print("  (empty)")
        return

    for f in files[-15:]:  # last 15 by recency
        st = f.stat()
        marker = "  *" if f.name in ("last.pt", "last.safetensors") else "   "
        print(f"{marker} {f.name:<40} {fmt_size(st.st_size):>10}   {fmt_age(st.st_mtime)}")

    if len(files) > 15:
        print(f"     ... and {len(files) - 15} older")


def show_log_tail(cfg: dict, n: int) -> None:
    """Show the last N lines of any training log we can find."""
    ckpts_dir = Path(cfg["checkpointing"]["ckpts_dir"])
    candidates: list[Path] = []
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
        metrics = report.get("metrics", {})
        line = f"  {ckpt:<40} samples={n}"
        if "utmos_mean" in metrics:
            line += f"  UTMOS={metrics['utmos_mean']:.2f}"
        if "wer_mean" in metrics:
            line += f"  WER={metrics['wer_mean']:.3f}"
        print(line)


def show_leaderboard(cfg: dict) -> None:
    """Rank all validation runs by UTMOS (descending) and WER (ascending)."""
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
            "wer": m.get("wer_mean"),
        })

    if not rows:
        print("\n=== Leaderboard ===\n  (no metrics computed)")
        return

    # By UTMOS (higher better)
    by_utmos = [r for r in rows if r["utmos"] is not None]
    by_utmos.sort(key=lambda r: -r["utmos"])
    if by_utmos:
        print("\n=== Top 5 by UTMOS (higher = better) ===")
        for r in by_utmos[:5]:
            print(f"  {r['checkpoint']:<40} UTMOS={r['utmos']:.3f}"
                  + (f"  WER={r['wer']:.3f}" if r["wer"] is not None else ""))

    # By WER (lower better)
    by_wer = [r for r in rows if r["wer"] is not None]
    by_wer.sort(key=lambda r: r["wer"])
    if by_wer:
        print("\n=== Top 5 by WER (lower = better) ===")
        for r in by_wer[:5]:
            print(f"  {r['checkpoint']:<40} WER={r['wer']:.3f}"
                  + (f"  UTMOS={r['utmos']:.3f}" if r["utmos"] is not None else ""))


def show_run_records(cfg: dict) -> None:
    """Show recorded train commands for reproducibility tracking."""
    ckpts_dir = Path(cfg["checkpointing"]["ckpts_dir"])
    if not ckpts_dir.exists():
        return
    records = sorted(ckpts_dir.glob("train_command_*.json"),
                     key=lambda p: p.stat().st_mtime)
    if not records:
        return
    print(f"\n=== Last 5 launch commands ===")
    for r in records[-5:]:
        ts = r.stem.replace("train_command_", "")
        print(f"  {ts}  ({r.name})")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect F5-TTS training status.")
    parser.add_argument("--config", required=True, help="Path to config_finetune.yaml")
    parser.add_argument("--tail", type=int, default=20, help="Lines of log to show")
    parser.add_argument("--leaderboard", action="store_true",
                        help="Rank checkpoints by validation metrics")
    args = parser.parse_args()

    cfg = load_config(args.config)

    show_checkpoints(cfg)
    show_run_records(cfg)
    show_log_tail(cfg, args.tail)
    show_validation_reports(cfg)
    if args.leaderboard:
        show_leaderboard(cfg)


if __name__ == "__main__":
    main()