#!/usr/bin/env python
"""
F5-TTS Vietnamese single-speaker training launcher.

Reads `config_finetune.yaml`, builds the appropriate `accelerate launch`
command for F5-TTS's finetune_cli.py, and runs it. Provides graceful
shutdown on Ctrl+C and writes a record of the exact command used.

Usage:
    # First-time setup
    python prepare_for_training.py --config config_finetune.yaml

    # Start training
    python train.py --config config_finetune.yaml

    # Dry run (print the command without executing)
    python train.py --config config_finetune.yaml --dry-run

    # Resume training (F5-TTS auto-resumes from last.pt by default)
    python train.py --config config_finetune.yaml

    # Multi-GPU
    python train.py --config config_finetune.yaml --num-gpus 2
"""

from __future__ import annotations
 
import argparse
import datetime
import json
import logging
import os
import signal
import subprocess
import sys
from pathlib import Path
 
import yaml
 
logger = logging.getLogger("train")
 
 
def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
 
 
def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
 
 
def load_manifest() -> dict:
    """Read the manifest written by prepare_for_training.py."""
    manifest_path = Path(".f5tts_manifest.json").resolve()
    if not manifest_path.exists():
        logger.error(
            f"Manifest not found at {manifest_path}. Run prepare_for_training.py first:\n"
            f"  python prepare_for_training.py --config <your-config.yaml>"
        )
        sys.exit(1)
    with open(manifest_path) as f:
        return json.load(f)
 
 
# -----------------------------------------------------------------------------
# Pre-flight checks
# -----------------------------------------------------------------------------
 
def preflight_checks(cfg: dict, manifest: dict) -> None:
    issues: list[str] = []
 
    # Pretrained checkpoint
    if not Path(manifest["pretrained_model"]).exists():
        issues.append(f"Pretrained checkpoint missing: {manifest['pretrained_model']}")
 
    # F5-TTS Arrow dataset
    arrow = Path(manifest["f5tts_data_dir"]) / "raw.arrow"
    if not arrow.exists():
        issues.append(f"F5-TTS Arrow dataset missing: {arrow}")
 
    # Vocab in data dir
    if cfg["data"]["tokenizer"] == "custom":
        vocab = Path(manifest["f5tts_data_dir"]) / "vocab.txt"
        if not vocab.exists():
            issues.append(f"Custom vocab missing: {vocab}")
 
    if issues:
        logger.error("Pre-flight checks FAILED:")
        for line in issues:
            logger.error(f"  {line}")
        logger.error("Run: python prepare_for_training.py --config <your-config.yaml>")
        sys.exit(1)
 
    logger.info("Pre-flight checks passed.")
 
 
# -----------------------------------------------------------------------------
# Build the accelerate launch command (upstream args only)
# -----------------------------------------------------------------------------
 
def build_command(cfg: dict, manifest: dict, num_gpus: int) -> list[str]:
    train = cfg["training"]
    ckpt = cfg["checkpointing"]
    log_cfg = cfg["logging"]
 
    cmd: list[str] = [
        "accelerate", "launch",
        f"--mixed_precision={train['mixed_precision']}",
        f"--num_processes={num_gpus}",
        "-m", "f5_tts.train.finetune_cli",
 
        # Experiment & model
        "--exp_name", cfg["model"]["exp_name"],
        "--finetune",
        "--pretrain", manifest["pretrained_model"],
 
        # Tokenizer
        "--tokenizer", train["tokenizer"],
    ]
 
    if train["tokenizer"] == "custom":
        cmd += ["--tokenizer_path", str(Path(manifest["f5tts_data_dir"]) / "vocab.txt")]
 
    # Optimization (upstream-supported only — no weight_decay)
    cmd += [
        "--learning_rate", str(train["learning_rate"]),
        "--max_grad_norm", str(train["max_grad_norm"]),
        "--num_warmup_updates", str(train["num_warmup_updates"]),
        "--epochs", str(train["epochs"]),
    ]
 
    # Batch
    cmd += [
        "--batch_size_per_gpu", str(train["batch_size_per_gpu"]),
        "--batch_size_type", train["batch_size_type"],
        "--max_samples", str(train["max_samples"]),
        "--grad_accumulation_steps", str(train["grad_accumulation_steps"]),
    ]
 
    if train.get("bnb_optimizer", False):
        cmd += ["--bnb_optimizer"]
 
    # Data — F5-TTS reads from {f5_root}/data/{dataset_name}_{tokenizer}/
    cmd += ["--dataset_name", manifest["dataset_name"]]
 
    # Checkpointing — F5-TTS saves to {f5_root}/ckpts/{dataset_name}/
    cmd += [
        "--save_per_updates", str(ckpt["save_per_updates"]),
        "--last_per_updates", str(ckpt["last_per_updates"]),
        "--keep_last_n_checkpoints", str(ckpt["keep_last_n_checkpoints"]),
    ]
 
    # Logging
    if log_cfg.get("logger"):
        cmd += ["--logger", log_cfg["logger"]]
    if log_cfg.get("log_samples", False):
        cmd += ["--log_samples"]
        # NOTE: upstream finetune_cli.py does NOT accept --ref_audio_paths or
        # --ref_texts. The --log_samples flag uses F5-TTS's internal logic to
        # synthesize samples from training data. For richer external validation
        # with custom prompts, run synth_validation.py separately.
 
    return cmd
 
 
def write_command_record(cmd: list[str], cfg: dict, manifest: dict) -> Path:
    """Save the exact command + manifest snapshot for reproducibility."""
    record_dir = Path(manifest["f5tts_ckpts_dir"])
    record_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    record_path = record_dir / f"train_command_{timestamp}.json"
    record = {
        "timestamp": timestamp,
        "command": cmd,
        "command_str": " ".join(cmd),
        "config_snapshot": cfg,
        "manifest": manifest,
    }
    with open(record_path, "w") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    return record_path
 
 
# -----------------------------------------------------------------------------
# Run with graceful shutdown
# -----------------------------------------------------------------------------
 
class GracefulRunner:
    def __init__(self, cmd: list[str]):
        self.cmd = cmd
        self.proc: subprocess.Popen | None = None
 
    def run(self) -> int:
        original_sigint = signal.getsignal(signal.SIGINT)
        original_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, self._forward_signal)
        signal.signal(signal.SIGTERM, self._forward_signal)
        try:
            self.proc = subprocess.Popen(
                self.cmd, stdout=None, stderr=None,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
            return self.proc.wait()
        finally:
            signal.signal(signal.SIGINT, original_sigint)
            signal.signal(signal.SIGTERM, original_sigterm)
 
    def _forward_signal(self, signum, frame) -> None:
        if self.proc is not None and self.proc.poll() is None:
            logger.info(f"Forwarding signal {signum}; F5-TTS should checkpoint and exit.")
            try:
                self.proc.send_signal(signum)
            except Exception as e:
                logger.warning(f"  signal forward failed: {e!r}")
 
 
# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
 
def main() -> None:
    parser = argparse.ArgumentParser(description="Launch F5-TTS Vietnamese finetuning.")
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true",
                        help="Print command without executing")
    parser.add_argument("--skip-preflight", action="store_true",
                        help="Skip pre-flight checks (advanced)")
    args = parser.parse_args()
 
    setup_logging()
    cfg = load_config(args.config)
    manifest = load_manifest()
 
    if not args.skip_preflight:
        preflight_checks(cfg, manifest)
 
    cmd = build_command(cfg, manifest, args.num_gpus)
 
    if args.dry_run:
        logger.info("DRY RUN — would execute:")
        for line in _pretty_cmd(cmd):
            logger.info(f"  {line}")
        logger.info(f"  ckpts will be saved to: {manifest['f5tts_ckpts_dir']}")
        return
 
    record_path = write_command_record(cmd, cfg, manifest)
    logger.info(f"Command record: {record_path}")
    logger.info(f"Checkpoints will go to: {manifest['f5tts_ckpts_dir']}")
 
    logger.info("Launching training:")
    logger.info("=" * 70)
    for line in _pretty_cmd(cmd):
        logger.info(line)
    logger.info("=" * 70)
 
    sys.exit(GracefulRunner(cmd).run())
 
 
def _pretty_cmd(cmd: list[str]) -> list[str]:
    out = [cmd[0]]
    i = 1
    while i < len(cmd):
        tok = cmd[i]
        if tok.startswith("--") and i + 1 < len(cmd) and not cmd[i + 1].startswith("--"):
            out.append(f"  {tok} {cmd[i + 1]}")
            i += 2
        else:
            out.append(f"  {tok}")
            i += 1
    return out
 
 
if __name__ == "__main__":
    main()