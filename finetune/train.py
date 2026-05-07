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


# -----------------------------------------------------------------------------
# Pre-flight checks
# -----------------------------------------------------------------------------

def preflight_checks(cfg: dict) -> None:
    """Verify the environment is ready before launching training."""
    issues: list[str] = []

    # Pretrained checkpoint
    pretrained = Path(cfg["pretrained"]["local_dir"]) / cfg["pretrained"]["model_filename"]
    if not pretrained.exists():
        issues.append(f"Pretrained checkpoint not found: {pretrained}")
        issues.append("  Run: python prepare_for_training.py --config <config>")

    # F5-TTS data dir
    dataset_name = cfg["data"]["dataset_name"]
    tokenizer = cfg["data"]["tokenizer"]
    f5_data_dir = Path(f"data/{dataset_name}_{tokenizer}")
    arrow = f5_data_dir / "raw.arrow"
    if not arrow.exists():
        issues.append(f"F5-TTS Arrow dataset not found: {arrow}")
        issues.append("  Run: python prepare_for_training.py --config <config>")

    vocab = f5_data_dir / "vocab.txt"
    if tokenizer == "custom" and not vocab.exists():
        issues.append(f"Custom tokenizer requested but {vocab} not found")

    # In-training samples (optional but recommended)
    samples = cfg.get("in_training_samples", {})
    for ref_path in samples.get("ref_audio_paths", []):
        if not Path(ref_path).exists():
            issues.append(f"In-training reference audio not found: {ref_path}")
            issues.append("  Edit `in_training_samples.ref_audio_paths` in config")

    # Number of refs must match number of texts
    refs = samples.get("ref_audio_paths", [])
    texts = samples.get("ref_texts", [])
    if len(refs) != len(texts):
        issues.append(
            f"in_training_samples: ref_audio_paths ({len(refs)}) and "
            f"ref_texts ({len(texts)}) must have the same length"
        )

    if issues:
        logger.error("Pre-flight checks FAILED:")
        for line in issues:
            logger.error(f"  {line}")
        sys.exit(1)

    logger.info("Pre-flight checks passed.")


# -----------------------------------------------------------------------------
# Build the accelerate launch command
# -----------------------------------------------------------------------------

def build_command(cfg: dict, num_gpus: int) -> list[str]:
    """Build the `accelerate launch finetune_cli.py ...` command."""
    pretrained_path = Path(cfg["pretrained"]["local_dir"]) / cfg["pretrained"]["model_filename"]
    f5_data_dir = Path(f"data/{cfg['data']['dataset_name']}_{cfg['data']['tokenizer']}")
    vocab_path = f5_data_dir / "vocab.txt"

    train = cfg["training"]
    ckpt = cfg["checkpointing"]
    log_cfg = cfg["logging"]
    samples = cfg.get("in_training_samples", {})

    cmd: list[str] = [
        "accelerate", "launch",
        f"--mixed_precision={train['mixed_precision']}",
        f"--num_processes={num_gpus}",
        "-m", "f5_tts.train.finetune_cli",

        # Experiment & model
        "--exp_name", cfg["model"]["exp_name"],
        "--finetune",
        "--pretrain", str(pretrained_path.resolve()),

        # Tokenizer
        "--tokenizer", train["tokenizer"],
    ]

    if train["tokenizer"] == "custom":
        cmd += ["--tokenizer_path", str(vocab_path.resolve())]

    # Optimization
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

    # Data
    cmd += ["--dataset_name", cfg["data"]["dataset_name"]]

    # Checkpointing
    cmd += [
        "--save_per_updates", str(ckpt["save_per_updates"]),
        "--last_per_updates", str(ckpt["last_per_updates"]),
        "--keep_last_n_checkpoints", str(ckpt["keep_last_n_checkpoints"]),
    ]

    # Logging
    if log_cfg.get("logger"):
        cmd += ["--logger", log_cfg["logger"]]
    if log_cfg.get("log_samples", True):
        cmd += ["--log_samples"]

    # In-training reference samples (for `--log_samples`)
    if samples.get("ref_audio_paths"):
        # F5-TTS accepts comma-separated lists in the same flag. Quoting matters
        # if your texts contain commas — that's why we use a separator that won't.
        # The cleanest path is to pass each as a separate flag if the F5-TTS
        # version supports it; here we use the comma-joined fallback.
        ref_paths = ",".join(str(Path(p).resolve()) for p in samples["ref_audio_paths"])
        ref_texts = "|".join(samples["ref_texts"])  # use | as separator
        sample_prompts = "|".join(samples.get("sample_text_prompts", []))
        cmd += ["--ref_audio_paths", ref_paths]
        cmd += ["--ref_texts", ref_texts]
        if sample_prompts:
            cmd += ["--ref_sample_text_prompts", sample_prompts]

    return cmd


def write_command_record(cmd: list[str], cfg: dict) -> Path:
    """Save the exact command and config snapshot for reproducibility."""
    ckpts_dir = Path(cfg["checkpointing"]["ckpts_dir"])
    ckpts_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    record_path = ckpts_dir / f"train_command_{timestamp}.json"
    record = {
        "timestamp": timestamp,
        "command": cmd,
        "command_str": " ".join(cmd),
        "config_snapshot": cfg,
    }
    with open(record_path, "w") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    return record_path


# -----------------------------------------------------------------------------
# Run with graceful shutdown
# -----------------------------------------------------------------------------

class GracefulRunner:
    """Run a subprocess and forward signals so Ctrl+C stops training cleanly."""

    def __init__(self, cmd: list[str]):
        self.cmd = cmd
        self.proc: subprocess.Popen | None = None

    def run(self) -> int:
        # Set up signal forwarding before starting child
        original_sigint = signal.getsignal(signal.SIGINT)
        original_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, self._forward_signal)
        signal.signal(signal.SIGTERM, self._forward_signal)

        try:
            self.proc = subprocess.Popen(
                self.cmd,
                stdout=None,
                stderr=None,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
            return self.proc.wait()
        finally:
            signal.signal(signal.SIGINT, original_sigint)
            signal.signal(signal.SIGTERM, original_sigterm)

    def _forward_signal(self, signum, frame) -> None:
        if self.proc is not None and self.proc.poll() is None:
            logger.info(f"Forwarding signal {signum} to training process. "
                        f"F5-TTS should save a checkpoint and exit cleanly.")
            try:
                self.proc.send_signal(signum)
            except Exception as e:
                logger.warning(f"  signal forward failed: {e!r}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Launch F5-TTS Vietnamese finetuning.")
    parser.add_argument("--config", required=True, help="Path to config_finetune.yaml")
    parser.add_argument("--num-gpus", type=int, default=1, help="Number of GPUs to use")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the command without executing")
    parser.add_argument("--skip-preflight", action="store_true",
                        help="Skip pre-flight checks (advanced)")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)

    if not args.skip_preflight:
        preflight_checks(cfg)

    cmd = build_command(cfg, args.num_gpus)

    if args.dry_run:
        logger.info("DRY RUN — would execute:")
        for line in _pretty_cmd(cmd):
            logger.info(f"  {line}")
        return

    record_path = write_command_record(cmd, cfg)
    logger.info(f"Command record saved to: {record_path}")

    logger.info("Launching training...")
    logger.info("=" * 70)
    for line in _pretty_cmd(cmd):
        logger.info(line)
    logger.info("=" * 70)

    runner = GracefulRunner(cmd)
    rc = runner.run()
    sys.exit(rc)


def _pretty_cmd(cmd: list[str]) -> list[str]:
    """Format command across multiple lines for readability."""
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