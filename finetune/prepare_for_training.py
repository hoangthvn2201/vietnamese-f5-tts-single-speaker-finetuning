#!/usr/bin/env python
"""
Prepare F5-TTS finetuning environment.

Steps:
  1. Download Vietnamese pretrained F5-TTS checkpoint + vocab from HF Hub.
  2. Convert prepared_dataset/ (LJSpeech format from prior stage) into
     F5-TTS's expected Arrow dataset format.
  3. Verify the final directory structure is correct.

This script is idempotent — re-running it skips work already done.

Usage:
    python prepare_for_training.py --config config_finetune.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

logger = logging.getLogger("prepare_for_training")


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
# Step 1: Download pretrained checkpoint
# -----------------------------------------------------------------------------

def download_pretrained(cfg: dict) -> tuple[Path, Path]:
    """Download Vietnamese F5-TTS pretrained model and vocab from HuggingFace."""
    from huggingface_hub import hf_hub_download

    p_cfg = cfg["pretrained"]
    repo_id = p_cfg["hf_repo"]
    model_filename = p_cfg["model_filename"]
    vocab_filename = p_cfg["vocab_filename"]
    local_dir = Path(p_cfg["local_dir"])
    local_dir.mkdir(parents=True, exist_ok=True)

    model_local = local_dir / model_filename
    vocab_local = local_dir / vocab_filename

    if model_local.exists() and vocab_local.exists():
        logger.info(f"  [skip] {repo_id} already downloaded to {local_dir}")
        return model_local, vocab_local

    logger.info(f"Downloading {model_filename} from {repo_id}...")
    model_path = hf_hub_download(
        repo_id=repo_id,
        filename=model_filename,
        local_dir=str(local_dir),
    )

    logger.info(f"Downloading {vocab_filename} from {repo_id}...")
    vocab_path = hf_hub_download(
        repo_id=repo_id,
        filename=vocab_filename,
        local_dir=str(local_dir),
    )

    logger.info(f"  model: {model_path}")
    logger.info(f"  vocab: {vocab_path}")
    return Path(model_path), Path(vocab_path)


def verify_vocab_for_vietnamese(vocab_path: Path) -> None:
    """Sanity-check that the vocab includes Vietnamese tone characters."""
    vocab_text = vocab_path.read_text(encoding="utf-8")
    must_have = ["à", "á", "ả", "ã", "ạ", "ế", "ệ", "đ", "ơ", "ư"]
    missing = [c for c in must_have if c not in vocab_text]
    if missing:
        logger.error(f"  vocab is missing Vietnamese tone chars: {missing}")
        logger.error(f"  This vocab is NOT suitable for Vietnamese training.")
        logger.error(f"  Did you download a non-Vietnamese checkpoint?")
        raise RuntimeError("Vocab does not contain Vietnamese tone characters")
    logger.info(f"  vocab verified: contains all expected Vietnamese tone chars")


# -----------------------------------------------------------------------------
# Step 2: Convert prepared dataset to F5-TTS Arrow format
# -----------------------------------------------------------------------------

def convert_to_f5tts_format(cfg: dict, vocab_path: Path) -> Path:
    """
    Convert prepared_dataset/ (LJSpeech format) to F5-TTS Arrow format.

    F5-TTS expects:
        data/{dataset_name}_{tokenizer}/
            ├── raw.arrow
            ├── duration.json
            └── vocab.txt    (for tokenizer=custom)

    The conversion is delegated to F5-TTS's `prepare_csv_wavs.py` which
    handles mel computation, duration extraction, and Arrow serialization.
    """
    prepared_dir = Path(cfg["data"]["prepared_dir"]).resolve()
    metadata_csv = prepared_dir / "metadata.csv"
    wavs_dir = prepared_dir / "wavs"

    if not metadata_csv.exists():
        raise FileNotFoundError(
            f"{metadata_csv} not found. Run the data prep stage first to "
            f"create the prepared dataset."
        )
    if not wavs_dir.exists():
        raise FileNotFoundError(f"{wavs_dir} not found.")

    dataset_name = cfg["data"]["dataset_name"]
    tokenizer = cfg["data"]["tokenizer"]
    f5_data_dir = Path(f"data/{dataset_name}_{tokenizer}").resolve()

    if (f5_data_dir / "raw.arrow").exists() and (f5_data_dir / "duration.json").exists():
        logger.info(f"  [skip] {f5_data_dir} already prepared")
    else:
        f5_data_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Converting {prepared_dir} -> {f5_data_dir}")
        _run_f5tts_prepare(prepared_dir, f5_data_dir)

    # Copy vocab.txt into the F5-TTS data dir so the trainer finds it
    if tokenizer == "custom":
        vocab_dst = f5_data_dir / "vocab.txt"
        if not vocab_dst.exists() or vocab_dst.read_bytes() != vocab_path.read_bytes():
            shutil.copy2(vocab_path, vocab_dst)
            logger.info(f"  copied vocab to {vocab_dst}")

    return f5_data_dir


def _run_f5tts_prepare(prepared_dir: Path, f5_data_dir: Path) -> None:
    """
    Invoke F5-TTS's data preparation script.

    F5-TTS exposes a CLI module at f5_tts.train.datasets.prepare_csv_wavs
    that takes --inp_dir (the LJSpeech-format directory) and --out_dir.
    The exact arg names have shifted across F5-TTS versions; if this fails,
    check the args of your installed F5-TTS:
        python -m f5_tts.train.datasets.prepare_csv_wavs --help
    """
    cmd_variants = [
        # Newer F5-TTS arg names
        [
            sys.executable, "-m", "f5_tts.train.datasets.prepare_csv_wavs",
            "--inp_dir", str(prepared_dir),
            "--out_dir", str(f5_data_dir),
        ],
        # Older arg names (fallback)
        [
            sys.executable, "-m", "f5_tts.train.datasets.prepare_csv_wavs",
            "--input_path", str(prepared_dir),
            "--output_path", str(f5_data_dir),
        ],
    ]

    last_err = None
    for cmd in cmd_variants:
        logger.info(f"  $ {' '.join(cmd)}")
        try:
            subprocess.run(cmd, check=True)
            return
        except subprocess.CalledProcessError as e:
            last_err = e
            logger.warning(f"  failed with arg style; trying next")
        except FileNotFoundError as e:
            raise RuntimeError(
                "Could not invoke F5-TTS's data preparation. Is f5-tts installed?\n"
                "  pip install git+https://github.com/SWivid/F5-TTS.git"
            ) from e

    raise RuntimeError(
        f"F5-TTS data preparation failed with all known arg styles. "
        f"Last error: {last_err}"
    )


# -----------------------------------------------------------------------------
# Step 3: Verify everything is ready
# -----------------------------------------------------------------------------

def verify_setup(cfg: dict, model_path: Path, vocab_path: Path, f5_data_dir: Path) -> None:
    """Final sanity check: all required artifacts exist and look sane."""
    logger.info("Verifying final setup...")

    checks = {
        "Pretrained model": model_path,
        "Vocab file": vocab_path,
        "F5-TTS data dir": f5_data_dir,
        "Arrow dataset": f5_data_dir / "raw.arrow",
        "Duration file": f5_data_dir / "duration.json",
    }
    if cfg["data"]["tokenizer"] == "custom":
        checks["Vocab in data dir"] = f5_data_dir / "vocab.txt"

    failed = []
    for name, path in checks.items():
        if not Path(path).exists():
            failed.append(f"{name}: {path}")
            logger.error(f"  MISSING: {name} at {path}")
        else:
            size_mb = Path(path).stat().st_size / 1024 / 1024 if Path(path).is_file() else 0
            extra = f" ({size_mb:.1f} MB)" if size_mb > 0 else ""
            logger.info(f"  OK: {name}{extra}")

    if failed:
        raise RuntimeError(f"Setup verification failed: {len(failed)} missing item(s)")

    # Stats from duration.json
    duration_file = f5_data_dir / "duration.json"
    if duration_file.exists():
        with open(duration_file) as f:
            durations_data = json.load(f)
        durations = durations_data.get("duration", [])
        if durations:
            total_h = sum(durations) / 3600
            n = len(durations)
            logger.info(f"  Dataset: {n} clips, {total_h:.2f} hours")
            logger.info(f"  Mean clip duration: {sum(durations)/n:.2f}s")

    logger.info("Setup complete. Run train.py to start finetuning.")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare F5-TTS finetuning environment.")
    parser.add_argument("--config", required=True, help="Path to config_finetune.yaml")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)

    logger.info("========== Step 1: Download pretrained checkpoint ==========")
    model_path, vocab_path = download_pretrained(cfg)
    verify_vocab_for_vietnamese(vocab_path)

    logger.info("========== Step 2: Convert dataset to F5-TTS format ==========")
    f5_data_dir = convert_to_f5tts_format(cfg, vocab_path)

    logger.info("========== Step 3: Verify setup ==========")
    verify_setup(cfg, model_path, vocab_path, f5_data_dir)


if __name__ == "__main__":
    main()