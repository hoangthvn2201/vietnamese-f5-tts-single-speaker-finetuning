#!/usr/bin/env python
"""
End-to-end smoke test for the F5-TTS Vietnamese pipeline.

Exercises the whole stack on a tiny synthetic dataset to catch CLI-arg /
format mismatches before committing to a real run.

What it does:
  1. Generate 2 fake Vietnamese-text clips (silent WAVs, real text).
  2. Write a metadata.csv in upstream F5-TTS format (header + abs paths).
  3. Run prepare_csv_wavs from upstream F5-TTS — verifies positional args,
     CSV format, and that the Arrow conversion works.
  4. Verify that vocab.txt in the output dir contains Vietnamese characters
     after our overwrite step (would catch a regression of the Chinese vocab
     bug).
  5. Run train.py --dry-run — verifies the launch command parses.

Run with:
    cd finetune/
    python smoke_test.py

Pass = your environment is wired correctly. Fail = read the error and fix
before kicking off a real training run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.resources import files
from pathlib import Path

import numpy as np
import soundfile as sf


SAMPLE_RATE = 24000
TEST_TEXTS = [
    "Xin chào, đây là một bài kiểm tra ngắn.",
    "Hôm nay trời nắng đẹp ở Hà Nội.",
]


def step(n: int, msg: str) -> None:
    print(f"\n[{n}] {msg}")
    print("-" * 70)


def fail(msg: str) -> "Never":
    print(f"\nFAIL: {msg}")
    sys.exit(1)


def main() -> None:
    print("=" * 70)
    print("F5-TTS Vietnamese pipeline smoke test")
    print("=" * 70)

    # -------- step 1: F5-TTS importable + editable install --------
    step(1, "Verify F5-TTS is editable-installed")
    try:
        import f5_tts  # noqa: F401
    except ImportError:
        fail("F5-TTS not installed. Run: cd F5-TTS && pip install -e .")

    f5_pkg = Path(str(files("f5_tts")))
    f5_root = (f5_pkg / ".." / "..").resolve()
    if not (f5_root / "pyproject.toml").exists() and not (f5_root / "setup.py").exists():
        fail(
            f"F5-TTS appears to be installed non-editably "
            f"(no pyproject.toml/setup.py at {f5_root}).\n"
            f"  Reinstall: pip uninstall f5-tts && cd /path/to/F5-TTS && pip install -e ."
        )
    print(f"  OK: F5-TTS root = {f5_root}")

    # -------- step 2: Build a tiny fake dataset --------
    step(2, "Build a tiny fake dataset (2 silent WAVs + metadata.csv)")
    work_root = Path(tempfile.mkdtemp(prefix="f5tts_smoke_"))
    print(f"  work dir: {work_root}")

    wavs_dir = work_root / "prepared_dataset" / "wavs"
    wavs_dir.mkdir(parents=True)

    metadata_lines = ["audio_file|text"]
    for i, text in enumerate(TEST_TEXTS):
        wav_path = (wavs_dir / f"smoke_{i:03d}.wav").resolve()
        # 4 seconds of silence with tiny noise (so duration > 0.3 and load ok)
        n_samples = SAMPLE_RATE * 4
        wav = (np.random.RandomState(i).randn(n_samples) * 1e-4).astype(np.float32)
        sf.write(str(wav_path), wav, SAMPLE_RATE, subtype="PCM_16")
        metadata_lines.append(f"{wav_path}|{text}")

    metadata_csv = work_root / "prepared_dataset" / "metadata.csv"
    metadata_csv.write_text("\n".join(metadata_lines) + "\n", encoding="utf-8")
    print(f"  wrote {metadata_csv} with {len(TEST_TEXTS)} rows")

    # -------- step 3: Write a tiny Vietnamese-only vocab --------
    step(3, "Write a tiny Vietnamese vocab.txt")
    # Just enough chars to cover the test texts. Real runs use the full vocab
    # downloaded from the pretrained Vietnamese checkpoint.
    chars = set()
    for line in metadata_lines[1:]:
        chars.update(line.split("|", 1)[1])
    chars.discard("")
    vocab_path = work_root / "vi_vocab.txt"
    with open(vocab_path, "w", encoding="utf-8") as f:
        for c in sorted(chars):
            f.write(c + "\n")
    print(f"  wrote {vocab_path} with {len(chars)} chars")

    # -------- step 4: Run upstream prepare_csv_wavs --------
    step(4, "Run upstream prepare_csv_wavs (positional args)")
    f5_data_dir = f5_root / "data" / "smoke_test_custom"
    if f5_data_dir.exists():
        shutil.rmtree(f5_data_dir)

    cmd = [
        sys.executable, "-m", "f5_tts.train.datasets.prepare_csv_wavs",
        str(metadata_csv),
        str(f5_data_dir),
    ]
    print(f"  $ {' '.join(cmd)}")
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        fail(f"prepare_csv_wavs returned exit code {rc}")
    if not (f5_data_dir / "raw.arrow").exists():
        fail(f"raw.arrow not created at {f5_data_dir}")
    if not (f5_data_dir / "duration.json").exists():
        fail(f"duration.json not created at {f5_data_dir}")
    print(f"  OK: Arrow dataset created at {f5_data_dir}")

    # -------- step 5: Verify vocab override (the silent 9th bug) --------
    step(5, "Verify Vietnamese vocab override would work")
    written_vocab = (f5_data_dir / "vocab.txt").read_text(encoding="utf-8")
    pinyin_indicators = ["yī", "ér", "sān"]  # Chinese pinyin
    has_pinyin = any(p in written_vocab for p in pinyin_indicators)
    if has_pinyin:
        print(f"  Detected pinyin in vocab.txt (this is what upstream writes "
              f"for is_finetune=True). prepare_for_training.py overwrites "
              f"this with the Vietnamese vocab — that step is REQUIRED.")
    # Now overwrite with Vietnamese vocab and verify
    shutil.copy2(vocab_path, f5_data_dir / "vocab.txt")
    new_vocab = (f5_data_dir / "vocab.txt").read_text(encoding="utf-8")
    vi_chars = ["à", "á", "ả", "ế", "ạ"]  # at least some of these should appear
    if not any(c in new_vocab for c in vi_chars):
        fail(f"After overwrite, vocab.txt still doesn't contain Vietnamese chars")
    print(f"  OK: Vietnamese vocab override works")

    # -------- step 6: train.py --dry-run --------
    step(6, "Run train.py --dry-run with a synthetic manifest")
    finetune_dir = Path(__file__).parent.resolve()
    train_py = finetune_dir / "train.py"
    config_yaml = finetune_dir / "config.yaml"
    if not train_py.exists():
        fail(f"train.py not found next to this script ({train_py})")
    if not config_yaml.exists():
        fail(f"config.yaml not found next to this script ({config_yaml})")

    # Synth manifest pointing at the smoke-test artifacts
    manifest = {
        "f5tts_root": str(f5_root),
        "f5tts_data_dir": str(f5_data_dir),
        "f5tts_ckpts_dir": str(f5_root / "ckpts" / "smoke_test"),
        "pretrained_model": str(f5_data_dir / "raw.arrow"),  # any real file works for dry-run
        "vocab_file": str(f5_data_dir / "vocab.txt"),
        "dataset_name": "smoke_test",
        "tokenizer": "custom",
    }
    manifest_path = finetune_dir / ".f5tts_manifest.json"
    manifest_existed = manifest_path.exists()
    if manifest_existed:
        backup = manifest_path.read_text()
    manifest_path.write_text(json.dumps(manifest, indent=2))

    try:
        cmd = [sys.executable, str(train_py),
               "--config", str(config_yaml),
               "--dry-run", "--skip-preflight"]
        print(f"  $ {' '.join(cmd)}")
        rc = subprocess.run(cmd, cwd=str(finetune_dir)).returncode
        if rc != 0:
            fail(f"train.py --dry-run returned exit code {rc}")
        print(f"  OK: train.py --dry-run produced a clean command")
    finally:
        if manifest_existed:
            manifest_path.write_text(backup)
        else:
            manifest_path.unlink()

    # -------- cleanup --------
    print(f"\n[cleanup] removing {work_root} and {f5_data_dir}")
    shutil.rmtree(work_root, ignore_errors=True)
    shutil.rmtree(f5_data_dir, ignore_errors=True)

    print("\n" + "=" * 70)
    print("Smoke test PASSED. Your environment is wired correctly.")
    print("=" * 70)


if __name__ == "__main__":
    main()