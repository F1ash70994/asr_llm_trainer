#!/usr/bin/env python3
r"""Reproducible Open-Source ASR Dataset Registry, Downloader, Manifest Builder & Verifier.

Designed so you only need to back up this single script (committed in git) rather than
hundreds of GB of raw open-source audio. On a fresh server, run:

    # 0. Load your isolated terminal environment first (on shared multi-user container)
    source /mnt/yanshuchang/lizhou/my_env.sh

    # 1. Inspect all registered datasets and current status on disk
    python scripts/prepare_datasets.py list
    python scripts/prepare_datasets.py verify

    # 2. Download + extract + build manifests + verify selected (or all) datasets
    #    Defaults: --root_dir /mnt/yanshuchang/lizhou
    #      -> --data_root   /mnt/yanshuchang/lizhou/data
    #      -> --models_root /mnt/yanshuchang/lizhou/models
    #      -> --cache_root  /mnt/yanshuchang/lizhou/cache  (isolated HF/XDG cache, never touches /root)
    python scripts/prepare_datasets.py all \
      --datasets aishell1_full magicdata magicdata_ramc aishell4 librispeech voxpopuli fleurs

    # 3. Run individual stages (supports resume via aria2c -c / wget -c / HF snapshot_download)
    python scripts/prepare_datasets.py download --datasets magicdata aishell4 --mirror elda
    python scripts/prepare_datasets.py extract  --datasets magicdata aishell4
    python scripts/prepare_datasets.py manifest --datasets magicdata aishell4
    python scripts/prepare_datasets.py verify

    # Optional: use HuggingFace mirror in mainland China
    HF_ENDPOINT=https://hf-mirror.com python scripts/prepare_datasets.py download \
      --datasets librispeech voxpopuli fleurs aishell1_hf

Note:
  - Non-public / custom folders (e.g. ``WSC-Train``) are marked ``manual`` and must be
    backed up separately if they are not publicly downloadable.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.paths import (
    configure_isolated_cache_env as _configure_isolated_env,
    get_root_dir,
    resolve_paths,
)

DEFAULT_ROOT_DIR = get_root_dir()


def _configure_hf_fast_download() -> None:
    """Enable Rust-based ``hf_transfer`` fast download when installed (safe fallback if missing)."""
    try:
        import hf_transfer  # noqa: F401

        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    except ImportError:
        # Avoid huggingface_hub crashing if user exported HF_HUB_ENABLE_HF_TRANSFER=1 without installing it
        if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") == "1":
            print(
                "[WARN] HF_HUB_ENABLE_HF_TRANSFER=1 is set but `hf_transfer` is not installed; "
                "falling back to standard HTTP download. Install via: pip install -U hf_transfer"
            )
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"


_configure_hf_fast_download()


# ==============================================================================
# Dataset Registry
# ==============================================================================


@dataclass(frozen=True)
class OpenSLRFile:
    filename: str
    rel_url: str  # e.g. "resources/33/data_aishell.tgz" or full "https://..." URL
    approx_gb: float
    expected_bytes: Optional[int] = None


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    dir_name: str
    source_type: str  # "openslr" | "hf_snapshot" | "hf_fleurs" | "manual"
    description: str
    approx_size: str
    openslr_files: Tuple[OpenSLRFile, ...] = ()
    hf_repo_id: Optional[str] = None
    hf_revision: Optional[str] = None
    hf_allow_patterns: Tuple[str, ...] = ()
    # Verification expectations: split_name -> (min_samples, min_hours)
    expected_manifests: Dict[str, Tuple[int, float]] = field(default_factory=dict)
    expected_parquet_min_files: int = 0


OPENSLR_MIRRORS: Dict[str, str] = {
    "elda": "https://openslr.elda.org",
    "openslr": "https://www.openslr.org",
    "us": "https://us.openslr.org",
}


DATASET_REGISTRY: Dict[str, DatasetSpec] = {
    "aishell1_full": DatasetSpec(
        key="aishell1_full",
        dir_name="AISHELL-1_full",
        source_type="openslr",
        description="AISHELL-1 Full Mandarin ASR (OpenSLR SLR33: 150h train / 18h dev / 10h test)",
        approx_size="~15 GB archive / ~30 GB extracted",
        openslr_files=(
            OpenSLRFile("data_aishell.tgz", "resources/33/data_aishell.tgz", approx_gb=15.0),
        ),
        expected_manifests={
            "train": (118000, 145.0),
            "dev": (14000, 17.0),
            "test": (7000, 9.5),
        },
    ),
    "aishell1_hf": DatasetSpec(
        key="aishell1_hf",
        dir_name="AISHELL-1",
        source_type="hf_snapshot",
        description="AISHELL-1 HuggingFace Parquet dataset (used by configs/eval/zh_aishell.yaml)",
        approx_size="~1.5 GB",
        hf_repo_id="TwinkStart/AISHELL-1",
        hf_allow_patterns=("*.parquet", "*.json", "README.md"),
        expected_parquet_min_files=1,
    ),
    "magicdata": DatasetSpec(
        key="magicdata",
        dir_name="MagicData",
        source_type="openslr",
        description="MagicData Mandarin Read Speech (OpenSLR SLR68: 755h, 1,080 speakers)",
        approx_size="~53 GB archives / ~115 GB extracted",
        openslr_files=(
            OpenSLRFile(
                "train_set.tar.gz",
                "resources/68/train_set.tar.gz",
                approx_gb=49.0,
                expected_bytes=52627842921,
            ),
            OpenSLRFile(
                "dev_set.tar.gz",
                "resources/68/dev_set.tar.gz",
                approx_gb=1.0,
                expected_bytes=1035537823,
            ),
            OpenSLRFile("test_set.tar.gz", "resources/68/test_set.tar.gz", approx_gb=2.2),
            OpenSLRFile("metadata.tar.gz", "resources/68/metadata.tar.gz", approx_gb=0.004),
        ),
        expected_manifests={
            "train": (550000, 680.0),
            "dev": (10000, 13.0),
            "test": (20000, 22.0),
        },
    ),
    "magicdata_ramc": DatasetSpec(
        key="magicdata_ramc",
        dir_name="MagicData-RAMC",
        source_type="openslr",
        description="MagicData-RAMC Mandarin Spontaneous Conversation (OpenSLR SLR123: 180h, timestamped)",
        approx_size="~15 GB archive / ~20 GB extracted",
        openslr_files=(
            OpenSLRFile("MagicData-RAMC.tar.gz", "resources/123/MagicData-RAMC.tar.gz", approx_gb=15.0),
        ),
        expected_manifests={
            "train": (100000, 120.0),
            "dev": (10000, 10.0),
            "test": (10000, 10.0),
        },
    ),
    "aishell4": DatasetSpec(
        key="aishell4",
        dir_name="AISHELL-4",
        source_type="openslr",
        description="AISHELL-4 Multi-Channel Mandarin Meeting (OpenSLR SLR111: 120h, 8-ch FLAC, TextGrid)",
        approx_size="~51 GB archives / ~55 GB extracted",
        openslr_files=(
            OpenSLRFile("test.tar.gz", "resources/111/test.tar.gz", approx_gb=5.2),
            OpenSLRFile("train_L.tar.gz", "resources/111/train_L.tar.gz", approx_gb=7.0),
            OpenSLRFile("train_S.tar.gz", "resources/111/train_S.tar.gz", approx_gb=14.0),
            OpenSLRFile("train_M.tar.gz", "resources/111/train_M.tar.gz", approx_gb=25.0),
        ),
        expected_manifests={
            "train": (40000, 70.0),
            "test": (5000, 10.0),
        },
    ),
    "alimeeting": DatasetSpec(
        key="alimeeting",
        dir_name="AliMeeting",
        source_type="openslr",
        description="AliMeeting Multi-Channel Mandarin Meeting (OpenSLR SLR119: 118h near+far, TextGrid)",
        approx_size="~108 GB archives (Aliyun OSS)",
        openslr_files=(
            OpenSLRFile(
                "Eval_Ali.tar.gz",
                "https://speech-lab-share-data.oss-cn-shanghai.aliyuncs.com/AliMeeting/openlr/Eval_Ali.tar.gz",
                approx_gb=3.4,
            ),
            OpenSLRFile(
                "Test_Ali.tar.gz",
                "https://speech-lab-share-data.oss-cn-shanghai.aliyuncs.com/AliMeeting/openlr/Test_Ali.tar.gz",
                approx_gb=8.9,
            ),
            OpenSLRFile(
                "Train_Ali_near.tar.gz",
                "https://speech-lab-share-data.oss-cn-shanghai.aliyuncs.com/AliMeeting/openlr/Train_Ali_near.tar.gz",
                approx_gb=22.9,
            ),
            OpenSLRFile(
                "Train_Ali_far.tar.gz",
                "https://speech-lab-share-data.oss-cn-shanghai.aliyuncs.com/AliMeeting/openlr/Train_Ali_far.tar.gz",
                approx_gb=73.2,
            ),
        ),
        expected_manifests={
            "train_near": (50000, 60.0),
            "train_far": (50000, 60.0),
        },
    ),
    "emilia": DatasetSpec(
        key="emilia",
        dir_name="Emilia-Dataset",
        source_type="hf_snapshot",
        description="Emilia ZH+EN Natural Speech PnC (HF amphion/Emilia-Dataset; gated, WebDataset tars)",
        approx_size="ZH+EN only (use --emilia-patterns for subset)",
        hf_repo_id="amphion/Emilia-Dataset",
        hf_allow_patterns=(
            "Emilia/ZH/*.tar",
            "Emilia/EN/*.tar",
            "README.md",
        ),
        expected_manifests={
            "train": (1000, 1.0),
        },
    ),
    "librispeech": DatasetSpec(
        key="librispeech",
        dir_name="librispeech_asr",
        source_type="hf_snapshot",
        description="LibriSpeech ASR English (HuggingFace openslr/librispeech_asr: clean/other test)",
        approx_size="~1 GB (test only) / ~60 GB (full)",
        hf_repo_id="openslr/librispeech_asr",
        hf_allow_patterns=("clean/test-*.parquet", "other/test-*.parquet", "*.json", "README.md"),
        expected_parquet_min_files=1,
    ),
    "librispeech_pc": DatasetSpec(
        key="librispeech_pc",
        dir_name="librispeech_pc",
        source_type="openslr",
        description="LibriSpeech-PC English PnC (OpenSLR SLR145 manifests + SLR12 audio: clean-100/360/dev/test)",
        approx_size="~30 GB archives",
        openslr_files=(
            OpenSLRFile("manifests.tar.gz", "resources/145/manifests.tar.gz", approx_gb=0.025),
            OpenSLRFile("dev-clean.tar.gz", "resources/12/dev-clean.tar.gz", approx_gb=0.34),
            OpenSLRFile("test-clean.tar.gz", "resources/12/test-clean.tar.gz", approx_gb=0.35),
            OpenSLRFile("train-clean-100.tar.gz", "resources/12/train-clean-100.tar.gz", approx_gb=6.3),
            OpenSLRFile("train-clean-360.tar.gz", "resources/12/train-clean-360.tar.gz", approx_gb=23.0),
        ),
        expected_manifests={
            "train_clean_100": (25000, 90.0),
            "dev_clean": (2000, 4.5),
            "test_clean": (2000, 4.5),
        },
    ),
    "musan": DatasetSpec(
        key="musan",
        dir_name="musan",
        source_type="openslr",
        description="MUSAN Noise / Music / Speech Augmentation Corpus (OpenSLR SLR17: ~109h)",
        approx_size="~11 GB archive / ~11 GB extracted",
        openslr_files=(
            OpenSLRFile("musan.tar.gz", "resources/17/musan.tar.gz", approx_gb=11.0),
        ),
        expected_manifests={
            "all": (1500, 90.0),
        },
    ),
    "voxpopuli": DatasetSpec(
        key="voxpopuli",
        dir_name="voxpopuli",
        source_type="hf_snapshot",
        description="VoxPopuli English PnC ASR (HuggingFace facebook/voxpopuli parquet: en train/val/test, ~507h)",
        approx_size="~45 GB",
        hf_repo_id="facebook/voxpopuli",
        hf_revision="refs/convert/parquet",
        hf_allow_patterns=("en/*.parquet", "en/*/*.parquet", "*.json", "README.md"),
        expected_parquet_min_files=10,
    ),
    "fleurs": DatasetSpec(
        key="fleurs",
        dir_name="fleurs",
        source_type="hf_fleurs",
        description="Google FLEURS en_us PnC Short Utterances (train + dev, ~8h)",
        approx_size="~2 GB",
        hf_repo_id="google/fleurs",
        expected_manifests={
            "en_us_train": (2000, 5.0),
            "en_us_dev": (300, 0.5),
        },
    ),
    "wsc_train": DatasetSpec(
        key="wsc_train",
        dir_name="WSC-Train",
        source_type="hf_snapshot",
        description="WenetSpeech-Chuan Sichuanese Dialect Corpus (HuggingFace ASLP-lab/WSC-Train, Apache 2.0)",
        approx_size="~varies by shards",
        hf_repo_id="ASLP-lab/WSC-Train",
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    dir_name: str
    hf_repo_id: str
    description: str
    approx_size: str


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "canary_qwen_2_5b": ModelSpec(
        key="canary_qwen_2_5b",
        dir_name="canary-qwen-2.5b",
        hf_repo_id="nvidia/canary-qwen-2.5b",
        description="NVIDIA Canary-Qwen-2.5B SALM (FastConformer + Qwen3-1.7B)",
        approx_size="~5.2 GB",
    ),
    "qwen3_1_7b": ModelSpec(
        key="qwen3_1_7b",
        dir_name="Qwen3_1_7B",
        hf_repo_id="Qwen/Qwen3-1.7B",
        description="Qwen3-1.7B Base/Instruct LLM",
        approx_size="~3.5 GB",
    ),
    "qwen3_8b": ModelSpec(
        key="qwen3_8b",
        dir_name="Qwen3-8B",
        hf_repo_id="Qwen/Qwen3-8B",
        description="Qwen3-8B LLM",
        approx_size="~16 GB",
    ),
    "qwen3_asr_1_7b": ModelSpec(
        key="qwen3_asr_1_7b",
        dir_name="Qwen3-ASR-1.7B",
        hf_repo_id="Qwen/Qwen3-ASR-1.7B",
        description="Alibaba Qwen3-ASR-1.7B Multilingual ASR",
        approx_size="~3.8 GB",
    ),
    "qwen3_forced_aligner_0_6b": ModelSpec(
        key="qwen3_forced_aligner_0_6b",
        dir_name="Qwen3-ForcedAligner-0.6B",
        hf_repo_id="Qwen/Qwen3-ForcedAligner-0.6B",
        description="Alibaba Qwen3-ForcedAligner-0.6B Word/Char Timestamp Aligner",
        approx_size="~1.8 GB",
    ),
    "qwen3_tts_voicedesign": ModelSpec(
        key="qwen3_tts_voicedesign",
        dir_name="Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        hf_repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        description="Alibaba Qwen3-TTS-12Hz-1.7B VoiceDesign TTS",
        approx_size="~3.8 GB",
    ),
    "whisper_large_v3": ModelSpec(
        key="whisper_large_v3",
        dir_name="whisper-large-v3",
        hf_repo_id="openai/whisper-large-v3",
        description="OpenAI Whisper-large-v3 Multilingual ASR",
        approx_size="~3.1 GB",
    ),
    "emotion_thinker": ModelSpec(
        key="emotion_thinker",
        dir_name="EmotionThinker",
        hf_repo_id="ddwang2000/EmotionThinker",
        description="EmotionThinker Prosody-Aware Speech Emotion Reasoning LLM (~9B)",
        approx_size="~18 GB",
    ),
    "xiaomi_cocktail_asr": ModelSpec(
        key="xiaomi_cocktail_asr",
        dir_name="Xiaomi-CocktailASR-1",
        hf_repo_id="Ease3/Xiaomi-CocktailASR-1",
        description="Xiaomi-CocktailASR-1 Target-Speaker ASR (TS-ASR)",
        approx_size="~8 GB",
    ),
}


# ==============================================================================
# Helpers: Download & Extract
# ==============================================================================


def _run_cmd(
    cmd: Sequence[str],
    *,
    cwd: Optional[Path] = None,
    restore_signals: bool = True,
) -> None:
    print(f"[CMD] {' '.join(cmd)}")
    subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd else None,
        check=True,
        restore_signals=restore_signals,
    )


def _done_marker_path(parent: Path, kind: str, name: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return parent / f".{kind}.{safe}.done"


def _is_done_marker_valid(marker: Path, expected_size: Optional[int] = None) -> bool:
    if not marker.is_file():
        return False
    if expected_size is None:
        return True
    try:
        meta = json.loads(marker.read_text(encoding="utf-8"))
        return int(meta.get("size", -1)) == int(expected_size)
    except Exception:
        return False


def _write_done_marker(marker: Path, *, size: Optional[int] = None) -> None:
    try:
        payload = {"size": int(size)} if size is not None else {"done": True}
        marker.write_text(json.dumps(payload), encoding="utf-8")
    except OSError:
        pass


def _fast_wav_duration(path_str: str) -> float:
    """Fast 44-byte RIFF/PCM WAV duration reader (3-5x faster than soundfile.info on NFS).

    Falls back cleanly to ``soundfile.info`` for extended WAV headers or non-WAV formats.
    """
    if path_str.lower().endswith(".wav"):
        try:
            with open(path_str, "rb") as f:
                hdr = f.read(44)
            if len(hdr) == 44 and hdr[0:4] == b"RIFF" and hdr[8:12] == b"WAVE" and hdr[12:16] == b"fmt ":
                fmt_size = struct.unpack_from("<I", hdr, 16)[0]
                byte_rate = struct.unpack_from("<I", hdr, 28)[0]
                if fmt_size == 16 and hdr[36:40] == b"data" and byte_rate > 0:
                    data_size = struct.unpack_from("<I", hdr, 40)[0]
                    if data_size > 0:
                        return data_size / float(byte_rate)
        except Exception:
            pass
    import soundfile as sf

    return float(sf.info(path_str).duration)


def _download_url(url: str, dest_dir: Path, filename: str, connections: int = 16) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / filename
    if shutil.which("aria2c"):
        cmd = [
            "aria2c",
            "--no-conf=true",
            "-c",
            "--auto-file-renaming=false",
            "--allow-overwrite=true",
            "--max-tries=5",
            "--retry-wait=3",
            "--connect-timeout=15",
            "--timeout=60",
            "-x",
            str(connections),
            "-s",
            str(connections),
            "-k",
            "10M",
            "--file-allocation=none",
            "-d",
            str(dest_dir),
            "-o",
            filename,
            url,
        ]
        try:
            # Keep Python's SIGPIPE=SIG_IGN in child so aria2c does not die with -13
            # when tearing down 16 HTTPS/TLS connections at download completion.
            _run_cmd(cmd, restore_signals=False)
        except subprocess.CalledProcessError as exc:
            aria_ctrl = dest_dir / f"{filename}.aria2"
            if exc.returncode == -13 and target.is_file() and target.stat().st_size > 0 and not aria_ctrl.exists():
                print(
                    f"[WARN] aria2c exited with SIGPIPE (-13) on teardown, but {target} "
                    f"({target.stat().st_size:,} bytes) completed cleanly with no .aria2 leftover; continuing."
                )
            else:
                raise
    elif shutil.which("wget"):
        _run_cmd(["wget", "--no-config", "--no-hsts", "-c", "--tries=5", "-O", str(target), url])
    else:
        raise RuntimeError("Neither `aria2c` nor `wget` found in PATH.")
    return target


def download_dataset(
    spec: DatasetSpec,
    data_root: Path,
    *,
    mirror: str = "elda",
    connections: int = 16,
    emilia_patterns: Optional[Sequence[str]] = None,
    force: bool = False,
) -> None:
    ds_dir = data_root / spec.dir_name
    ds_dir.mkdir(parents=True, exist_ok=True)

    if spec.source_type == "manual":
        print(f"[SKIP] {spec.key} ({ds_dir}): marked manual/private. Back up separately.")
        return

    if spec.source_type == "openslr":
        base_url = OPENSLR_MIRRORS.get(mirror, OPENSLR_MIRRORS["elda"]).rstrip("/")
        for fspec in spec.openslr_files:
            url = (
                fspec.rel_url
                if fspec.rel_url.startswith(("http://", "https://"))
                else f"{base_url}/{fspec.rel_url.lstrip('/')}"
            )
            target = ds_dir / fspec.filename
            aria_ctrl = ds_dir / f"{fspec.filename}.aria2"
            dl_marker = _done_marker_path(ds_dir, "downloaded", fspec.filename)
            ex_marker = _done_marker_path(ds_dir, "extracted", fspec.filename)
            if not force:
                # Skip if already extracted (e.g. previous run used --clean-archives)
                if ex_marker.is_file() and not target.exists():
                    print(f"[SKIP] Already extracted: {spec.key}/{fspec.filename}")
                    continue
                if target.is_file() and not aria_ctrl.exists():
                    sz = target.stat().st_size
                    if (fspec.expected_bytes is not None and sz == fspec.expected_bytes) or _is_done_marker_valid(dl_marker, sz):
                        print(f"[OK] Already complete: {target} ({sz:,} bytes)")
                        continue
            print(f"[DOWNLOAD] {spec.key}: {fspec.filename} (~{fspec.approx_gb} GB) from {url}")
            _download_url(url, ds_dir, fspec.filename, connections=connections)
            if target.is_file() and not aria_ctrl.exists():
                _write_done_marker(dl_marker, size=target.stat().st_size)
        return

    if spec.source_type == "hf_snapshot":
        from huggingface_hub import snapshot_download

        assert spec.hf_repo_id is not None
        patterns = list(emilia_patterns) if (spec.key == "emilia" and emilia_patterns) else (
            list(spec.hf_allow_patterns) if spec.hf_allow_patterns else None
        )
        hf_fast = os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "0") == "1"
        rev_tag = f"@{spec.hf_revision}" if spec.hf_revision else ""
        print(
            f"[DOWNLOAD] HF snapshot {spec.hf_repo_id}{rev_tag} -> {ds_dir} "
            f"(hf_transfer={'ON' if hf_fast else 'OFF'}, max_workers={connections})"
        )
        snapshot_download(
            repo_id=spec.hf_repo_id,
            repo_type="dataset",
            revision=spec.hf_revision,
            local_dir=str(ds_dir),
            allow_patterns=patterns,
            max_workers=connections,
        )
        return

    if spec.source_type == "hf_fleurs":
        # FLEURS en_us is downloaded & exported directly via datasets -> wav + manifests
        _build_fleurs_from_hf(ds_dir, force=force)
        return

    raise ValueError(f"Unsupported source_type: {spec.source_type}")


def _make_pbar(iterable=None, *, total: Optional[int] = None, desc: str = "", unit: str = "it", unit_scale: bool = False):
    """Return a tqdm progress bar if installed, else a lightweight fallback wrapper."""
    try:
        from tqdm import tqdm

        return tqdm(iterable, total=total, desc=desc, unit=unit, unit_scale=unit_scale, dynamic_ncols=True)
    except ImportError:
        class _FallbackBar:
            def __init__(self, it, tot, title):
                self._it = it
                self._tot = tot
                self._title = title
                self._n = 0

            def __iter__(self):
                for x in self._it:
                    self._n += 1
                    if self._n % 5000 == 0 or (self._tot and self._n == self._tot):
                        pct = f" ({self._n / self._tot * 100:.1f}%)" if self._tot else ""
                        print(f"  [{self._title}] {self._n:,}{f'/{self._tot:,}' if self._tot else ''}{pct}", flush=True)
                    yield x

            def update(self, n: int = 1) -> None:
                self._n += n

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        return _FallbackBar(iterable, total, desc)


def _extract_tar_archive(archive: Path, dest_dir: Path, *, io_workers: int = 32) -> None:
    """High-speed tar/tar.gz extractor optimized for NFS/shared filesystems with many small files.

    Why standard `tar -xf` crawls at ~8 MB/s on MagicData (570k tiny WAVs):
      `tar` creates files strictly one-by-one, so every 50 KB WAV waits on synchronous NFS
      create/write/close/utime/chmod RPC round-trips.

    How this accelerates extraction 5-10x on NFS while keeping memory bounded:
      1. Streams compressed bytes into `pigz -dc` (or `gzip -dc`) for fast decompression while
         updating a real-time byte-level progress bar.
      2. Reads tar entries sequentially via `tarfile.open(mode="r|")` with an in-memory directory
         cache (eliminating 570k redundant `stat`/`mkdir` RPCs) and skips unnecessary chmod/utime.
      3. Dispatches small files (<= 8 MB) to a bounded 32-thread `ThreadPoolExecutor` so 32 NFS
         file creations execute in parallel (bounded semaphore caps RAM to ~30-60 MB).
      4. Streams large files (> 8 MB, e.g. AISHELL-4/RAMC/AliMeeting) directly in 1 MB chunks.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    total_bytes = archive.stat().st_size
    is_gz = archive.name.endswith((".gz", ".tgz"))
    small_file_limit = 8 * 1024 * 1024  # 8 MB

    decomp_cmd: Optional[List[str]] = None
    if is_gz:
        if shutil.which("pigz"):
            decomp_cmd = ["pigz", "-dc"]
        elif shutil.which("gzip"):
            decomp_cmd = ["gzip", "-dc"]

    print(
        f"[EXTRACT-FAST] {archive.name} -> {dest_dir} "
        f"(decompressor={decomp_cmd[0] if decomp_cmd else 'direct'}, io_workers={io_workers})"
    )

    created_dirs: set = {str(dest_root)}
    sem = threading.BoundedSemaphore(max(64, io_workers * 8))
    write_errors: List[BaseException] = []
    err_lock = threading.Lock()

    def _ensure_dir(d: Path) -> None:
        d_s = str(d)
        if d_s not in created_dirs:
            d.mkdir(parents=True, exist_ok=True)
            created_dirs.add(d_s)

    def _write_small_file(out_path: Path, data: bytes) -> None:
        try:
            with out_path.open("wb") as wf:
                wf.write(data)
        except BaseException as exc:
            with err_lock:
                write_errors.append(exc)
        finally:
            sem.release()

    def _safe_target(member_name: str) -> Optional[Path]:
        clean_name = member_name.lstrip("/")
        if not clean_name or clean_name in (".", "./"):
            return None
        target = (dest_root / clean_name).resolve()
        if target != dest_root and dest_root not in target.parents:
            raise ValueError(f"Unsafe tar member path outside destination: {member_name}")
        return target

    def _consume_tar_stream(stream_obj, pool: ThreadPoolExecutor) -> None:
        with tarfile.open(fileobj=stream_obj, mode="r|", bufsize=1024 * 1024) as tf:
            for member in tf:
                if write_errors:
                    raise write_errors[0]
                target = _safe_target(member.name)
                if target is None:
                    continue
                if member.isdir():
                    _ensure_dir(target)
                    continue
                if not member.isfile():
                    continue
                _ensure_dir(target.parent)
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                if member.size <= small_file_limit:
                    data = extracted.read()
                    sem.acquire()
                    pool.submit(_write_small_file, target, data)
                else:
                    # Stream large audio files directly without holding them in memory
                    with target.open("wb") as wf:
                        while True:
                            buf = extracted.read(1024 * 1024)
                            if not buf:
                                break
                            wf.write(buf)

    if decomp_cmd is not None:
        proc = subprocess.Popen(
            decomp_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=1024 * 1024,
        )
        assert proc.stdin is not None and proc.stdout is not None
        feeder_err: List[BaseException] = []

        def _feed() -> None:
            try:
                with archive.open("rb") as af, _make_pbar(
                    total=total_bytes,
                    desc=f"Extract {archive.name}",
                    unit="B",
                    unit_scale=True,
                ) as pbar:
                    while True:
                        chunk = af.read(1024 * 1024)
                        if not chunk:
                            break
                        try:
                            proc.stdin.write(chunk)
                        except BrokenPipeError:
                            break
                        pbar.update(len(chunk))
            except BaseException as exc:
                feeder_err.append(exc)
            finally:
                try:
                    proc.stdin.close()
                except Exception:
                    pass

        feeder = threading.Thread(target=_feed, daemon=True)
        feeder.start()
        try:
            with ThreadPoolExecutor(max_workers=io_workers) as pool:
                _consume_tar_stream(proc.stdout, pool)
        except Exception:
            proc.kill()
            proc.wait()
            feeder.join(timeout=5)
            raise
        feeder.join()
        ret = proc.wait()
        if feeder_err:
            raise feeder_err[0]
        if write_errors:
            raise write_errors[0]
        if ret != 0:
            raise subprocess.CalledProcessError(ret, decomp_cmd)
    else:
        # Uncompressed .tar (or fallback when neither pigz nor gzip is in PATH)
        with archive.open("rb") as af, _make_pbar(
            total=total_bytes,
            desc=f"Extract {archive.name}",
            unit="B",
            unit_scale=True,
        ) as pbar:
            class _TrackedReader:
                def read(self, n: int = -1) -> bytes:
                    data = af.read(n)
                    if data:
                        pbar.update(len(data))
                    return data

            with ThreadPoolExecutor(max_workers=io_workers) as pool:
                if is_gz:
                    with tarfile.open(fileobj=_TrackedReader(), mode="r|gz", bufsize=1024 * 1024) as tf:
                        for member in tf:
                            if write_errors:
                                raise write_errors[0]
                            target = _safe_target(member.name)
                            if target is None:
                                continue
                            if member.isdir():
                                _ensure_dir(target)
                                continue
                            if not member.isfile():
                                continue
                            _ensure_dir(target.parent)
                            extracted = tf.extractfile(member)
                            if extracted is None:
                                continue
                            if member.size <= small_file_limit:
                                data = extracted.read()
                                sem.acquire()
                                pool.submit(_write_small_file, target, data)
                            else:
                                with target.open("wb") as wf:
                                    while True:
                                        buf = extracted.read(1024 * 1024)
                                        if not buf:
                                            break
                                        wf.write(buf)
                else:
                    _consume_tar_stream(_TrackedReader(), pool)
        if write_errors:
            raise write_errors[0]


def _unpack_nested_tar(args: Tuple[str, str, bool]) -> None:
    tar_path_s, out_dir_s, clean = args
    tar_path = Path(tar_path_s)
    # Use system `tar` instead of Python's `tarfile.extractall` to avoid parallel
    # os.makedirs(exist_ok=False) FileExistsError race on shared train/dev/test dirs
    # and to get much faster native decompression.
    is_gz = tar_path.name.endswith((".gz", ".tgz"))
    flag = "-xzf" if is_gz else "-xf"
    subprocess.run(["tar", flag, tar_path_s, "-C", out_dir_s], check=True)
    if clean:
        tar_path.unlink(missing_ok=True)


def _unpack_shard_worker(args: Tuple[str, str, bool, bool]) -> str:
    """Parallel worker for Emilia / WSC-Train tar shards with idempotent done-markers."""
    tar_path_s, dest_dir_s, clean, force = args
    archive = Path(tar_path_s)
    dest = Path(dest_dir_s)
    marker = _done_marker_path(archive.parent, "extracted", archive.name)
    sz = archive.stat().st_size
    if not force and _is_done_marker_valid(marker, sz):
        return "skipped"
    dest.mkdir(parents=True, exist_ok=True)
    is_gz = archive.name.endswith((".gz", ".tgz"))
    flag = "-xzf" if is_gz else "-xf"
    subprocess.run(["tar", flag, tar_path_s, "-C", dest_dir_s], check=True)
    _write_done_marker(marker, size=sz)
    if clean:
        archive.unlink(missing_ok=True)
    return "extracted"


def extract_dataset(
    spec: DatasetSpec,
    data_root: Path,
    *,
    clean_archives: bool = False,
    workers: int = 16,
    force: bool = False,
) -> None:
    ds_dir = data_root / spec.dir_name
    if spec.key in ("wsc_train", "emilia"):
        archives = sorted(list(ds_dir.rglob("*.tar.gz")) + list(ds_dir.rglob("*.tgz")) + list(ds_dir.rglob("*.tar")))
        if not archives:
            print(f"[SKIP] {spec.key}: no tar archives found under {ds_dir}.")
            return
        tasks = []
        for archive in archives:
            dest = (archive.parent / archive.stem) if spec.key == "emilia" else archive.parent
            tasks.append((str(archive), str(dest), clean_archives, force))
        n_workers = max(1, min(workers, len(tasks)))
        print(f"[EXTRACT] {spec.key}: {len(tasks)} shard(s) using {n_workers} worker(s)...")
        extracted_cnt, skipped_cnt = 0, 0
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for status in _make_pbar(
                ex.map(_unpack_shard_worker, tasks),
                total=len(tasks),
                desc=f"Extract {spec.key}",
                unit="tar",
            ):
                if status == "extracted":
                    extracted_cnt += 1
                else:
                    skipped_cnt += 1
        print(f"[EXTRACT] {spec.key}: extracted={extracted_cnt}, skipped={skipped_cnt}")
        return

    if spec.source_type != "openslr":
        print(f"[SKIP] {spec.key}: no archive extraction needed (source_type={spec.source_type}).")
        return

    for fspec in spec.openslr_files:
        archive = ds_dir / fspec.filename
        marker = _done_marker_path(ds_dir, "extracted", fspec.filename)
        if not archive.is_file():
            if marker.is_file():
                print(f"[SKIP] Already extracted: {spec.key}/{fspec.filename}")
            else:
                print(f"[WARN] Archive not found, skipping: {archive}")
            continue
        if (ds_dir / f"{fspec.filename}.aria2").exists():
            raise RuntimeError(f"Incomplete download detected (.aria2 exists): {archive}")
        sz = archive.stat().st_size
        if not force and _is_done_marker_valid(marker, sz):
            print(f"[SKIP] Already extracted: {archive}")
            continue
        print(f"[EXTRACT] {archive} -> {ds_dir}")
        _extract_tar_archive(archive, ds_dir, io_workers=max(16, min(64, workers * 2)))
        _write_done_marker(marker, size=sz)
        if clean_archives:
            archive.unlink(missing_ok=True)
            print(f"[CLEAN] Removed {archive}")

    # AISHELL-1_full has ~400 nested per-speaker tar.gz archives inside data_aishell/wav/
    if spec.key == "aishell1_full":
        wav_dir = ds_dir / "data_aishell" / "wav"
        nested = sorted(wav_dir.glob("*.tar.gz")) if wav_dir.is_dir() else []
        if nested:
            nested_marker = _done_marker_path(wav_dir, "extracted", "nested_speakers")
            if not force and _is_done_marker_valid(nested_marker, len(nested)):
                print(f"[SKIP] AISHELL-1 nested speaker archives already unpacked ({len(nested)} tars).")
                return
            # Pre-create shared split dirs before parallel unpacking to prevent any mkdir races
            for split_sub in ("train", "dev", "test"):
                (wav_dir / split_sub).mkdir(parents=True, exist_ok=True)
            print(f"[EXTRACT] Unpacking {len(nested)} nested AISHELL-1 speaker archives ({workers} workers)...")
            tasks = [(str(p), str(wav_dir), clean_archives) for p in nested]
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for _ in _make_pbar(
                    ex.map(_unpack_nested_tar, tasks),
                    total=len(tasks),
                    desc="Unpack AISHELL-1 speakers",
                    unit="tar",
                ):
                    pass
            _write_done_marker(nested_marker, size=len(nested))


# ==============================================================================
# Manifest Builders
# ==============================================================================


def _sf_duration_worker(item: Tuple[str, str, str, str]) -> Optional[str]:
    uid, wp, txt, spk = item
    try:
        dur = round(_fast_wav_duration(wp), 3)
        if dur < 0.3 or dur > 35.0:
            return None
        return json.dumps(
            {"id": uid, "audio_path": wp, "text": txt, "duration": dur, "speaker_id": spk},
            ensure_ascii=False,
        )
    except Exception:
        return None


def _build_aishell1_full_manifests(ds_dir: Path, workers: int = 16) -> None:
    transcript_path = ds_dir / "data_aishell" / "transcript" / "aishell_transcript_v0.8.txt"
    wav_root = ds_dir / "data_aishell" / "wav"
    if not transcript_path.is_file():
        raise FileNotFoundError(f"Missing AISHELL-1 transcript: {transcript_path}")

    text_map: Dict[str, str] = {}
    with transcript_path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                # Join without spaces so Chinese text is continuous
                text_map[parts[0]] = "".join(parts[1:])

    out_dir = ds_dir / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "test"):
        split_dir = wav_root / split
        if not split_dir.is_dir():
            print(f"[WARN] AISHELL-1_full split dir missing: {split_dir}")
            continue
        rows = []
        for wp in sorted(split_dir.rglob("*.wav")):
            uid = wp.stem
            txt = text_map.get(uid)
            if txt:
                rows.append((uid, str(wp), txt, wp.parent.name))
        out_path = out_dir / f"{split}.jsonl"
        cnt = 0
        with ProcessPoolExecutor(max_workers=workers) as ex, out_path.open("w", encoding="utf-8") as fout:
            for line in _make_pbar(
                ex.map(_sf_duration_worker, rows, chunksize=500),
                total=len(rows),
                desc=f"Manifest AISHELL-1 {split}",
                unit="utt",
            ):
                if line:
                    fout.write(line + "\n")
                    cnt += 1
        print(f"[MANIFEST] AISHELL-1_full {split:5s}: {cnt:7d} samples -> {out_path}")


def _build_magicdata_manifests(ds_dir: Path, workers: int = 16) -> None:
    out_dir = ds_dir / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag_re = re.compile(r"\[[A-Za-z0-9_]+\]")

    for split in ("train", "dev", "test"):
        split_dir = ds_dir / split
        trans = split_dir / "TRANS.txt"
        if not trans.is_file():
            print(f"[WARN] MagicData {split}/TRANS.txt not found, skipping.")
            continue
        wav_map = {p.name: str(p) for p in split_dir.rglob("*.wav")}
        rows = []
        with trans.open(encoding="utf-8") as fin:
            fin.readline()  # header: UtteranceID SpeakerID Transcription
            for line in fin:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                utt, spk, txt = parts[0].strip(), parts[1].strip(), tag_re.sub("", parts[2]).strip()
                if not txt:
                    continue
                wp = wav_map.get(utt)
                if wp:
                    rows.append((Path(utt).stem, wp, txt, spk))
        out_path = out_dir / f"{split}.jsonl"
        cnt = 0
        with ProcessPoolExecutor(max_workers=workers) as ex, out_path.open("w", encoding="utf-8") as fout:
            for line in _make_pbar(
                ex.map(_sf_duration_worker, rows, chunksize=500),
                total=len(rows),
                desc=f"Manifest MagicData {split}",
                unit="utt",
            ):
                if line:
                    fout.write(line + "\n")
                    cnt += 1
        print(f"[MANIFEST] MagicData {split:5s}: {cnt:7d} samples -> {out_path}")


def _build_magicdata_ramc_manifests(ds_dir: Path) -> None:
    out_dir = ds_dir / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_map = {p.stem: p for p in ds_dir.rglob("*.wav")}
    time_re = re.compile(r"^\[([0-9.]+),([0-9.]+)\]$")
    tag_re = re.compile(r"\[[^\]]+\]")

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    txt_files = sorted(ds_dir.rglob("*.txt"))
    for txt_path in _make_pbar(txt_files, total=len(txt_files), desc="Manifest MagicData-RAMC", unit="file"):
        wp = wav_map.get(txt_path.stem)
        if wp is None:
            continue
        low = str(wp).lower()
        sp = "dev" if "/dev/" in low else ("test" if "/test/" in low else "train")
        with txt_path.open(encoding="utf-8", errors="ignore") as f:
            for i, line in enumerate(f):
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    continue
                m = time_re.match(parts[0].strip())
                if not m:
                    continue
                start, end = float(m.group(1)), float(m.group(2))
                spk = parts[1].strip()
                txt = tag_re.sub("", parts[3]).strip()
                dur = round(end - start, 3)
                if not txt or dur < 0.3 or dur > 35.0:
                    continue
                splits[sp].append(
                    {
                        "id": f"{txt_path.stem}_{i:05d}",
                        "audio_path": str(wp),
                        "start": round(start, 3),
                        "end": round(end, 3),
                        "duration": dur,
                        "speaker_id": spk,
                        "session_id": txt_path.stem,
                        "text": txt,
                    }
                )

    for sp, recs in splits.items():
        if not recs:
            continue
        out_path = out_dir / f"{sp}.jsonl"
        with out_path.open("w", encoding="utf-8") as fout:
            for r in recs:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        hrs = sum(r["duration"] for r in recs) / 3600.0
        print(f"[MANIFEST] MagicData-RAMC {sp:5s}: {len(recs):7d} segs ({hrs:.2f}h) -> {out_path}")


def _parse_textgrid(tg_path: Path) -> List[Tuple[float, float, str, str]]:
    text = tg_path.read_text(encoding="utf-8", errors="ignore")
    tag_re = re.compile(r"<[^>]+>")
    tiers = re.split(r"item\s*\[\d+\]:", text)[1:]
    segs: List[Tuple[float, float, str, str]] = []
    for tier in tiers:
        nm = re.search(r'name\s*=\s*"([^"]+)"', tier)
        spk = nm.group(1).strip() if nm else "unknown"
        for m in re.finditer(
            r'xmin\s*=\s*([0-9.]+)\s+xmax\s*=\s*([0-9.]+)\s+text\s*=\s*"([^"]*)"',
            tier,
        ):
            s, e = float(m.group(1)), float(m.group(2))
            t = tag_re.sub("", m.group(3)).strip()
            if t and e > s:
                segs.append((s, e, spk, t))
    segs.sort(key=lambda x: x[0])
    return segs


def _build_aishell4_manifests(ds_dir: Path) -> None:
    out_dir = ds_dir / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    flac_map = {p.stem: p for p in ds_dir.rglob("*.flac")}
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "test": []}

    tg_files = sorted(ds_dir.rglob("*.TextGrid"))
    for tg in _make_pbar(tg_files, total=len(tg_files), desc="Manifest AISHELL-4", unit="file"):
        fp = flac_map.get(tg.stem)
        if fp is None:
            continue
        low = str(fp)
        sp = "test" if "/test/" in low else "train"
        room = "L" if "train_L" in low else ("M" if "train_M" in low else ("S" if "train_S" in low else "test"))
        for i, (s, e, spk, txt) in enumerate(_parse_textgrid(tg)):
            dur = round(e - s, 3)
            if dur < 0.3 or dur > 35.0:
                continue
            splits[sp].append(
                {
                    "id": f"{tg.stem}_{i:05d}",
                    "audio_path": str(fp),
                    "start": round(s, 3),
                    "end": round(e, 3),
                    "channel": 0,
                    "duration": dur,
                    "speaker_id": spk,
                    "room": room,
                    "session_id": tg.stem,
                    "text": txt,
                }
            )

    for sp, recs in splits.items():
        if not recs:
            continue
        out_path = out_dir / f"{sp}.jsonl"
        with out_path.open("w", encoding="utf-8") as fout:
            for r in recs:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        hrs = sum(r["duration"] for r in recs) / 3600.0
        print(f"[MANIFEST] AISHELL-4 {sp:5s}: {len(recs):7d} segs ({hrs:.2f}h) -> {out_path}")


def _build_fleurs_from_hf(ds_dir: Path, *, force: bool = False) -> None:
    import datasets
    import soundfile as sf

    out_dir = ds_dir / "manifests"
    wav_root = ds_dir / "wavs" / "en_us"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_root.mkdir(parents=True, exist_ok=True)

    for hf_split, out_name in (("train", "en_us_train"), ("validation", "en_us_dev")):
        out_path = out_dir / f"{out_name}.jsonl"
        if not force and out_path.is_file() and out_path.stat().st_size > 0:
            print(f"[SKIP] FLEURS {out_name} manifest already exists: {out_path}")
            continue
        try:
            # Prefer HuggingFace auto-converted Parquet branch (required by datasets >= 4.0)
            ds = datasets.load_dataset(
                "google/fleurs",
                "en_us",
                split=hf_split,
                revision="refs/convert/parquet",
                cache_dir=os.environ.get("HF_DATASETS_CACHE"),
            )
        except Exception:
            ds = datasets.load_dataset(
                "google/fleurs",
                "en_us",
                split=hf_split,
                trust_remote_code=True,
                cache_dir=os.environ.get("HF_DATASETS_CACHE"),
            )
        # Disable torchcodec decoding (datasets >= 4.0) and decode raw bytes via soundfile
        if "audio" in ds.column_names:
            ds = ds.cast_column("audio", datasets.Audio(decode=False))
        cnt = 0
        with out_path.open("w", encoding="utf-8") as fout:
            for idx, row in enumerate(_make_pbar(ds, total=len(ds), desc=f"Export FLEURS {out_name}", unit="utt")):
                audio = row["audio"]
                uid = str(row.get("id", f"{out_name}_{idx}"))
                wp = wav_root / f"{out_name}_{uid}_{idx}.wav"
                if isinstance(audio, dict) and audio.get("bytes") is not None:
                    raw_bytes = bytes(audio["bytes"])
                    if not wp.is_file():
                        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                        sf.write(str(wp), arr, int(sr), subtype="PCM_16")
                        dur = round(len(arr) / float(sr), 3)
                    else:
                        dur = round(_fast_wav_duration(str(wp)), 3)
                elif isinstance(audio, dict) and audio.get("array") is not None:
                    arr, sr = audio["array"], int(audio["sampling_rate"])
                    if not wp.is_file():
                        sf.write(str(wp), arr, sr, subtype="PCM_16")
                    dur = round(len(arr) / float(sr), 3)
                elif isinstance(audio, dict) and audio.get("path") and Path(str(audio["path"])).is_file():
                    src_p = Path(str(audio["path"]))
                    if not wp.is_file():
                        arr, sr = sf.read(str(src_p), dtype="float32")
                        sf.write(str(wp), arr, int(sr), subtype="PCM_16")
                        dur = round(len(arr) / float(sr), 3)
                    else:
                        dur = round(_fast_wav_duration(str(wp)), 3)
                else:
                    continue
                txt = str(row.get("raw_transcription") or row.get("transcription") or "").strip()
                if not txt:
                    continue
                rec = {
                    "id": uid,
                    "audio_path": str(wp),
                    "text": txt,
                    "duration": dur,
                    "language": "en_us",
                    "gender": str(row.get("gender", "")),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cnt += 1
        print(f"[MANIFEST] FLEURS {out_name}: {cnt} samples -> {out_path}")


def _build_wsc_train_manifests(ds_dir: Path) -> None:
    """Normalize ASLP-lab/WSC-Train raw JSONL into framework-standard manifests/train.jsonl."""
    out_dir = ds_dir / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonls = [p for p in sorted(ds_dir.rglob("*.jsonl")) if p.parent != out_dir]
    if not raw_jsonls:
        print(f"[SKIP] WSC-Train: no raw .jsonl found under {ds_dir} (may already be Parquet or manifests/).")
        return

    # Build quick candidate base dirs for resolving relative wav paths (e.g. wsc_wavs/<prefix>/<utt>.wav)
    base_dirs = [ds_dir] + [d for d in sorted(ds_dir.iterdir()) if d.is_dir() and d.name != "manifests"]

    def _resolve_wav(raw_p: str, jsonl_parent: Path) -> Optional[str]:
        p = Path(raw_p)
        if p.is_file():
            return str(p)
        prefix = p.name.split("_", 1)[0] if "_" in p.name else ""
        for base in [jsonl_parent] + base_dirs:
            cand = base / p
            if cand.is_file():
                return str(cand)
            if prefix:
                cand2 = base / prefix / p.name
                if cand2.is_file():
                    return str(cand2)
        return None

    out_path = out_dir / "train.jsonl"
    cnt, missing = 0, 0
    with out_path.open("w", encoding="utf-8") as fout:
        for jp in _make_pbar(raw_jsonls, total=len(raw_jsonls), desc="Manifest WSC-Train", unit="file"):
            with jp.open(encoding="utf-8", errors="ignore") as fin:
                for idx, line in enumerate(fin):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    raw_audio = (
                        obj.get("audio_path")
                        or obj.get("audio_filepath")
                        or obj.get("wav")
                        or obj.get("path")
                        or obj.get("audio")
                    )
                    if not raw_audio:
                        continue
                    resolved = _resolve_wav(str(raw_audio), jp.parent)
                    if resolved is None:
                        missing += 1
                        continue
                    txt = str(obj.get("text") or obj.get("target") or obj.get("transcription") or "").strip()
                    if not txt:
                        continue
                    rec = dict(obj)
                    rec["id"] = str(obj.get("id") or obj.get("key") or f"wsc_{jp.stem}_{idx}")
                    rec["audio_path"] = resolved
                    rec["text"] = txt
                    if "duration" in obj and obj["duration"] is not None:
                        rec["duration"] = round(float(obj["duration"]), 3)
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cnt += 1
    print(f"[MANIFEST] WSC-Train train: {cnt:7d} samples (unresolved={missing}) -> {out_path}")


def _build_alimeeting_manifests(ds_dir: Path) -> None:
    """Parse AliMeeting TextGrid + near/far wavs into zero-copy timestamped manifests."""
    out_dir = ds_dir / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_files = list(ds_dir.rglob("*.wav"))
    wav_by_stem: Dict[str, List[Path]] = {}
    for wp in wav_files:
        wav_by_stem.setdefault(wp.stem, []).append(wp)

    splits: Dict[str, List[Dict[str, Any]]] = {"train_near": [], "train_far": [], "eval": [], "test": []}
    tg_files = sorted(ds_dir.rglob("*.TextGrid"))
    for tg in _make_pbar(tg_files, total=len(tg_files), desc="Manifest AliMeeting", unit="file"):
        tg_low = str(tg).lower()
        is_near = "near" in tg_low
        sp = "eval" if "eval" in tg_low else ("test" if "test" in tg_low else ("train_near" if is_near else "train_far"))
        cands = wav_by_stem.get(tg.stem, [])
        if not cands:
            # Near-field TextGrid stem may be prefix of audio or vice versa
            same_dir = list(tg.parent.parent.rglob(f"{tg.stem}*.wav")) if tg.parent.parent.is_dir() else []
            cands = same_dir
        if not cands:
            continue
        # Prefer matching near/far path when multiple wavs share stem
        wp = next((c for c in cands if ("near" in str(c).lower()) == is_near), cands[0])
        field_tag = "near" if ("near" in str(wp).lower()) else "far"
        for i, (s, e, spk, txt) in enumerate(_parse_textgrid(tg)):
            dur = round(e - s, 3)
            if dur < 0.3 or dur > 35.0:
                continue
            splits[sp].append(
                {
                    "id": f"{tg.stem}_{field_tag}_{i:05d}",
                    "audio_path": str(wp),
                    "start": round(s, 3),
                    "end": round(e, 3),
                    "channel": 0,
                    "duration": dur,
                    "speaker_id": spk,
                    "field": field_tag,
                    "session_id": tg.stem,
                    "text": txt,
                }
            )

    for sp, recs in splits.items():
        if not recs:
            continue
        out_path = out_dir / f"{sp}.jsonl"
        with out_path.open("w", encoding="utf-8") as fout:
            for r in recs:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        hrs = sum(r["duration"] for r in recs) / 3600.0
        print(f"[MANIFEST] AliMeeting {sp:10s}: {len(recs):7d} segs ({hrs:.2f}h) -> {out_path}")


def _emilia_json_worker(jf_str: str) -> Optional[Tuple[str, float, str]]:
    jf = Path(jf_str)
    audio_path = None
    for ext in (".mp3", ".wav", ".flac", ".ogg"):
        cand = jf.with_suffix(ext)
        if cand.is_file():
            audio_path = cand
            break
    if audio_path is None:
        return None
    try:
        obj = json.loads(jf.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return None
    txt = str(obj.get("text") or "").strip()
    dur = float(obj.get("duration", 0.0) or 0.0)
    if not txt or dur < 0.3 or dur > 35.0:
        return None
    lang = str(obj.get("language") or "").lower()
    if not lang:
        p_up = jf_str.upper()
        lang = "zh" if "/ZH/" in p_up else ("en" if "/EN/" in p_up else "unknown")
    rec = {
        "id": str(obj.get("id") or jf.stem),
        "audio_path": str(audio_path),
        "text": txt,
        "duration": round(dur, 3),
        "language": lang,
        "speaker_id": str(obj.get("speaker") or ""),
        "dnsmos": obj.get("dnsmos"),
    }
    return lang, dur, json.dumps(rec, ensure_ascii=False)


def _build_emilia_manifests(ds_dir: Path, workers: int = 16) -> None:
    """Build standard manifests/{zh,en,train}.jsonl in parallel with streaming writes."""
    out_dir = ds_dir / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_files = [str(p) for p in sorted(ds_dir.rglob("*.json")) if p.parent != out_dir]
    if not json_files:
        print(f"[WARN] Emilia-Dataset: no extracted .json files found under {ds_dir}. Run `extract` first.")
        return

    counts = {"train": 0, "zh": 0, "en": 0}
    secs = {"train": 0.0, "zh": 0.0, "en": 0.0}
    p_train = out_dir / "train.jsonl"
    p_zh = out_dir / "zh.jsonl"
    p_en = out_dir / "en.jsonl"
    with (
        ProcessPoolExecutor(max_workers=workers) as ex,
        p_train.open("w", encoding="utf-8") as f_train,
        p_zh.open("w", encoding="utf-8") as f_zh,
        p_en.open("w", encoding="utf-8") as f_en,
    ):
        for res in _make_pbar(
            ex.map(_emilia_json_worker, json_files, chunksize=500),
            total=len(json_files),
            desc="Manifest Emilia",
            unit="utt",
        ):
            if res is None:
                continue
            lang, dur, line = res
            f_train.write(line + "\n")
            counts["train"] += 1
            secs["train"] += dur
            if lang == "zh":
                f_zh.write(line + "\n")
                counts["zh"] += 1
                secs["zh"] += dur
            elif lang == "en":
                f_en.write(line + "\n")
                counts["en"] += 1
                secs["en"] += dur

    for sp, p in (("train", p_train), ("zh", p_zh), ("en", p_en)):
        if counts[sp] == 0:
            p.unlink(missing_ok=True)
        else:
            print(f"[MANIFEST] Emilia {sp:5s}: {counts[sp]:7d} samples ({secs[sp]/3600:.2f}h) -> {p}")


def _build_librispeech_pc_manifests(ds_dir: Path) -> None:
    """Convert OpenSLR 145 LibriSpeech-PC NeMo manifests into framework-standard manifests/*.jsonl."""
    out_dir = ds_dir / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Index all local .flac / .wav audio files by filename for O(1) resolution
    audio_map = {p.name: str(p) for p in ds_dir.rglob("*.flac")}
    audio_map.update({p.name: str(p) for p in ds_dir.rglob("*.wav")})
    raw_manifests = [
        p
        for p in sorted(list(ds_dir.rglob("*.json")) + list(ds_dir.rglob("*.jsonl")))
        if p.parent != out_dir or p.suffix == ".json"
    ]
    if not raw_manifests:
        print(f"[WARN] LibriSpeech-PC: no source .json manifests found under {ds_dir}.")
        return

    for mp in _make_pbar(raw_manifests, total=len(raw_manifests), desc="Manifest LibriSpeech-PC", unit="file"):
        stem = mp.stem.replace("-", "_").replace("_manifest", "")
        out_path = out_dir / f"{stem}.jsonl"
        cnt, missing = 0, 0
        total_sec = 0.0
        with mp.open(encoding="utf-8", errors="ignore") as fin, out_path.open("w", encoding="utf-8") as fout:
            for idx, line in enumerate(fin):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                raw_fp = str(obj.get("audio_filepath") or obj.get("audio_path") or "")
                fname = Path(raw_fp).name
                resolved = raw_fp if Path(raw_fp).is_file() else audio_map.get(fname)
                if not resolved:
                    missing += 1
                    continue
                txt = str(obj.get("text") or obj.get("target") or "").strip()
                dur = float(obj.get("duration", 0.0) or 0.0)
                if not txt:
                    continue
                rec = {
                    "id": str(obj.get("id") or Path(fname).stem or f"{stem}_{idx}"),
                    "audio_path": resolved,
                    "text": txt,
                    "duration": round(dur, 3),
                    "language": "en",
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cnt += 1
                total_sec += dur
        if cnt == 0:
            out_path.unlink(missing_ok=True)
        else:
            print(
                f"[MANIFEST] LibriSpeech-PC {stem:18s}: {cnt:7d} samples ({total_sec/3600:.2f}h, missing={missing}) -> {out_path}"
            )


def _musan_worker(item: Tuple[str, str, str]) -> Optional[str]:
    uid, wp, cat = item
    try:
        dur = round(_fast_wav_duration(wp), 3)
        if dur <= 0.0:
            return None
        return json.dumps(
            {"id": uid, "audio_path": wp, "text": "", "duration": dur, "category": cat},
            ensure_ascii=False,
        )
    except Exception:
        return None


def _build_musan_manifests(ds_dir: Path, workers: int = 16) -> None:
    """Index MUSAN music/speech/noise wavs into manifests/{music,speech,noise,all}.jsonl."""
    out_dir = ds_dir / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    # MUSAN extracts to <ds_dir>/musan/{music,speech,noise} or directly <ds_dir>/{music,speech,noise}
    base = (ds_dir / "musan") if (ds_dir / "musan").is_dir() else ds_dir
    all_lines: List[str] = []
    for cat in ("music", "speech", "noise"):
        cat_dir = base / cat
        if not cat_dir.is_dir():
            continue
        rows = [(f"{cat}_{p.stem}", str(p), cat) for p in sorted(cat_dir.rglob("*.wav"))]
        cat_lines: List[str] = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for line in _make_pbar(
                ex.map(_musan_worker, rows, chunksize=200),
                total=len(rows),
                desc=f"Manifest MUSAN {cat}",
                unit="wav",
            ):
                if line:
                    cat_lines.append(line)
        if cat_lines:
            p = out_dir / f"{cat}.jsonl"
            p.write_text("\n".join(cat_lines) + "\n", encoding="utf-8")
            all_lines.extend(cat_lines)
            print(f"[MANIFEST] MUSAN {cat:6s}: {len(cat_lines):6d} files -> {p}")
    if all_lines:
        all_p = out_dir / "all.jsonl"
        all_p.write_text("\n".join(all_lines) + "\n", encoding="utf-8")
        print(f"[MANIFEST] MUSAN all   : {len(all_lines):6d} files -> {all_p}")


def build_manifests(spec: DatasetSpec, data_root: Path, *, workers: int = 16, force: bool = False) -> None:
    ds_dir = data_root / spec.dir_name
    if spec.key == "aishell1_full":
        _build_aishell1_full_manifests(ds_dir, workers=workers)
    elif spec.key == "magicdata":
        _build_magicdata_manifests(ds_dir, workers=workers)
    elif spec.key == "magicdata_ramc":
        _build_magicdata_ramc_manifests(ds_dir)
    elif spec.key == "aishell4":
        _build_aishell4_manifests(ds_dir)
    elif spec.key == "alimeeting":
        _build_alimeeting_manifests(ds_dir)
    elif spec.key == "emilia":
        _build_emilia_manifests(ds_dir, workers=workers)
    elif spec.key == "librispeech_pc":
        _build_librispeech_pc_manifests(ds_dir)
    elif spec.key == "musan":
        _build_musan_manifests(ds_dir, workers=workers)
    elif spec.key == "fleurs":
        _build_fleurs_from_hf(ds_dir, force=force)
    elif spec.key == "wsc_train":
        _build_wsc_train_manifests(ds_dir)
    else:
        print(f"[SKIP] {spec.key}: no JSONL manifest build required (source_type={spec.source_type}).")


# ==============================================================================
# Verification
# ==============================================================================


def verify_dataset(
    spec: DatasetSpec,
    data_root: Path,
    *,
    spot_check: int = 50,
    seed: int = 42,
) -> Tuple[str, List[str]]:
    """Verify dataset completeness: no .aria2 leftovers, expected manifests/parquets, and spot-checked audio paths."""
    ds_dir = data_root / spec.dir_name
    notes: List[str] = []

    if not ds_dir.is_dir():
        return "MISSING", [f"Directory does not exist: {ds_dir}"]

    # 1. Check for unfinished aria2 downloads
    aria_leftovers = list(ds_dir.glob("*.aria2"))
    if aria_leftovers:
        notes.append(f"Incomplete downloads (.aria2): {[p.name for p in aria_leftovers]}")

    # 2. Check HF parquet datasets
    if spec.expected_parquet_min_files > 0:
        parquets = list(ds_dir.rglob("*.parquet"))
        arrows = list(ds_dir.rglob("*.arrow"))
        n_data = len(parquets) + len(arrows)
        notes.append(f"parquet/arrow files={n_data}")
        if n_data < spec.expected_parquet_min_files:
            return "WARN", notes + [f"Expected >= {spec.expected_parquet_min_files} parquet/arrow files"]
        return ("WARN" if aria_leftovers else "PASS"), notes

    # 3. Check JSONL manifests
    if spec.expected_manifests:
        rng = random.Random(seed)
        all_ok = True
        manifests_dir = ds_dir / "manifests"
        for sp, (min_n, min_h) in spec.expected_manifests.items():
            mp = manifests_dir / f"{sp}.jsonl"
            if not mp.is_file():
                all_ok = False
                notes.append(f"{sp}.jsonl: MISSING")
                continue
            n = 0
            total_sec = 0.0
            sample_paths: List[str] = []
            with mp.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    n += 1
                    total_sec += float(obj.get("duration", 0.0) or 0.0)
                    ap = obj.get("audio_path") or obj.get("audio_filepath")
                    if ap:
                        if len(sample_paths) < spot_check:
                            sample_paths.append(str(ap))
                        else:
                            j = rng.randint(0, n - 1)
                            if j < spot_check:
                                sample_paths[j] = str(ap)
            hrs = total_sec / 3600.0
            missing_files = sum(1 for p in sample_paths if not Path(p).is_file())
            status_tag = "OK"
            if n < min_n or hrs < min_h or missing_files > 0:
                all_ok = False
                status_tag = "LOW/BAD"
            notes.append(
                f"{sp}: {n:,} samples ({hrs:.1f}h) [spot-check missing={missing_files}/{len(sample_paths)}] -> {status_tag}"
            )
        if aria_leftovers or not all_ok:
            return "WARN", notes
        return "PASS", notes

    # 4. Generic / JSONL-in-root HF repo (e.g. ASLP-lab/WSC-Train)
    jsonls = list(ds_dir.rglob("*.jsonl"))
    parquets = list(ds_dir.rglob("*.parquet"))
    if jsonls or parquets:
        notes.append(f"jsonl={len(jsonls)}, parquet={len(parquets)}")
        return ("WARN" if aria_leftovers else "PASS"), notes
    n_files = sum(1 for _ in ds_dir.iterdir())
    notes.append(f"dir present ({n_files} top-level entries)")
    return ("WARN" if n_files == 0 or aria_leftovers else "PASS"), notes


def download_model(spec: ModelSpec, models_root: Path, *, connections: int = 16) -> None:
    from huggingface_hub import snapshot_download

    target_dir = models_root / spec.dir_name
    target_dir.mkdir(parents=True, exist_ok=True)
    hf_fast = os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "0") == "1"
    print(
        f"[DOWNLOAD MODEL] {spec.hf_repo_id} -> {target_dir} "
        f"(hf_transfer={'ON' if hf_fast else 'OFF'}, max_workers={connections})"
    )
    snapshot_download(
        repo_id=spec.hf_repo_id,
        repo_type="model",
        local_dir=str(target_dir),
        max_workers=connections,
    )


def verify_model(spec: ModelSpec, models_root: Path) -> Tuple[str, List[str]]:
    target_dir = models_root / spec.dir_name
    if not target_dir.is_dir():
        return "MISSING", [f"Directory does not exist: {target_dir}"]
    weight_files = (
        list(target_dir.rglob("*.safetensors"))
        + list(target_dir.rglob("*.bin"))
        + list(target_dir.rglob("*.pt"))
        + list(target_dir.rglob("*.nemo"))
    )
    total_gb = sum(p.stat().st_size for p in weight_files if p.is_file()) / (1024**3)
    has_cfg = any(
        (target_dir / name).is_file()
        for name in ("config.json", "model_config.yaml", "adapter_config.json", "params.json")
    )
    notes = [f"weights={len(weight_files)} files ({total_gb:.2f} GB), config={'OK' if has_cfg else 'MISSING'}"]
    if not weight_files or total_gb < 0.01 or not has_cfg:
        return "WARN", notes
    return "PASS", notes


# ==============================================================================
# CLI
# ==============================================================================


def _resolve_selected(names: Optional[List[str]]) -> List[DatasetSpec]:
    if not names or "none" in [n.strip().lower() for n in names]:
        return []
    if "all" in [n.strip().lower() for n in names]:
        return list(DATASET_REGISTRY.values())
    out: List[DatasetSpec] = []
    for name in names:
        key = name.strip().lower()
        if key not in DATASET_REGISTRY:
            raise ValueError(
                f"Unknown dataset '{name}'. Available: {', '.join(DATASET_REGISTRY.keys())}"
            )
        out.append(DATASET_REGISTRY[key])
    return out


def _resolve_selected_models(names: Optional[List[str]]) -> List[ModelSpec]:
    if not names or "none" in [n.strip().lower() for n in names]:
        return []
    if "all" in [n.strip().lower() for n in names]:
        return list(MODEL_REGISTRY.values())
    out: List[ModelSpec] = []
    for name in names:
        key = name.strip().lower()
        if key not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model '{name}'. Available: {', '.join(MODEL_REGISTRY.keys())}"
            )
        out.append(MODEL_REGISTRY[key])
    return out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download, extract, build manifests, and verify open-source ASR datasets & pretrained models."
    )
    parser.add_argument(
        "action",
        choices=["list", "download", "extract", "manifest", "verify", "all"],
        help="Pipeline stage to run.",
    )
    default_paths = resolve_paths()
    parser.add_argument(
        "--root_dir",
        type=Path,
        default=None,
        help=(
            f"User-isolated root directory (default from configs/paths.yaml: {default_paths['root_dir']}). "
            "Derives default --data_root (<root>/data), --models_root (<root>/models), "
            "and --cache_root (<root>/cache)."
        ),
    )
    parser.add_argument(
        "--data_root",
        type=Path,
        default=None,
        help=f"Root directory holding all datasets (default: {default_paths['data_root']}).",
    )
    parser.add_argument(
        "--models_root",
        type=Path,
        default=None,
        help=f"Root directory holding all pretrained models (default: {default_paths['models_root']}).",
    )
    parser.add_argument(
        "--cache_root",
        type=Path,
        default=None,
        help=(
            f"Isolated cache directory for HF/XDG caches (default: {default_paths['cache_root']}). "
            "Prevents writing into shared /root/.cache."
        ),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["all"],
        help=f"Datasets to operate on ('all', 'none', or subset of: {', '.join(DATASET_REGISTRY.keys())}).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        help=f"Models to operate on ('all', 'none', or subset of: {', '.join(MODEL_REGISTRY.keys())}).",
    )
    parser.add_argument(
        "--mirror",
        choices=list(OPENSLR_MIRRORS.keys()),
        default="elda",
        help="OpenSLR download mirror (default: elda).",
    )
    parser.add_argument(
        "--connections",
        type=int,
        default=16,
        help="aria2c / HF snapshot concurrent workers (default: 16).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Parallel worker processes for extraction and reading audio durations (default: 16).",
    )
    parser.add_argument(
        "--clean-archives",
        action="store_true",
        help="Delete .tar.gz / .tgz archives immediately after successful extraction.",
    )
    parser.add_argument(
        "--spot-check",
        type=int,
        default=50,
        help="Number of random audio paths to stat-check per manifest during verify (default: 50).",
    )
    parser.add_argument(
        "--emilia-patterns",
        nargs="+",
        default=None,
        help="Optional HF allow_patterns override for amphion/Emilia-Dataset (e.g. 'Emilia/ZH/ZH-B0000*.tar').",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore .done skip markers and re-run download/extract/fleurs export from scratch.",
    )
    args = parser.parse_args(argv)
    args.explicit_cache_root = args.cache_root is not None
    resolved = resolve_paths(
        overrides={
            "root_dir": args.root_dir,
            "data_root": args.data_root,
            "models_root": args.models_root,
            "cache_root": args.cache_root,
        }
    )
    args.root_dir = resolved["root_dir"]
    args.data_root = resolved["data_root"]
    args.models_root = resolved["models_root"]
    args.cache_root = resolved["cache_root"]
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    _configure_isolated_env(
        args.cache_root,
        force=args.explicit_cache_root,
        create_dirs=args.action in ("download", "manifest", "all"),
    )
    selected_ds = _resolve_selected(args.datasets)
    selected_models = _resolve_selected_models(args.models)

    if args.action == "list":
        print(f"=== Isolated Paths (root={args.root_dir}, cache={args.cache_root}) ===")
        if selected_ds:
            print(f"=== Datasets (--data_root {args.data_root}) ===")
            print(f"{'KEY':16s} {'DIR':18s} {'TYPE':12s} {'SIZE':30s} DESCRIPTION")
            print("-" * 120)
            for spec in selected_ds:
                print(
                    f"{spec.key:16s} {spec.dir_name:18s} {spec.source_type:12s} "
                    f"{spec.approx_size:30s} {spec.description}"
                )
        if selected_models:
            print(f"\n=== Pretrained Models (--models_root {args.models_root}) ===")
            print(f"{'KEY':22s} {'DIR':32s} {'HF_REPO':36s} {'SIZE':10s} DESCRIPTION")
            print("-" * 125)
            for mspec in selected_models:
                print(
                    f"{mspec.key:22s} {mspec.dir_name:32s} {mspec.hf_repo_id:36s} "
                    f"{mspec.approx_size:10s} {mspec.description}"
                )
        return 0

    if args.action in ("download", "all"):
        for spec in selected_ds:
            download_dataset(
                spec,
                args.data_root,
                mirror=args.mirror,
                connections=args.connections,
                emilia_patterns=args.emilia_patterns,
                force=args.force,
            )
        for mspec in selected_models:
            download_model(mspec, args.models_root, connections=args.connections)

    if args.action in ("extract", "all"):
        for spec in selected_ds:
            extract_dataset(
                spec,
                args.data_root,
                clean_archives=args.clean_archives,
                workers=args.workers,
                force=args.force,
            )

    if args.action in ("manifest", "all"):
        for spec in selected_ds:
            build_manifests(spec, args.data_root, workers=args.workers, force=args.force)

    if args.action in ("verify", "all"):
        has_issues = False
        if selected_ds:
            print(f"\n=== Dataset Verification Report (root={args.data_root}) ===")
            for spec in selected_ds:
                status, notes = verify_dataset(spec, args.data_root, spot_check=args.spot_check)
                icon = {"PASS": "✅", "WARN": "⚠️", "MISSING": "❌", "MANUAL": "📦"}.get(status, "•")
                if status in ("WARN", "MISSING"):
                    has_issues = True
                print(f"{icon} [{status:7s}] {spec.key:15s} ({spec.dir_name})")
                for note in notes:
                    print(f"      - {note}")
        if selected_models:
            print(f"\n=== Model Verification Report (root={args.models_root}) ===")
            for mspec in selected_models:
                status, notes = verify_model(mspec, args.models_root)
                icon = {"PASS": "✅", "WARN": "⚠️", "MISSING": "❌"}.get(status, "•")
                if status in ("WARN", "MISSING"):
                    has_issues = True
                print(f"{icon} [{status:7s}] {mspec.key:22s} ({mspec.dir_name})")
                for note in notes:
                    print(f"      - {note}")
        return 1 if has_issues else 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
