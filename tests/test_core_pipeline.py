"""End-to-end integration tests: configs, metrics, JSONL/WebDataset, TrainerEngine, Predictor, Evaluator."""

from __future__ import annotations

import datetime
import io
import json
import os
import socket
import sys
import tarfile
import wave
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader

from src.core.config import load_config
from src.core.logger import MetricTracker, TensorBoardLogger
from src.core.metrics import (
    AccuracyMetric,
    BLEUMetric,
    CERMetric,
    WERMetric,
    resolve_text_normalizer_name,
)
from src.core.registry import METRIC_REGISTRY
from src.data.collator import AudioLLMCollator
from src.data.datasets import JsonlAudioDataset, WebDatasetAudioDataset
from src.data.processor import AudioProcessor
from src.data.sampler import DistributedLengthGroupedSampler
from src.evaluation.evaluator import DistributedEvaluator
from src.inference.predictor import AudioLLMPredictor
from src.inference.prompt_builder import PromptBuilder
from src.models.adaptors import ConvSubsamplerAdaptor
from src.models.audio_llm import AudioLLM
from src.models.encoders import ConformerEncoder
from src.trainer.checkpoint import CheckpointManager
from src.trainer.engine import TrainerEngine
from src.trainer.parallel_wrapper import ParallelEngine
from tests.conftest import MockQwen3Tokenizer, make_tiny_qwen3_llm


def _write_wav(path: Path, duration_sec: float, sr: int = 16000) -> None:
    num_samples = int(round(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, num_samples, endpoint=False)
    signal = (0.2 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(signal.tobytes())


def test_all_shipped_yaml_configs_merge_and_validate() -> None:
    """Validate every shipped model/data/train/parallel YAML combination parses and validates cleanly."""
    root = Path(__file__).resolve().parent.parent / "configs"
    models = sorted((root / "model").glob("*.yaml"))
    datas = sorted((root / "data").glob("*.yaml"))
    trains = sorted((root / "train").glob("*.yaml"))
    parallels = sorted((root / "parallel").glob("*.yaml"))

    assert len(models) == 4
    assert len(datas) == 3
    assert len(trains) == 4
    assert len(parallels) == 3

    for m in models:
        for d in datas:
            for t in trains:
                for p in parallels:
                    cfg = load_config(
                        base_cfg=root / "base.yaml",
                        model_cfg=m,
                        data_cfg=d,
                        train_cfg=t,
                        parallel_cfg=p,
                        overrides=["train.grad_accum_steps=2", "logging.log_interval=5"],
                    )
                    assert cfg.train.grad_accum_steps == 2
                    assert cfg.logging.log_interval == 5
                    if cfg.model.get("type") == "canary_salm":
                        assert cfg.model.pretrained_path == "nvidia/canary-qwen-2.5b"
                    else:
                        assert cfg.model.encoder.output_dim == cfg.model.adaptor.in_dim


def test_metrics_registry_wer_cer_bleu_acc() -> None:
    wer = METRIC_REGISTRY.build("wer")
    assert isinstance(wer, WERMetric)
    res_wer = wer.compute(["hello world", "a cat sat"], ["Hello, world!", "a dog sat"])
    assert abs(res_wer["wer"] - 1.0 / 5.0) < 1e-6

    cer = METRIC_REGISTRY.build("cer")
    assert isinstance(cer, CERMetric)
    res_cer = cer.compute(["今天天气很好"], ["今天天气真好"])
    assert abs(res_cer["cer"] - 1.0 / 6.0) < 1e-6

    bleu = METRIC_REGISTRY.build("bleu")
    assert isinstance(bleu, BLEUMetric)
    assert bleu.compute(["the cat sat on the mat"], ["the cat sat on the mat"])["bleu"] > 99.0

    acc = METRIC_REGISTRY.build("acc")
    assert isinstance(acc, AccuracyMetric)
    assert abs(acc.compute(["Yes!", "no"], ["yes", "yes"])["acc"] - 0.5) < 1e-6


def test_configurable_text_normalizers_and_eval_configs() -> None:
    assert resolve_text_normalizer_name(None, metric_name="wer") == "default"
    assert resolve_text_normalizer_name("default", metric_name="wer") == "default"
    assert resolve_text_normalizer_name("whisper_en", metric_name="wer") == "whisper_en"
    assert resolve_text_normalizer_name("whisper_zh", metric_name="cer") == "whisper_zh"
    assert resolve_text_normalizer_name("auto", metric_name="wer") == "whisper_en"
    assert resolve_text_normalizer_name("auto", metric_name="cer") == "whisper_zh"
    assert resolve_text_normalizer_name("auto", metric_name="acc") == "default"
    assert resolve_text_normalizer_name("none", metric_name="wer") == "none"

    with pytest.raises(ValueError, match="Unsupported text_normalizer"):
        resolve_text_normalizer_name("unknown_norm", metric_name="wer")

    wer_raw = METRIC_REGISTRY.build("wer", normalizer="none")
    assert wer_raw.compute(["Hello, world!"], ["hello world"])["wer"] > 0.0

    cer_default = METRIC_REGISTRY.build("cer", normalizer="default")
    assert cer_default.compute(["今天，天气很好！"], ["今天 天气 很好"])["cer"] == 0.0

    cer_whisper_zh = METRIC_REGISTRY.build("cer", normalizer="whisper_zh")
    assert cer_whisper_zh.compute(["今天，天气很好！"], ["今天 天气 很好"])["cer"] == 0.0

    wer_whisper = METRIC_REGISTRY.build("wer", normalizer="whisper_en")
    res_en = wer_whisper.compute(
        ["Mr. Smith won't pay 20% in 1998."],
        ["mister smith will not pay twenty percent in nineteen ninety eight"],
    )
    assert res_en["wer"] == 0.0

    root = Path(__file__).resolve().parent.parent / "configs"
    base_cfg = load_config(base_cfg=root / "base.yaml")
    assert base_cfg.evaluation.text_normalizer == "default"

    en_cfg = load_config(base_cfg=root / "base.yaml", data_cfg=root / "eval" / "en_librispeech.yaml")
    assert en_cfg.evaluation.metric == "wer"
    assert en_cfg.evaluation.text_normalizer == "whisper_en"

    zh_cfg = load_config(base_cfg=root / "base.yaml", data_cfg=root / "eval" / "zh_aishell.yaml")
    assert zh_cfg.evaluation.metric == "cer"
    assert zh_cfg.evaluation.text_normalizer == "whisper_zh"

    with pytest.raises(ValueError, match="Unsupported text_normalizer"):
        load_config(
            base_cfg=root / "base.yaml",
            overrides=["evaluation.text_normalizer=invalid_norm"],
        )


def test_jsonl_and_webdataset_loaders_and_audio_processor(tmp_path: Path) -> None:
    """Verify AudioProcessor (fbank/whisper_mel/waveform), JsonlAudioDataset, and WebDataset tar streaming."""
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    manifest_path = tmp_path / "train.jsonl"
    tar_path = tmp_path / "shard_0000.tar"

    records = []
    with tarfile.open(tar_path, "w") as tf:
        for i, dur in enumerate((0.6, 1.0, 1.4, 0.8)):
            wav_file = wav_dir / f"utt_{i}.wav"
            _write_wav(wav_file, duration_sec=dur)
            rec = {
                "id": f"utt_{i}",
                "audio_path": str(wav_file),
                "duration": dur,
                "prompt": "Transcribe.",
                "target": f"sample {i}",
            }
            records.append(rec)

            # Pack into WebDataset tar shard
            tf.add(wav_file, arcname=f"utt_{i}.wav")
            meta_bytes = json.dumps(rec).encode("utf-8")
            info = tarfile.TarInfo(name=f"utt_{i}.json")
            info.size = len(meta_bytes)
            tf.addfile(info, io.BytesIO(meta_bytes))

    with manifest_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    for feat_type in ("fbank", "whisper_mel", "waveform"):
        proc = AudioProcessor(
            sample_rate=16000,
            feature_type=feat_type,
            n_mels=80,
            spec_augment_cfg={"enabled": feat_type != "waveform"},
        )
        ds = JsonlAudioDataset(processor=proc, manifest_path=manifest_path, is_training=True)
        assert len(ds) == 4
        sample = ds[0]
        if feat_type == "waveform":
            assert sample.audio_features.dim() == 1
        else:
            assert sample.audio_features.dim() == 2 and sample.audio_features.shape[1] == 80

    # Verify WebDataset streaming + in-buffer duration sorting
    wds_proc = AudioProcessor(sample_rate=16000, feature_type="fbank", n_mels=80)
    wds = WebDatasetAudioDataset(
        processor=wds_proc,
        shards=str(tmp_path / "shard_*.tar"),
        sort_buffer_size=16,
        is_training=False,
    )
    streamed = list(wds)
    assert len(streamed) == 4
    streamed_durs = [s.duration for s in streamed]
    assert streamed_durs == sorted(streamed_durs)


class _MockHFDataset:
    """Minimal duck-typed HuggingFace Dataset storing in-memory audio dicts."""

    def __init__(self, rows: list[dict]) -> None:
        self._rows = rows
        self.column_names = list(rows[0].keys()) if rows else []

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, key):
        if isinstance(key, str):
            return [r[key] for r in self._rows]
        return self._rows[key]

    def select(self, indices):
        return _MockHFDataset([self._rows[i] for i in indices])


def test_multiformat_datasets_memory_audio_and_cross_format_mixture(tmp_path: Path) -> None:
    """Verify Kaldi, CSV/TSV, HuggingFace in-memory audio, cross-format Mixture, and build_dataset/dataloader."""
    from src.data import (
        CsvAudioDataset,
        HuggingFaceAudioDataset,
        KaldiAudioDataset,
        MixtureAudioDataset,
        build_dataloader,
        build_dataset,
        infer_dataset_spec,
    )

    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    wavs = []
    for i, dur in enumerate((0.5, 0.8, 1.1)):
        p = wav_dir / f"a_{i}.wav"
        _write_wav(p, duration_sec=dur, sr=16000)
        wavs.append((p, dur))

    # 1. AudioProcessor in-memory waveform tuple (8kHz -> 16kHz resample) & HF audio dict
    proc_wav = AudioProcessor(sample_rate=16000, feature_type="waveform")
    arr_8k = np.sin(np.linspace(0, 10, 8000, dtype=np.float32))
    feats_tuple, dur_tuple = proc_wav.process((arr_8k, 8000))
    assert feats_tuple.dim() == 1 and abs(feats_tuple.numel() - 16000) <= 4
    assert abs(dur_tuple - 1.0) < 0.01

    feats_dict, dur_dict = proc_wav.process({"array": arr_8k, "sampling_rate": 8000})
    assert feats_dict.shape == feats_tuple.shape
    assert abs(dur_dict - 1.0) < 0.01

    # 2. Kaldi dataset (wav.scp + text + utt2dur)
    kaldi_dir = tmp_path / "kaldi_set"
    kaldi_dir.mkdir()
    (kaldi_dir / "wav.scp").write_text(
        f"k0 {wavs[0][0]}\nk1 {wavs[1][0]}\n", encoding="utf-8"
    )
    (kaldi_dir / "text").write_text("k0 你好世界\nk1 语音识别\n", encoding="utf-8")
    (kaldi_dir / "utt2dur").write_text("k0 0.5\nk1 0.8\n", encoding="utf-8")

    kaldi_ds = KaldiAudioDataset(processor=proc_wav, data_dir=kaldi_dir, is_training=False)
    assert len(kaldi_ds) == 2
    assert kaldi_ds.get_durations() == [0.5, 0.8]
    assert kaldi_ds[0].target == "你好世界"
    assert infer_dataset_spec(kaldi_dir)["name"] == "kaldi"

    # 3. TSV dataset with custom field_map
    tsv_path = tmp_path / "bench.tsv"
    tsv_path.write_text(
        f"clip_id\tfile\ttranscript\tsec\nc0\t{wavs[2][0]}\thello world\t1.1\n",
        encoding="utf-8",
    )
    csv_ds = CsvAudioDataset(
        processor=proc_wav,
        manifest_path=tsv_path,
        field_map={"id": "clip_id", "audio": "file", "target": "transcript", "duration": "sec"},
        is_training=False,
    )
    assert len(csv_ds) == 1
    assert csv_ds[0].id == "c0" and csv_ds[0].target == "hello world"
    assert infer_dataset_spec(tsv_path)["name"] == "csv"

    # 4. HuggingFace dataset (zero-copy in-memory waveform + field_map)
    hf_raw = _MockHFDataset(
        [
            {
                "utt": "hf_0",
                "speech": {"array": arr_8k, "sampling_rate": 8000, "path": "virtual_0.flac"},
                "sentence": "english replay one",
                "dur": 1.0,
            },
            {
                "utt": "hf_1",
                "speech": {"array": arr_8k[:4000], "sampling_rate": 8000, "path": "virtual_1.flac"},
                "sentence": "english replay two",
                "dur": 0.5,
            },
        ]
    )
    hf_ds = HuggingFaceAudioDataset(
        processor=proc_wav,
        hf_dataset=hf_raw,
        field_map={"id": "utt", "audio": "speech", "target": "sentence", "duration": "dur"},
        is_training=False,
    )
    assert len(hf_ds) == 2
    assert hf_ds.get_durations() == [1.0, 0.5]
    assert hf_ds[0].target == "english replay one"
    assert hf_ds[0].audio_features.dim() == 1

    # 5. Cross-format MixtureAudioDataset (JSONL + Kaldi + TSV + HF) via unified build_dataset & build_dataloader
    jsonl_path = tmp_path / "zh.jsonl"
    jsonl_path.write_text(
        json.dumps({"id": "j0", "audio_path": str(wavs[0][0]), "duration": 0.5, "target": "测试"}) + "\n",
        encoding="utf-8",
    )
    mix_cfg = {
        "name": "mixture",
        "seed": 42,
        "datasets": [
            {"name": "jsonl", "weight": 2.0, "manifest_path": str(jsonl_path)},
            {"name": "kaldi", "weight": 1.0, "data_dir": str(kaldi_dir)},
            {
                "name": "csv",
                "weight": 1.0,
                "manifest_path": str(tsv_path),
                "field_map": {"id": "clip_id", "audio": "file", "target": "transcript", "duration": "sec"},
            },
        ],
    }
    mix_ds = build_dataset(mix_cfg, processor=proc_wav, is_training=True)
    assert isinstance(mix_ds, MixtureAudioDataset)
    # 1*2 (jsonl) + 2*1 (kaldi) + 1*1 (tsv) = 5 samples
    assert len(mix_ds) == 5
    assert len(mix_ds.get_durations()) == 5
    sample_targets = {mix_ds[i].target for i in range(len(mix_ds))}
    assert {"测试", "你好世界", "语音识别", "hello world"} == sample_targets

    loader, num_batches = build_dataloader(
        mix_ds,
        cfg={
            "dataloader": {"num_workers": 0},
            "data": {"sampler": {"max_audio_seconds_per_batch": 2.0, "drop_last": False}},
            "seed": 42,
        },
        collator=lambda batch: batch,
        is_training=True,
    )
    assert num_batches >= 1
    batches = list(loader)
    assert sum(len(b) for b in batches) == 5


def test_end_to_end_train_checkpoint_predict_and_evaluate(
    mock_tokenizer: MockQwen3Tokenizer, tmp_path: Path
) -> None:
    """Run a complete mini training loop -> incremental save -> Predictor -> DistributedEvaluator."""
    torch.manual_seed(7)
    wav_dir = tmp_path / "audio"
    wav_dir.mkdir()
    manifest = tmp_path / "data.jsonl"

    rows = []
    for i, (dur, text) in enumerate([(0.6, "cat"), (0.9, "dog"), (0.7, "bird"), (1.1, "fish")]):
        p = wav_dir / f"s_{i}.wav"
        _write_wav(p, duration_sec=dur)
        rows.append(
            {
                "id": f"s_{i}",
                "audio_path": str(p),
                "duration": dur,
                "prompt": "Transcribe.",
                "target": text,
            }
        )
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    processor = AudioProcessor(sample_rate=16000, feature_type="fbank", n_mels=80)
    train_ds = JsonlAudioDataset(processor=processor, manifest_path=manifest, is_training=True)
    val_ds = JsonlAudioDataset(processor=processor, manifest_path=manifest, is_training=False)

    encoder = ConformerEncoder(
        backend="builtin",
        input_feat_dim=80,
        output_dim=32,
        subsampling_factor=4,
        num_layers=2,
        num_heads=4,
        ffn_dim=64,
        conv_kernel_size=7,
    )
    adaptor = ConvSubsamplerAdaptor(in_dim=32, out_dim=64, downsample_rate=2, hidden_dim=48)
    llm = make_tiny_qwen3_llm(mock_tokenizer, hidden_size=64, num_hidden_layers=2)
    model = AudioLLM(
        encoder=encoder,
        adaptor=adaptor,
        llm=llm,
        freeze_cfg={"encoder": True, "adaptor": False, "llm": True, "llm_lora": False},
    )

    builder = PromptBuilder(mock_tokenizer, template_type="qwen3", enable_thinking=False)
    collator = AudioLLMCollator(builder, pad_token_id=mock_tokenizer.pad_token_id, mode="train")
    batch_sampler = DistributedLengthGroupedSampler(
        train_ds.get_durations(),
        max_audio_seconds_per_batch=2.0,
        max_batch_size=2,
        shuffle=True,
        drop_last=False,
    )
    train_loader = DataLoader(train_ds, batch_sampler=batch_sampler, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=2, collate_fn=collator)

    cfg = {
        "train": {
            "output_dir": str(tmp_path / "ckpts"),
            "max_epochs": 2,
            "max_steps": 2,
            "grad_accum_steps": 2,
            "precision": "fp32",
            "lr": 1e-3,
            "lr_adaptor": 1e-3,
            "scheduler": "cosine",
            "warmup_steps": 1,
            "eval_interval_steps": 2,
            "save_interval_steps": 2,
            "save_total_limit": 2,
            "save_optimizer_state": True,
        },
        "logging": {"log_interval": 1, "tensorboard_dir": str(tmp_path / "tb")},
        "parallel": {"backend": "ddp"},  # Auto-unwraps cleanly for world_size=1!
    }

    parallel_engine = ParallelEngine(model, cfg, total_steps=2, device=torch.device("cpu"))
    trainer = TrainerEngine(
        parallel_engine=parallel_engine,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        tb_logger=TensorBoardLogger(log_dir=tmp_path / "tb"),
        ckpt_manager=CheckpointManager(tmp_path / "ckpts"),
    )
    result = trainer.train()
    assert result["global_step"] == 2
    assert result["best_val_loss"] is not None
    assert (tmp_path / "ckpts" / "final" / "metadata.json").is_file()
    assert (tmp_path / "ckpts" / "best" / "metadata.json").is_file()

    # Test MetricTracker independently
    tracker = MetricTracker(ema_decay=0.9)
    tracker.update(2.0, num_tokens=100, audio_seconds=10.0, num_samples=2)
    tracker.update(4.0, num_tokens=100, audio_seconds=10.0, num_samples=2)
    stats = tracker.sync_and_compute(device=torch.device("cpu"))
    assert abs(stats["loss_step"] - 3.0) < 1e-6
    assert stats["tokens_per_sec"] > 0

    # Test AudioLLMPredictor + DistributedEvaluator
    predictor = AudioLLMPredictor(model, processor, builder, device=torch.device("cpu"))
    single_res = predictor.predict_single(wav_dir / "s_0.wav", "Transcribe.", max_new_tokens=4)
    assert single_res.audio_duration_sec > 0.5
    assert single_res.rtf >= 0.0

    eval_out = tmp_path / "eval_out"
    evaluator = DistributedEvaluator(
        predictor=predictor,
        dataset=val_ds,
        metric_name="wer",
        output_dir=eval_out,
        batch_size=2,
        num_workers=0,
        generation_kwargs={"max_new_tokens": 4, "do_sample": False},
        num_badcases=2,
    )
    summary = evaluator.evaluate()
    assert summary["num_samples"] == 4
    assert "wer" in summary["metrics"]
    assert (eval_out / "eval_results.jsonl").is_file()
    assert (eval_out / "badcases.jsonl").is_file()
    assert (eval_out / "eval_summary.json").is_file()
    assert len((eval_out / "eval_results.jsonl").read_text(encoding="utf-8").splitlines()) == 4
    assert len((eval_out / "badcases.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def _ddp_worker(rank: int, world_size: int, tmpdir_str: str) -> None:
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    tmpdir = Path(tmpdir_str)
    store_path = tmpdir / "ddp_filestore"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        torch.manual_seed(42)
        tok = MockQwen3Tokenizer(vocab_size=256)
        proc = AudioProcessor(sample_rate=16000, feature_type="fbank", n_mels=80)
        ds = JsonlAudioDataset(processor=proc, manifest_path=tmpdir / "data.jsonl", is_training=True)

        enc = ConformerEncoder(
            backend="builtin",
            input_feat_dim=80,
            output_dim=32,
            subsampling_factor=4,
            num_layers=2,
            num_heads=4,
            ffn_dim=64,
            conv_kernel_size=7,
        )
        adp = ConvSubsamplerAdaptor(in_dim=32, out_dim=64, downsample_rate=2, hidden_dim=48)
        llm = make_tiny_qwen3_llm(tok, hidden_size=64, num_hidden_layers=2)
        model = AudioLLM(
            enc,
            adp,
            llm,
            freeze_cfg={"encoder": True, "adaptor": False, "llm": True, "llm_lora": False},
        )

        builder = PromptBuilder(tok, template_type="qwen3", enable_thinking=False)
        collator = AudioLLMCollator(builder, pad_token_id=tok.pad_token_id, mode="train")
        sampler = DistributedLengthGroupedSampler(
            ds.get_durations(),
            max_audio_seconds_per_batch=1.5,
            max_batch_size=2,
            shuffle=True,
            drop_last=True,
        )
        loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collator)

        cfg = {
            "train": {
                "output_dir": str(tmpdir / "ckpts"),
                "max_epochs": 1,
                "max_steps": 1,
                "grad_accum_steps": 2,
                "precision": "fp32",
                "lr": 1e-3,
                "eval_interval_steps": 1,
                "save_interval_steps": 1,
            },
            "logging": {"log_interval": 1},
            "parallel": {"backend": "ddp", "find_unused_parameters": False},
        }
        pe = ParallelEngine(model, cfg, total_steps=1, device=torch.device("cpu"))
        trainer = TrainerEngine(
            parallel_engine=pe,
            train_loader=loader,
            val_loader=loader,
            cfg=cfg,
            ckpt_manager=CheckpointManager(tmpdir / "ckpts"),
        )
        res = trainer.train()
        assert res["global_step"] == 1

        # Verify 2-rank DistributedEvaluator all_gather_object & deduplication
        eval_ds = JsonlAudioDataset(
            processor=proc, manifest_path=tmpdir / "data.jsonl", is_training=False
        )
        pred = AudioLLMPredictor(model, proc, builder, device=torch.device("cpu"))
        evaluator = DistributedEvaluator(
            pred,
            eval_ds,
            metric_name="cer",
            output_dir=tmpdir / "eval_out",
            batch_size=2,
            num_workers=0,
            generation_kwargs={"max_new_tokens": 4, "do_sample": False},
        )
        summary = evaluator.evaluate()
        assert summary["num_samples"] == 8
    finally:
        dist.destroy_process_group()


def _can_bind_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            s.listen(1)
            port = s.getsockname()[1]
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return True
    except OSError:
        return False


@pytest.mark.skipif(
    not _can_bind_loopback(),
    reason="Loopback TCP sockets are restricted in this environment; run on host/Linux server.",
)
def test_two_rank_ddp_training_and_distributed_eval(tmp_path: Path) -> None:
    """Verify real 2-rank PyTorch DDP training (with no_sync grad accum) + DistributedEvaluator."""
    rows = []
    for i in range(8):
        wav = tmp_path / f"u{i}.wav"
        dur = 0.5 + 0.1 * i
        _write_wav(wav, duration_sec=dur)
        rows.append(
            {
                "id": f"u{i}",
                "audio_path": str(wav),
                "duration": dur,
                "prompt": "Transcribe.",
                "target": f"word {i}",
            }
        )
    (tmp_path / "data.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    mp.spawn(_ddp_worker, args=(2, str(tmp_path)), nprocs=2, join=True)

    assert (tmp_path / "ckpts" / "final" / "adaptor.safetensors").is_file()
    assert len((tmp_path / "eval_out" / "eval_results.jsonl").read_text(encoding="utf-8").splitlines()) == 8

