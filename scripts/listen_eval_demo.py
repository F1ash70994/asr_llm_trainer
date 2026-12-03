#!/usr/bin/env python3
"""Lightweight Web UI to search eval_results.jsonl by sample ID and listen to the exact audio.

Supports:
  - Local audio files (JSONL / Kaldi / CSV paths)
  - HuggingFace Parquet/Arrow datasets (reads raw audio bytes directly, zero disk extraction & no torchcodec)
  - Reusing the exact same ``--data_cfg`` YAML (or CLI ``--eval_data``) used by ``scripts/eval.py``

Examples:
    # 1. AISHELL-1 (reusing eval YAML)
    python scripts/listen_eval_demo.py \
      --eval_results outputs/canary_ft_zh/eval_results.jsonl \
      --data_cfg configs/eval/zh_aishell.yaml \
      --override data.eval.path=/lizhou/data/AISHELL-1 \
      --port 7860

    # 2. Direct CLI args (no YAML needed)
    python scripts/listen_eval_demo.py \
      --eval_results outputs/canary_ft_zh/eval_results.jsonl \
      --eval_data /lizhou/data/AISHELL-1 \
      --eval_split test \
      --field_map id=WavPath audio=audio \
      --port 7860

    # 3. LibriSpeech English
    python scripts/listen_eval_demo.py \
      --eval_results outputs/canary_ft_en_clean/eval_results.jsonl \
      --data_cfg configs/eval/en_librispeech.yaml \
      --override data.eval.path=/lizhou/data/librispeech_asr data.eval.subset=clean \
      --port 7860
"""

from __future__ import annotations

import argparse
import io
import json
import mimetypes
import os
import re
import signal
import sys
import urllib.parse
from collections.abc import Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import load_config


def _parse_field_map(pairs: List[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Invalid --field_map entry '{item}'. Expected 'canonical=column'.")
        k, v = item.split("=", 1)
        mapping[k.strip()] = v.strip()
    return mapping


def _detect_audio_mime_and_ext(data: bytes, filename_hint: Optional[str] = None) -> Tuple[str, str]:
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav", ".wav"
    if data[:4] == b"fLaC":
        return "audio/flac", ".flac"
    if data[:4] == b"OggS":
        return "audio/ogg", ".ogg"
    if data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return "audio/mpeg", ".mp3"
    if filename_hint:
        mime, _ = mimetypes.guess_type(filename_hint)
        ext = Path(filename_hint).suffix or ".wav"
        if mime:
            return mime, ext
    return "audio/wav", ".wav"


class EvalAudioStore:
    """Indexes eval_results.jsonl and resolves raw audio bytes by sample ID on demand."""

    def __init__(
        self,
        *,
        eval_results_path: Path,
        ds_spec: Optional[Mapping[str, Any]] = None,
        audio_root: str = "",
    ) -> None:
        self.eval_results_path = eval_results_path
        self.audio_root = Path(audio_root) if audio_root else None
        self.records: List[Dict[str, Any]] = self._load_results(eval_results_path)
        self.records_by_id: Dict[str, Dict[str, Any]] = {str(r["id"]): r for r in self.records}

        self.summary: Dict[str, Any] = {}
        summary_path = eval_results_path.parent / "eval_summary.json"
        if summary_path.is_file():
            try:
                self.summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                self.summary = {}

        # Optional HuggingFace dataset backing store (zero-copy raw bytes via Audio(decode=False))
        self._hf_dataset: Any = None
        self._hf_audio_col: str = "audio"
        self._hf_id_to_idx: Dict[str, int] = {}
        self._hf_stem_to_idx: Dict[str, int] = {}
        self._kaldi_wav_map: Dict[str, str] = {}

        if ds_spec:
            self._init_dataset_backend(ds_spec)

    @staticmethod
    def _load_results(path: Path) -> List[Dict[str, Any]]:
        if not path.is_file():
            raise FileNotFoundError(f"eval_results.jsonl not found: {path}")
        records: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                obj.setdefault("id", f"row_{line_no}")
                obj.setdefault("prediction", "")
                obj.setdefault("reference", "")
                obj.setdefault("sample_score", 0.0)
                obj.setdefault("duration", 0.0)
                records.append(obj)
        print(f"[AudioDemo] Loaded {len(records)} eval records from {path}")
        return records

    def _init_dataset_backend(self, ds_spec: Mapping[str, Any]) -> None:
        ds_name = str(ds_spec.get("name", "huggingface")).lower()
        if ds_name == "kaldi":
            wav_scp = Path(str(ds_spec["data_dir"])) / str(ds_spec.get("wav_scp", "wav.scp"))
            if wav_scp.is_file():
                with wav_scp.open("r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split(maxsplit=1)
                        if len(parts) == 2 and not parts[1].endswith("|"):
                            self._kaldi_wav_map[parts[0]] = parts[1].strip()
                print(f"[AudioDemo] Indexed {len(self._kaldi_wav_map)} Kaldi wav.scp entries.")
            return

        if ds_name not in {"huggingface", "hf", "parquet"}:
            return

        import datasets

        path = ds_spec.get("path")
        subset = ds_spec.get("subset")
        split = str(ds_spec.get("split", "test"))
        data_files = ds_spec.get("data_files")
        load_from_disk = bool(ds_spec.get("load_from_disk", False))
        field_map = dict(ds_spec.get("field_map") or {})

        if load_from_disk:
            loaded = datasets.load_from_disk(str(path))
            ds = loaded[split] if isinstance(loaded, datasets.DatasetDict) else loaded
        else:
            resolved_path = path
            resolved_files = data_files
            if resolved_path and Path(str(resolved_path)).suffix.lower() in {".parquet", ".arrow"}:
                resolved_files = resolved_path
                resolved_path = "parquet" if Path(str(resolved_path)).suffix.lower() == ".parquet" else "arrow"
            kwargs: Dict[str, Any] = {"split": split}
            if subset:
                kwargs["name"] = subset
            if resolved_files is not None:
                kwargs["data_files"] = resolved_files
            ds = datasets.load_dataset(str(resolved_path or "parquet"), **kwargs)

        # Disable HF's built-in torchcodec decoder so we read raw encoded bytes directly
        features = getattr(ds, "features", None)
        if features and hasattr(ds, "cast_column"):
            for col_name, feat in list(features.items()):
                if isinstance(feat, datasets.Audio):
                    ds = ds.cast_column(col_name, datasets.Audio(decode=False))

        self._hf_dataset = ds
        self._hf_audio_col = field_map.get("audio", "audio")
        id_col = field_map.get("id", "id")

        col_names = list(getattr(ds, "column_names", []) or [])
        if id_col not in col_names:
            # Auto-detect common ID columns if user omitted --field_map
            for candidate in ("id", "WavPath", "utt_id", "file", "audio_path"):
                if candidate in col_names:
                    id_col = candidate
                    break

        if id_col in col_names:
            id_values = ds[id_col]
            for idx, val in enumerate(id_values):
                key = str(val)
                self._hf_id_to_idx[key] = idx
                self._hf_stem_to_idx[Path(key).name] = idx
                self._hf_stem_to_idx[Path(key).stem] = idx
        print(
            f"[AudioDemo] Indexed HuggingFace dataset ({path}/{subset or '-'}/{split}): "
            f"{len(ds)} rows, id_col='{id_col}', audio_col='{self._hf_audio_col}'"
        )

    def _resolve_local_file(self, raw_path: Optional[str]) -> Optional[Path]:
        if not raw_path:
            return None
        p = Path(raw_path)
        if p.is_file():
            return p
        if self.audio_root is not None:
            candidate = self.audio_root / p
            if candidate.is_file():
                return candidate
        return None

    def get_audio_bytes(self, sample_id: str) -> Tuple[bytes, str, str]:
        """Return ``(raw_bytes, mime_type, download_filename)`` for ``sample_id``."""
        rec = self.records_by_id.get(sample_id)

        # 1. Try direct local path from eval_results.jsonl
        if rec is not None:
            local_file = self._resolve_local_file(rec.get("audio_path"))
            if local_file is not None:
                data = local_file.read_bytes()
                mime, ext = _detect_audio_mime_and_ext(data, local_file.name)
                return data, mime, local_file.name

        # 2. Try Kaldi wav.scp map
        if sample_id in self._kaldi_wav_map:
            local_file = self._resolve_local_file(self._kaldi_wav_map[sample_id])
            if local_file is not None:
                data = local_file.read_bytes()
                mime, ext = _detect_audio_mime_and_ext(data, local_file.name)
                return data, mime, f"{Path(sample_id).stem}{ext}"

        # 3. Try HuggingFace dataset raw bytes
        if self._hf_dataset is not None:
            idx: Optional[int] = self._hf_id_to_idx.get(sample_id)
            if idx is None:
                idx = self._hf_stem_to_idx.get(Path(sample_id).name) or self._hf_stem_to_idx.get(
                    Path(sample_id).stem
                )
            if idx is None and rec is not None and rec.get("audio_path"):
                ap = str(rec["audio_path"])
                idx = self._hf_stem_to_idx.get(Path(ap).name) or self._hf_stem_to_idx.get(Path(ap).stem)
            if idx is None:
                m = re.fullmatch(r"hf_(\d+)", sample_id)
                if m:
                    cand = int(m.group(1))
                    if 0 <= cand < len(self._hf_dataset):
                        idx = cand

            if idx is not None:
                row = self._hf_dataset[idx]
                audio_val = row.get(self._hf_audio_col)
                if isinstance(audio_val, Mapping):
                    raw_bytes = audio_val.get("bytes")
                    hint_path = audio_val.get("path")
                    if raw_bytes is not None:
                        data = bytes(raw_bytes)
                        mime, ext = _detect_audio_mime_and_ext(data, hint_path)
                        fname = Path(hint_path).name if hint_path else f"{Path(sample_id).stem}{ext}"
                        return data, mime, fname
                    if hint_path:
                        local_file = self._resolve_local_file(str(hint_path))
                        if local_file is not None:
                            data = local_file.read_bytes()
                            mime, ext = _detect_audio_mime_and_ext(data, local_file.name)
                            return data, mime, local_file.name
                    if audio_val.get("array") is not None:
                        import soundfile as sf

                        buf = io.BytesIO()
                        sf.write(buf, audio_val["array"], int(audio_val.get("sampling_rate", 16000)), format="WAV")
                        data = buf.getvalue()
                        return data, "audio/wav", f"{Path(sample_id).stem}.wav"
                elif isinstance(audio_val, (str, Path)):
                    local_file = self._resolve_local_file(str(audio_val))
                    if local_file is not None:
                        data = local_file.read_bytes()
                        mime, ext = _detect_audio_mime_and_ext(data, local_file.name)
                        return data, mime, local_file.name

        raise FileNotFoundError(
            f"Audio not found for id='{sample_id}'. "
            "Pass --data_cfg / --eval_data (for HF datasets) or --audio_root (for relative file paths)."
        )

    def search(
        self,
        *,
        query: str = "",
        sort_by: str = "score_desc",
        min_score: Optional[float] = None,
        page: int = 1,
        page_size: int = 30,
    ) -> Dict[str, Any]:
        q = query.strip().lower()
        filtered = self.records
        if q:
            filtered = [
                r
                for r in filtered
                if q in str(r["id"]).lower()
                or q in str(r.get("reference", "")).lower()
                or q in str(r.get("prediction", "")).lower()
            ]
        if min_score is not None:
            filtered = [r for r in filtered if float(r.get("sample_score", 0.0)) >= min_score]

        if sort_by == "score_desc":
            filtered = sorted(filtered, key=lambda r: float(r.get("sample_score", 0.0)), reverse=True)
        elif sort_by == "score_asc":
            filtered = sorted(filtered, key=lambda r: float(r.get("sample_score", 0.0)))
        elif sort_by == "dur_desc":
            filtered = sorted(filtered, key=lambda r: float(r.get("duration", 0.0)), reverse=True)
        elif sort_by == "id_asc":
            filtered = sorted(filtered, key=lambda r: str(r["id"]))

        total = len(filtered)
        page_size = max(1, min(200, int(page_size)))
        total_pages = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(total_pages, int(page)))
        start = (page - 1) * page_size
        items = filtered[start : start + page_size]

        return {
            "total": total,
            "total_all": len(self.records),
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "items": items,
            "summary": self.summary,
            "results_path": str(self.eval_results_path),
        }


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ASR 评测集音频试听器</title>
  <style>
    :root {
      --bg: #0f172a; --card: #1e293b; --border: #334155;
      --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8;
      --good: #22c55e; --warn: #f59e0b; --bad: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); padding: 20px;
    }
    .container { max-width: 1280px; margin: 0 auto; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 18px; padding-bottom: 14px; border-bottom: 1px solid var(--border);
    }
    h1 { margin: 0; font-size: 20px; font-weight: 600; }
    .meta { font-size: 13px; color: var(--muted); }
    .controls {
      display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
      background: var(--card); padding: 14px; border-radius: 10px;
      border: 1px solid var(--border); margin-bottom: 16px;
    }
    input[type="text"], select {
      background: #0f172a; color: var(--text); border: 1px solid var(--border);
      border-radius: 6px; padding: 8px 12px; font-size: 14px; outline: none;
    }
    input[type="text"]:focus, select:focus { border-color: var(--accent); }
    #searchInput { flex: 1; min-width: 260px; }
    button {
      background: var(--accent); color: #0f172a; border: none; border-radius: 6px;
      padding: 8px 14px; font-size: 14px; font-weight: 600; cursor: pointer;
    }
    button.secondary { background: #334155; color: var(--text); font-weight: 500; }
    button:hover { opacity: 0.9; }
    button:disabled { opacity: 0.4; cursor: not-allowed; }
    .player-bar {
      position: sticky; top: 10px; z-index: 20;
      background: #0b1324; border: 1px solid var(--accent); border-radius: 10px;
      padding: 12px 16px; margin-bottom: 16px; display: none;
      box-shadow: 0 8px 24px rgba(0,0,0,0.4);
    }
    .player-bar.active { display: block; }
    .player-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 8px; }
    .player-texts { font-size: 14px; line-height: 1.6; margin-bottom: 8px; }
    .player-texts .label { color: var(--muted); font-size: 12px; margin-right: 6px; }
    audio { width: 100%; height: 38px; }
    .list { display: flex; flex-direction: column; gap: 10px; }
    .item {
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      padding: 12px 16px; transition: border-color 0.15s;
    }
    .item:hover { border-color: #475569; }
    .item.playing { border-color: var(--accent); }
    .item-top {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 8px; margin-bottom: 8px;
    }
    .id-text { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; color: var(--accent); word-break: break-all; }
    .badges { display: flex; gap: 8px; align-items: center; font-size: 12px; }
    .badge { padding: 2px 8px; border-radius: 999px; font-weight: 600; }
    .badge.good { background: rgba(34,197,94,0.18); color: #4ade80; }
    .badge.warn { background: rgba(245,158,11,0.18); color: #fbbf24; }
    .badge.bad { background: rgba(239,68,68,0.18); color: #f87171; }
    .badge.dur { background: #334155; color: #cbd5e1; }
    .text-row { font-size: 14px; line-height: 1.55; margin: 4px 0; word-break: break-word; }
    .text-row .tag {
      display: inline-block; width: 42px; font-size: 12px; font-weight: 600;
      color: var(--muted);
    }
    .ref-val { color: #e2e8f0; }
    .pred-val { color: #fde68a; }
    .pagination {
      display: flex; justify-content: center; align-items: center; gap: 12px;
      margin-top: 18px; font-size: 14px; color: var(--muted);
    }
    .empty { text-align: center; padding: 48px; color: var(--muted); }
    a.dl { color: var(--muted); font-size: 12px; text-decoration: none; border: 1px solid var(--border); padding: 4px 8px; border-radius: 6px; }
    a.dl:hover { color: var(--text); border-color: var(--text); }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>🎧 ASR 评测集音频试听器</h1>
        <div class="meta" id="summaryMeta">加载中...</div>
      </div>
      <div class="meta" id="countMeta"></div>
    </header>

    <div class="controls">
      <input id="searchInput" type="text" placeholder="输入样本 ID（如 BAC009S0770W0259）、参考文本或预测文本，回车搜索..." />
      <select id="sortSelect">
        <option value="score_desc">错误率从高到低 (Badcases 优先)</option>
        <option value="score_asc">错误率从低到高 (最好优先)</option>
        <option value="id_asc">按样本 ID 排序</option>
        <option value="dur_desc">按音频时长从长到短</option>
      </select>
      <button onclick="doSearch(1)">搜索</button>
      <button class="secondary" onclick="resetSearch()">重置</button>
    </div>

    <div id="playerBar" class="player-bar">
      <div class="player-head">
        <span class="id-text" id="playerId"></span>
        <div style="display:flex; gap:8px; align-items:center;">
          <a id="playerDownload" class="dl" href="#" download>下载音频</a>
          <button class="secondary" style="padding:4px 10px; font-size:12px;" onclick="closePlayer()">关闭</button>
        </div>
      </div>
      <div class="player-texts">
        <div><span class="label">REF:</span><span id="playerRef" class="ref-val"></span></div>
        <div><span class="label">PRD:</span><span id="playerPred" class="pred-val"></span></div>
      </div>
      <audio id="audioPlayer" controls preload="auto"></audio>
    </div>

    <div id="list" class="list"></div>
    <div id="pagination" class="pagination"></div>
  </div>

  <script>
    let currentPage = 1;
    let totalPages = 1;
    let currentPlayingId = null;

    function esc(str) {
      return String(str ?? "").replace(/[&<>"']/g, s => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }[s]));
    }

    function scoreClass(score) {
      if (score <= 0.1) return "good";
      if (score <= 0.5) return "warn";
      return "bad";
    }

    function playItem(id, refText, predText) {
      currentPlayingId = id;
      const bar = document.getElementById("playerBar");
      const player = document.getElementById("audioPlayer");
      const url = "/api/audio?id=" + encodeURIComponent(id);
      document.getElementById("playerId").textContent = id;
      document.getElementById("playerRef").textContent = refText;
      document.getElementById("playerPred").textContent = predText;
      document.getElementById("playerDownload").href = url + "&download=1";
      bar.classList.add("active");
      player.src = url;
      player.play().catch(() => {});
      document.querySelectorAll(".item").forEach(el => {
        el.classList.toggle("playing", el.dataset.id === id);
      });
    }

    function closePlayer() {
      const player = document.getElementById("audioPlayer");
      player.pause();
      document.getElementById("playerBar").classList.remove("active");
      currentPlayingId = null;
    }

    function resetSearch() {
      document.getElementById("searchInput").value = "";
      document.getElementById("sortSelect").value = "score_desc";
      doSearch(1);
    }

    async function doSearch(page = 1) {
      currentPage = page;
      const q = document.getElementById("searchInput").value;
      const sort = document.getElementById("sortSelect").value;
      const resp = await fetch(`/api/records?q=${encodeURIComponent(q)}&sort=${encodeURIComponent(sort)}&page=${page}&page_size=30`);
      const data = await resp.json();
      totalPages = data.total_pages;

      const s = data.summary || {};
      const m = s.metrics || {};
      const primaryKey = s.metric_name || "score";
      const primaryVal = m[primaryKey] !== undefined ? (m[primaryKey] * 100).toFixed(2) + "%" : "-";
      document.getElementById("summaryMeta").textContent =
        `${data.results_path} | 指标: ${primaryKey.toUpperCase()} = ${primaryVal} | Normalizer: ${s.text_normalizer || "-"}`;
      document.getElementById("countMeta").textContent =
        `匹配 ${data.total} / 共 ${data.total_all} 条`;

      const listEl = document.getElementById("list");
      if (!data.items.length) {
        listEl.innerHTML = '<div class="empty">未找到匹配的样本，请检查 ID 或关键字。</div>';
      } else {
        listEl.innerHTML = data.items.map(item => {
          const score = Number(item.sample_score || 0);
          const dur = Number(item.duration || 0).toFixed(2);
          const isPlaying = item.id === currentPlayingId ? " playing" : "";
          const audioUrl = "/api/audio?id=" + encodeURIComponent(item.id);
          return `
            <div class="item${isPlaying}" data-id="${esc(item.id)}">
              <div class="item-top">
                <span class="id-text">${esc(item.id)}</span>
                <div class="badges">
                  <span class="badge ${scoreClass(score)}">Score ${(score * 100).toFixed(1)}%</span>
                  <span class="badge dur">${dur}s</span>
                  <button style="padding:4px 10px; font-size:12px;"
                    onclick='playItem(${JSON.stringify(item.id)}, ${JSON.stringify(item.reference || "")}, ${JSON.stringify(item.prediction || "")})'>
                    ▶ 试听
                  </button>
                  <a class="dl" href="${audioUrl}&download=1" download>下载</a>
                </div>
              </div>
              <div class="text-row"><span class="tag">REF</span><span class="ref-val">${esc(item.reference)}</span></div>
              <div class="text-row"><span class="tag">PRD</span><span class="pred-val">${esc(item.prediction)}</span></div>
            </div>`;
        }).join("");
      }

      document.getElementById("pagination").innerHTML = `
        <button class="secondary" ${page <= 1 ? "disabled" : ""} onclick="doSearch(${page - 1})">上一页</button>
        <span>第 ${data.page} / ${data.total_pages} 页</span>
        <button class="secondary" ${page >= data.total_pages ? "disabled" : ""} onclick="doSearch(${page + 1})">下一页</button>
      `;

      // Auto-play immediately if user searched an exact unique sample ID
      if (q.trim() && data.items.length === 1) {
        const only = data.items[0];
        playItem(only.id, only.reference || "", only.prediction || "");
      }
    }

    document.getElementById("searchInput").addEventListener("keydown", e => {
      if (e.key === "Enter") doSearch(1);
    });
    document.getElementById("sortSelect").addEventListener("change", () => doSearch(1));

    doSearch(1);
  </script>
</body>
</html>
"""


def make_handler(store: EvalAudioStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # Keep terminal clean

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path in {"/", "/index.html"}:
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            qs = urllib.parse.parse_qs(parsed.query)

            if parsed.path == "/api/records":
                q = qs.get("q", [""])[0]
                sort_by = qs.get("sort", ["score_desc"])[0]
                page = int(qs.get("page", ["1"])[0])
                page_size = int(qs.get("page_size", ["30"])[0])
                min_score_raw = qs.get("min_score", [None])[0]
                min_score = float(min_score_raw) if min_score_raw not in (None, "") else None
                res = store.search(
                    query=q,
                    sort_by=sort_by,
                    min_score=min_score,
                    page=page,
                    page_size=page_size,
                )
                self._send_json(res)
                return

            if parsed.path == "/api/audio":
                sample_id = qs.get("id", [""])[0]
                download = qs.get("download", ["0"])[0] == "1"
                if not sample_id:
                    self._send_json({"error": "Missing 'id' query parameter."}, status=HTTPStatus.BAD_REQUEST)
                    return
                try:
                    data, mime, fname = store.get_audio_bytes(sample_id)
                except FileNotFoundError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                    return
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                    return

                total = len(data)
                range_header = self.headers.get("Range")
                if range_header and range_header.startswith("bytes=") and not download:
                    range_spec = range_header[len("bytes=") :].split(",")[0].strip()
                    start_s, _, end_s = range_spec.partition("-")
                    start = int(start_s) if start_s else 0
                    end = int(end_s) if end_s else total - 1
                    end = min(end, total - 1)
                    if start > end or start >= total:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{total}")
                        self.end_headers()
                        return
                    chunk = data[start : end + 1]
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", mime)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(total))
                if download:
                    safe_name = urllib.parse.quote(fname)
                    self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{safe_name}")
                self.end_headers()
                self.wfile.write(data)
                return

            self._send_json({"error": "Not Found"}, status=HTTPStatus.NOT_FOUND)

    return Handler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive Web UI to search and listen to eval audio.")
    parser.add_argument(
        "--eval_results",
        type=str,
        required=True,
        help="Path to eval_results.jsonl (or badcases.jsonl) produced by scripts/eval.py.",
    )
    parser.add_argument(
        "--data_cfg",
        type=str,
        default=None,
        help="Optional eval data YAML (same as scripts/eval.py --data_cfg, e.g. configs/eval/zh_aishell.yaml).",
    )
    parser.add_argument(
        "--eval_data",
        type=str,
        default=None,
        help="Optional path/repo ID for HF/Kaldi dataset when --data_cfg is not provided.",
    )
    parser.add_argument("--eval_format", type=str, default=None, help="huggingface | kaldi | jsonl")
    parser.add_argument("--eval_subset", type=str, default=None, help="HF dataset subset/config name.")
    parser.add_argument("--eval_split", type=str, default="test", help="HF dataset split name.")
    parser.add_argument("--field_map", nargs="*", default=[], help="e.g. --field_map id=WavPath audio=audio")
    parser.add_argument("--audio_root", type=str, default="", help="Optional root for relative audio file paths.")
    parser.add_argument("--override", nargs="*", default=[], help="Dot-notation config overrides.")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind host (default 0.0.0.0).")
    parser.add_argument("--port", type=int, default=7860, help="HTTP port (default 7860).")
    return parser.parse_args()


class _FastExitHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> None:
    args = parse_args()
    ds_spec: Optional[Dict[str, Any]] = None

    if args.data_cfg:
        cfg = load_config(data_cfg=args.data_cfg, overrides=args.override)
        raw_spec = cfg.get("data", {}).get("eval") or cfg.get("data", {}).get("val")
        if raw_spec is not None:
            ds_spec = dict(raw_spec)
    elif args.eval_data:
        fmt = args.eval_format
        p = Path(args.eval_data)
        if fmt is None:
            fmt = "kaldi" if (p.is_dir() and (p / "wav.scp").is_file()) else "huggingface"
        ds_spec = {"name": fmt}
        if fmt == "kaldi":
            ds_spec["data_dir"] = args.eval_data
        else:
            ds_spec["path"] = args.eval_data
            if args.eval_subset:
                ds_spec["subset"] = args.eval_subset
            ds_spec["split"] = args.eval_split
        fmap = _parse_field_map(args.field_map)
        if fmap:
            ds_spec["field_map"] = fmap

    store = EvalAudioStore(
        eval_results_path=Path(args.eval_results),
        ds_spec=ds_spec,
        audio_root=args.audio_root,
    )

    server = _FastExitHTTPServer((args.host, args.port), make_handler(store))

    def _handle_exit(signum: int, _frame: Any) -> None:
        print("\nShutting down Audio Eval Listener.", flush=True)
        try:
            server.server_close()
        finally:
            os._exit(0)

    signal.signal(signal.SIGINT, _handle_exit)
    signal.signal(signal.SIGTERM, _handle_exit)

    print("=" * 72)
    print(f"Audio Eval Listener running at: http://127.0.0.1:{args.port}")
    print(f"If on remote Linux server, forward port locally via:")
    print(f"  ssh -L {args.port}:127.0.0.1:{args.port} <user>@<server_ip>")
    print("Press Ctrl+C to stop.")
    print("=" * 72, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
