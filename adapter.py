"""adapter.py — EntryPoint silero-vad 模块适配器（语音活动检测 / VAD）

契约依据：
    docs/ADAPTER_API.md §1.2（只绑回环）、§2（三端点）、§3（错误码）、§4.3（断开边界）
    docs/MODULE_SPEC.md §4（环境变量契约）、§5（模块产物协议）

推理契约核实来源（2026-12-13，上游 snakers4/silero-vad 源码）：
    src/silero_vad/utils_vad.py 的 OnnxWrapper：
        输入  input : float32 (B, context + window)  —— 16 kHz: window=512, context=64
                                                       8 kHz : window=256, context=32
              state : float32 (2, B, 128)，初始全零，逐 chunk 回灌
              sr    : int64 标量（8000 / 16000）
        输出  [speech_prob (B, 1), state]
    后处理移植自同文件 get_speech_timestamps / get_speech_timestamps_from_probs，
    默认值：threshold=0.5、neg_threshold=threshold-0.15（下限 0.01）、
    min_speech_duration_ms=250、min_silence_duration_ms=100、speech_pad_ms=30、
    min_silence_at_max_speech=98、use_max_poss_sil_at_max_speech=True。
    v6.3 release 说明：输入 / 输出 / opset 16 / IR 版本未变。

未核实项见 README「未核实项」；本文件不下载权重、不联网。
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

# ── 环境变量（MODULE_SPEC §4）──────────────────────────────────────────────
EP_HOST = os.getenv("EP_HOST", "127.0.0.1")  # 恒回环（ADAPTER_API §1.2）
EP_PORT = int(os.environ.get("EP_PORT", "18090"))
EP_MODEL_DIR = os.environ.get("EP_MODEL_DIR", "")
EP_MODELS_ROOT = os.environ.get("EP_MODELS_ROOT", "")
EP_MODEL_ID = os.environ.get("EP_MODEL_ID", "")
EP_DEVICE = os.environ.get("EP_DEVICE", "cpu")
EP_BACKEND = os.environ.get("EP_BACKEND", "cpu")
EP_WORKSPACE = os.environ.get("EP_WORKSPACE", "")
EP_MODULE_ID = os.environ.get("EP_MODULE_ID", "silero-vad")

MODULE_NAME = "Silero VAD 语音活动检测"
MODULE_VERSION = "0.1.0"
CAPABILITY = "vad"
# 请求级 params.model 变体 → 模型缓存根目录（EP_MODELS_ROOT）下的 target_dir
# 与 module.toml [[models]] 保持一致。
MODEL_TARGET_DIRS: Dict[str, str] = {
    "v6.3": "silero-vad-v6.3",
    "v6.3-16k-op15": "silero-vad-v6.3-16k-op15",
}

logging.basicConfig(
    level=logging.INFO,
    format=f"[{EP_MODULE_ID}] %(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(EP_MODULE_ID)

# 与 module.toml [interface.capabilities.params] 保持一致（/info 回显用）
PARAM_SCHEMA: Dict[str, Dict[str, Any]] = {
    "threshold": {
        "type": "float",
        "default": 0.5,
        "min": 0.0,
        "max": 1.0,
        "description": (
            "逐帧语音判定阈值：某帧概率 >= 该值才可能开启语音段（滞回：开启后"
            "需连续低于 neg_threshold 才结束）。它是**逐帧触发门限**，不是段级"
            "过滤门限——段的 confidence 是段内平均概率，允许低于 threshold。"
        ),
    },
    "neg_threshold": {
        "type": "float",
        "default": -1.0,
        "min": -1.0,
        "max": 1.0,
        "description": "退出阈值（滞回）；< 0 表示按 threshold - 0.15 自动推导",
    },
    "min_speech_duration_ms": {"type": "integer", "default": 250, "min": 0, "max": 60000},
    "min_silence_duration_ms": {"type": "integer", "default": 100, "min": 0, "max": 60000},
    "speech_pad_ms": {"type": "integer", "default": 30, "min": 0, "max": 5000},
    "max_speech_duration_s": {"type": "float", "default": 0.0, "min": 0.0},
    "sample_rate": {"type": "select", "default": "16000", "options": ["8000", "16000"]},
    "output_format": {"type": "select", "default": "json", "options": ["json", "rttm", "srt"]},
    "include_rttm": {"type": "boolean", "default": False},
    "include_srt": {"type": "boolean", "default": False},
    "timeout": {"type": "float", "default": 0.0, "min": 0.0},
}

# ── 模型状态 ───────────────────────────────────────────────────────────────
_session = None
_model_path: Optional[Path] = None
_supported_rates: List[int] = []
_load_error: Optional[str] = None
# 当前实际提供服务的变体 id（启动时取 EP_MODEL_ID；请求级切换成功后更新）
_active_model_id: str = EP_MODEL_ID or ""
# 已加载过的变体会话缓存：model_id → (session, path, supported_rates)。
# 切回旧变体时直接复用，避免重复加载。
_variant_cache: Dict[str, Tuple[Any, Path, List[int]]] = {}
# 串行化"解析目录 → 新建会话 → 原子替换全局状态"；推理持有局部 session 引用，
# 旧会话不主动 close（等待在途请求自然结束，由 GC 回收）。
_model_lock = threading.Lock()


def _find_onnx(model_dir: Path) -> Optional[Path]:
    """定位 ONNX 权重：优先已知文件名，其次目录内任意 .onnx（兼容手工放置）。"""
    for name in ("silero_vad.onnx", "silero_vad_16k_op15.onnx"):
        candidate = model_dir / name
        if candidate.is_file():
            return candidate
    hits = sorted(model_dir.rglob("*.onnx"))
    return hits[0] if hits else None


def _open_onnx_session(model_dir: Path) -> Tuple[Any, Path, List[int]]:
    """从目录加载并校验 ONNX 会话（CPU），返回 (session, path, supported_rates)。

    失败抛 RuntimeError（消息面向用户，包含目录/文件名/输入名等诊断）。
    """
    if not model_dir.is_dir():
        raise RuntimeError(f"模型目录不存在: {model_dir}")

    path = _find_onnx(model_dir)
    if path is None:
        raise RuntimeError(
            f"未在 {model_dir} 下找到 silero_vad.onnx / silero_vad_16k_op15.onnx；"
            "请经平台模型管理器下载 module.toml [[models]] 声明的权重，"
            "或手动放置后重启模块"
        )

    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        # 与上游 OnnxWrapper 一致：单线程，避免多请求互抢
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
    except Exception as exc:  # noqa: BLE001 - 启动期任何异常都转为 503
        raise RuntimeError(f"加载 ONNX 失败: {exc}") from exc

    names = {i.name for i in session.get_inputs()}
    missing = {"input", "state", "sr"} - names
    if missing:
        raise RuntimeError(
            f"ONNX 图输入名与核实契约不符（缺 {sorted(missing)}，实际 {sorted(names)}）；"
            "请确认权重为上游 silero_vad.onnx / silero_vad_16k_op15.onnx"
        )
    # 上游约定：文件名含 "16k" 的模型只支持 16000 Hz
    rates = [16000] if "16k" in path.name else [8000, 16000]
    return session, path, rates


def _load_model() -> None:
    """启动期加载激活变体（EP_MODEL_DIR）的 ONNX 会话；失败记录 _load_error（/health 503）。"""
    global _session, _model_path, _supported_rates, _load_error, _active_model_id

    if not EP_MODEL_DIR:
        _load_error = "EP_MODEL_DIR 未设置（平台应注入激活变体目录）"
        log.error(_load_error)
        return

    model_dir = Path(EP_MODEL_DIR)
    try:
        session, path, rates = _open_onnx_session(model_dir)
    except Exception as exc:  # noqa: BLE001 - 启动期任何异常都转为 503
        _load_error = str(exc)
        log.exception("模型加载失败: %s", exc)
        return
    _session = session
    _model_path = path
    _supported_rates = rates
    _load_error = None
    if EP_MODEL_ID:
        _active_model_id = EP_MODEL_ID
        _variant_cache[EP_MODEL_ID] = (session, path, list(rates))
    log.info("模型加载成功: %s (支持采样率 %s)", path.name, rates)


# ── 错误与参数 ─────────────────────────────────────────────────────────────
def _error(status_code: int, error_code: str, message: str, detail: Optional[str] = None):
    """ADAPTER_API §2.3 / §3 错误响应。"""
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "error",
            "error_code": error_code,
            "message": message,
            "detail": detail,
        },
    )


class InvalidParams(ValueError):
    """参数校验失败 → 422 INVALID_PARAMS。"""


class ModelNotLoaded(RuntimeError):
    """请求的变体目录/权重本地缺失或不完整 → 503 MODEL_NOT_LOADED。"""


def _resolve_variant_dir(model_id: str) -> Path:
    """解析变体目录：EP_MODELS_ROOT/<target_dir> 优先；

    仅当请求 id 等于当前激活的 EP_MODEL_ID 时，才在根目录缺失时回退 EP_MODEL_DIR。
    未知 id 抛 InvalidParams；本地目录缺失抛 ModelNotLoaded（绝不联网下载、绝不回退到其它模型）。
    """
    target = MODEL_TARGET_DIRS.get(model_id)
    if target is None:
        raise InvalidParams(
            f"未知的模型变体: {model_id!r}；可选: {', '.join(MODEL_TARGET_DIRS)}"
        )
    candidates: List[Path] = []
    if EP_MODELS_ROOT:
        candidates.append(Path(EP_MODELS_ROOT) / target)
    if EP_MODEL_DIR and model_id == EP_MODEL_ID:
        candidates.append(Path(EP_MODEL_DIR))
    for path in candidates:
        if path.is_dir():
            return path
    expected = (
        ", ".join(str(p) for p in candidates)
        if candidates
        else f"<EP_MODELS_ROOT>/{target}（EP_MODELS_ROOT 未设置）"
    )
    raise ModelNotLoaded(
        f"model '{model_id}' not present locally; expected one of: {expected}. "
        "Download it via the platform model manager（或切换激活变体并重启模块）."
    )


def _select_model(params: Dict[str, Any]) -> Tuple[Any, str, List[int]]:
    """按请求级 params.model 选择/切换 ONNX 会话；返回 (session, model_id, supported_rates)。

    - 缺省 / null / 空串：沿用当前会话与激活模型，不重载。
    - 显式 id：同一变体复用当前会话；切回已加载过的变体复用缓存；
      否则在锁内完成"解析目录 → 新建并校验 ONNX 会话 → 原子替换全局状态"。
      任何失败都抛异常且不破坏现有会话（旧会话由在途推理的局部引用继续持有）。
    调用方负责持有 _model_lock。
    """
    global _session, _model_path, _supported_rates, _load_error, _active_model_id

    raw = params.get("model")
    if raw is None:
        requested = ""
    elif isinstance(raw, str):
        requested = raw.strip()
    else:
        raise InvalidParams(f"model 需要字符串，得到: {raw!r}")
    if not requested:
        return _session, _active_model_id, _supported_rates

    if requested not in MODEL_TARGET_DIRS:
        raise InvalidParams(
            f"未知的模型变体: {requested!r}；可选: {', '.join(MODEL_TARGET_DIRS)}"
        )
    if _session is not None and _active_model_id == requested:
        return _session, _active_model_id, _supported_rates

    if requested in _variant_cache:
        session, path, rates = _variant_cache[requested]
    else:
        model_dir = _resolve_variant_dir(requested)
        try:
            session, path, rates = _open_onnx_session(model_dir)
        except Exception as exc:  # noqa: BLE001 - 加载/校验失败统一转 503
            raise ModelNotLoaded(f"模型 '{requested}' 加载失败: {exc}") from exc
        _variant_cache[requested] = (session, path, list(rates))

    _session = session
    _model_path = path
    _supported_rates = list(rates)
    _active_model_id = requested
    _load_error = None
    log.info("请求级切换模型: %s (%s, 支持采样率 %s)", requested, path, rates)
    return session, requested, _supported_rates


def _parse_params(raw: Any) -> Dict[str, Any]:
    """params 可能是 dict（JSON body）或 JSON 字符串（multipart）。"""
    if raw is None:
        return {}
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InvalidParams(f"params 不是合法 JSON: {exc}") from None
        return parsed if isinstance(parsed, dict) else {}
    if isinstance(raw, dict):
        return raw
    raise InvalidParams("params 必须是 JSON 对象")


def _as_float(params: Dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    raw = params.get(key, default)
    if raw is None or raw == "":
        raw = default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise InvalidParams(f"参数 {key} 需要数值，得到: {raw!r}") from None
    if not (lo <= value <= hi):
        raise InvalidParams(f"参数 {key} 需在 [{lo}, {hi}] 范围，得到: {value!r}")
    return value


def _as_int(params: Dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    raw = params.get(key, default)
    if raw is None or raw == "":
        raw = default
    if isinstance(raw, bool):
        raise InvalidParams(f"参数 {key} 需要整数，得到: {raw!r}")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise InvalidParams(f"参数 {key} 需要整数，得到: {raw!r}") from None
    if value != int(value):
        raise InvalidParams(f"参数 {key} 需要整数，得到: {raw!r}")
    value = int(value)
    if not (lo <= value <= hi):
        raise InvalidParams(f"参数 {key} 需在 [{lo}, {hi}] 范围，得到: {value!r}")
    return value


def _as_bool(params: Dict[str, Any], key: str, default: bool) -> bool:
    raw = params.get(key, default)
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        text = raw.strip().lower()
        if text in ("true", "1", "yes", "on"):
            return True
        if text in ("false", "0", "no", "off"):
            return False
    raise InvalidParams(f"参数 {key} 需要布尔值，得到: {raw!r}")


def _as_choice(params: Dict[str, Any], key: str, default: str, choices: Tuple[str, ...]) -> str:
    raw = params.get(key, default)
    if raw is None or raw == "":
        raw = default
    value = str(raw).strip().lower()
    if value not in choices:
        raise InvalidParams(f"参数 {key} 需为 {list(choices)} 之一，得到: {raw!r}")
    return value


# ── 音频 ───────────────────────────────────────────────────────────────────
def _read_audio(path: Path) -> Tuple[np.ndarray, int]:
    """读取音频并下混为单声道 float32。"""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return np.ascontiguousarray(audio, dtype=np.float32), int(sr)


def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """重采样到 target_sr；scipy 不可用时回退线性插值。"""
    if orig_sr == target_sr:
        return audio
    try:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(orig_sr, target_sr)
        return resample_poly(audio, target_sr // g, orig_sr // g).astype(np.float32)
    except ImportError:
        ratio = target_sr / orig_sr
        n_out = max(1, int(len(audio) * ratio))
        indices = np.linspace(0, len(audio) - 1, n_out)
        return np.interp(indices, np.arange(len(audio)), audio).astype(np.float32)


def _prepare_audio(
    audio: np.ndarray, sr: int, target_sr: int
) -> Tuple[np.ndarray, int]:
    """把输入音频规整到 target_sr。

    与上游一致：源采样率是 16000 的整数倍时直接抽取（decimate）到 16000；
    其余情况重采样。
    """
    if sr == target_sr:
        return audio, sr
    if target_sr == 16000 and sr % 16000 == 0:
        step = sr // 16000
        return audio[::step], 16000
    return _resample(audio, sr, target_sr), target_sr


# ── 推理 ───────────────────────────────────────────────────────────────────
class InferenceTimeout(Exception):
    """超过 params.timeout → 504 TIMEOUT。"""


def _run_vad(
    audio: np.ndarray,
    sr: int,
    deadline: Optional[float],
    session: Any = None,
) -> List[float]:
    """逐 window 推理，返回每帧语音概率（与上游 audio_forward 等价）。

    session 为本请求解析出的 ONNX 会话局部引用（请求级切换后旧会话仍在途可用）；
    缺省回退全局 _session 以保持既有调用兼容。
    """
    sess = session if session is not None else _session
    if sess is None:
        raise ModelNotLoaded("模型未加载")
    window = 512 if sr == 16000 else 256
    context_size = 64 if sr == 16000 else 32
    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros((1, context_size), dtype=np.float32)
    sr_arr = np.array(sr, dtype=np.int64)

    total = len(audio)
    probs: List[float] = []
    last_report = 0.0
    for start in range(0, total, window):
        chunk = audio[start : start + window]
        if len(chunk) < window:
            chunk = np.pad(chunk, (0, window - len(chunk)))
        x = np.concatenate([context, chunk.reshape(1, -1)], axis=1).astype(np.float32)
        outs = sess.run(None, {"input": x, "state": state, "sr": sr_arr})
        out, state = outs[0], outs[1]
        context = x[:, -context_size:].copy()
        probs.append(float(np.asarray(out).reshape(-1)[0]))

        now = time.monotonic()
        if deadline is not None and now > deadline:
            raise InferenceTimeout("VAD 推理超时")
        if now - last_report >= 1.0:
            last_report = now
            pct = min(100, int((start + window) * 100 / max(1, total)))
            print(f"[EP-PROGRESS] {pct} vad frames={len(probs)}", flush=True)
    return probs


def _probs_to_segments(
    probs: List[float],
    sr: int,
    threshold: float,
    neg_threshold: float,
    min_speech_ms: int,
    max_speech_s: float,
    min_silence_ms: int,
    speech_pad_ms: int,
    audio_len_samples: int,
) -> List[Dict[str, int]]:
    """概率序列 → 语音段（采样点），移植自上游 get_speech_timestamps_from_probs。

    固定 use_max_poss_sil_at_max_speech=True、min_silence_at_max_speech=98。
    max_speech_s <= 0 视为不限（上游默认 float('inf')）。
    """
    window = 512 if sr == 16000 else 256
    min_speech_samples = sr * min_speech_ms / 1000.0
    speech_pad_samples = sr * speech_pad_ms / 1000.0
    if max_speech_s > 0:
        max_speech_samples: float = sr * max_speech_s - window - 2 * speech_pad_samples
    else:
        max_speech_samples = float("inf")
    min_silence_samples = sr * min_silence_ms / 1000.0
    min_silence_at_max = sr * 98 / 1000.0

    triggered = False
    speeches: List[Dict[str, int]] = []
    current: Dict[str, int] = {}
    temp_end = 0
    prev_end = next_start = 0
    possible_ends: List[Tuple[int, int]] = []

    for i, prob in enumerate(probs):
        cur_sample = window * i

        if prob >= threshold and temp_end:
            sil_dur = cur_sample - temp_end
            if sil_dur > min_silence_at_max:
                possible_ends.append((temp_end, sil_dur))
            temp_end = 0
            if next_start < prev_end:
                next_start = cur_sample

        if prob >= threshold and not triggered:
            triggered = True
            current = {"start": cur_sample}
            continue

        if triggered and (cur_sample - current["start"] > max_speech_samples):
            if possible_ends:
                prev_end, dur = max(possible_ends, key=lambda item: item[1])
                current["end"] = prev_end
                speeches.append(current)
                current = {}
                next_start = prev_end + dur
                if next_start < prev_end + cur_sample:
                    current = {"start": next_start}
                else:
                    triggered = False
                prev_end = next_start = temp_end = 0
                possible_ends = []
            else:
                current["end"] = cur_sample
                speeches.append(current)
                current = {}
                if temp_end or prob < neg_threshold:
                    triggered = False
                else:
                    current = {"start": cur_sample}
                prev_end = next_start = temp_end = 0
                possible_ends = []
                continue

        if prob < neg_threshold and triggered:
            if not temp_end:
                temp_end = cur_sample
            sil_dur_now = cur_sample - temp_end
            if sil_dur_now < min_silence_samples:
                continue
            current["end"] = temp_end
            if (current["end"] - current["start"]) > min_speech_samples:
                speeches.append(current)
            current = {}
            prev_end = next_start = temp_end = 0
            triggered = False
            possible_ends = []
            continue

    if current and (audio_len_samples - current["start"]) > min_speech_samples:
        current["end"] = audio_len_samples
        speeches.append(current)

    for i, speech in enumerate(speeches):
        if i == 0:
            speech["start"] = int(max(0, speech["start"] - speech_pad_samples))
        if i != len(speeches) - 1:
            silence_duration = speeches[i + 1]["start"] - speech["end"]
            if silence_duration < 2 * speech_pad_samples:
                speech["end"] += int(silence_duration // 2)
                speeches[i + 1]["start"] = int(
                    max(0, speeches[i + 1]["start"] - silence_duration // 2)
                )
            else:
                speech["end"] = int(min(audio_len_samples, speech["end"] + speech_pad_samples))
                speeches[i + 1]["start"] = int(
                    max(0, speeches[i + 1]["start"] - speech_pad_samples)
                )
        else:
            speech["end"] = int(min(audio_len_samples, speech["end"] + speech_pad_samples))

    return speeches


def _segment_frames(probs: List[float], start: int, end: int, window: int) -> List[float]:
    """取段 [start, end)（采样点）覆盖的逐帧概率。"""
    i0 = start // window
    i1 = max(i0 + 1, -(-end // window))
    return probs[i0:i1]


def _segment_confidence(probs: List[float], start: int, end: int, window: int) -> float:
    """段内**平均**语音概率（adapter 自定义指标，上游不提供）。

    语义澄清（2026-12-13 真实素材验证暴露）：`confidence` 是段内逐帧概率的
    均值，**不是**与 `threshold` 同口径的判定值——`threshold` 是逐帧触发门限
    （滞回：开启需 >= threshold，结束需连续 < neg_threshold），段内允许存在
    低于 threshold 的帧（静音间隙、speech_pad_ms 补边、滞回区间），因此
    `confidence < threshold` 是正常现象，**不代表该段应被丢弃**。
    需要与 threshold 可比的量请用同段的 `peak_probability`（段内最大概率，
    恒 >= threshold，因为段必由一帧 >= threshold 触发）。
    """
    frames = _segment_frames(probs, start, end, window)
    if not frames:
        return 0.0
    return round(float(np.mean(frames)), 4)


def _segment_peak_probability(probs: List[float], start: int, end: int, window: int) -> float:
    """段内**最大**逐帧概率（与 threshold 同口径可比；段由 >= threshold 的帧触发）。"""
    frames = _segment_frames(probs, start, end, window)
    if not frames:
        return 0.0
    return round(float(np.max(frames)), 4)


# ── 文本产物 ───────────────────────────────────────────────────────────────
def _to_rttm(segments: List[Dict[str, float]], file_id: str) -> str:
    lines = []
    for seg in segments:
        dur = max(0.0, seg["end"] - seg["start"])
        lines.append(
            f"SPEAKER {file_id} 1 {seg['start']:.3f} {dur:.3f} <NA> <NA> speech <NA> <NA>"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def _srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _to_srt(segments: List[Dict[str, float]]) -> str:
    blocks = []
    for idx, seg in enumerate(segments, start=1):
        blocks.append(
            f"{idx}\n{_srt_time(seg['start'])} --> {_srt_time(seg['end'])}\nspeech\n"
        )
    return "\n".join(blocks)


# ── FastAPI ────────────────────────────────────────────────────────────────
app = FastAPI(title=MODULE_NAME, version=MODULE_VERSION)


@app.on_event("startup")
async def _startup() -> None:
    log.info("加载模型 (backend=%s, device=%s) ...", EP_BACKEND, EP_DEVICE)
    _load_model()
    if _session is None:
        log.error("模型未就绪：%s", _load_error)


@app.get("/health")
async def health():
    if _session is None:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "error": _load_error or "模型未加载"},
        )
    return {
        "status": "ok",
        "model_id": _active_model_id or EP_MODEL_ID,
        "model_file": _model_path.name if _model_path else None,
        "supported_sample_rates": _supported_rates,
    }


@app.get("/info")
async def info():
    return {
        "module_id": EP_MODULE_ID,
        "name": MODULE_NAME,
        "version": MODULE_VERSION,
        "model_id": _active_model_id or EP_MODEL_ID,
        "device": EP_DEVICE,
        "backend": EP_BACKEND,
        "model_file": _model_path.name if _model_path else None,
        "supported_sample_rates": _supported_rates,
        "capabilities": [
            {
                "name": CAPABILITY,
                "input_type": "audio",
                "output_type": "json",
                "params": PARAM_SCHEMA,
            }
        ],
    }


@app.post("/predict/{capability}")
async def predict(
    capability: str,
    request: Request,
    file: Optional[UploadFile] = File(None),
    input_path_form: Optional[str] = Form(None, alias="input_path"),
    params_form: Optional[str] = Form(None, alias="params"),
):
    if capability != CAPABILITY:
        return _error(404, "INVALID_CAPABILITY", f"未知能力: {capability}")

    tmp_input: Optional[Path] = None
    try:
        content_type = request.headers.get("content-type", "")
        if "application/json" in content_type:
            try:
                body = await request.json()
            except Exception as exc:  # noqa: BLE001
                return _error(400, "INVALID_INPUT", f"请求体不是合法 JSON: {exc}")
            if not isinstance(body, dict):
                return _error(400, "INVALID_INPUT", "请求体必须是 JSON 对象")
            try:
                params = _parse_params(body.get("params"))
            except InvalidParams as exc:
                return _error(422, "INVALID_PARAMS", str(exc))
            input_path = body.get("input_path")
            if not input_path:
                return _error(
                    400,
                    "INVALID_INPUT",
                    "未提供输入（JSON body 需要 input_path；multipart 需要 file）",
                )
            src_path = Path(str(input_path))
        else:
            try:
                params = _parse_params(params_form)
            except InvalidParams as exc:
                return _error(422, "INVALID_PARAMS", str(exc))
            if file is not None:
                suffix = Path(file.filename or "audio.wav").suffix or ".wav"
                tmp_input = (
                    Path(tempfile.mkdtemp()) / f"upload_{uuid.uuid4().hex[:8]}{suffix}"
                )
                tmp_input.write_bytes(await file.read())
                src_path = tmp_input
            elif input_path_form:
                src_path = Path(input_path_form)
            else:
                return _error(
                    400, "INVALID_INPUT", "请提供 file（multipart）或 input_path"
                )

        if not src_path.is_file():
            return _error(400, "FILE_NOT_FOUND", f"文件不存在: {src_path}")

        # ---- 请求级模型覆盖（params.model）----
        # 缺省 / null / 空串 → 沿用当前会话，不重载；显式 id 必须可服务且权重存在。
        # 只在"解析目录 → 新建并校验 ONNX 会话 → 原子替换全局状态"期间持锁；
        # 推理使用本请求的局部 session 引用，切换不影响在途请求。
        try:
            with _model_lock:
                session, model_id, supported_rates = _select_model(params)
        except InvalidParams as exc:
            return _error(422, "INVALID_PARAMS", f"参数校验失败: {exc}")
        except ModelNotLoaded as exc:
            return _error(503, "MODEL_NOT_LOADED", str(exc))
        if session is None:
            return _error(
                503, "MODEL_NOT_LOADED", "模型未加载", _load_error or "没有可用的模型会话"
            )

        # ---- 参数校验（ADAPTER_API §3：参数错误 → 422）----
        try:
            threshold = _as_float(params, "threshold", 0.5, 0.0, 1.0)
            neg_raw = _as_float(params, "neg_threshold", -1.0, -1.0, 1.0)
            neg_threshold = (
                max(threshold - 0.15, 0.01) if neg_raw < 0 else neg_raw
            )
            min_speech_ms = _as_int(params, "min_speech_duration_ms", 250, 0, 60000)
            min_silence_ms = _as_int(params, "min_silence_duration_ms", 100, 0, 60000)
            speech_pad_ms = _as_int(params, "speech_pad_ms", 30, 0, 5000)
            max_speech_s = _as_float(params, "max_speech_duration_s", 0.0, 0.0, 1e9)
            target_sr = int(_as_choice(params, "sample_rate", "16000", ("8000", "16000")))
            output_format = _as_choice(
                params, "output_format", "json", ("json", "rttm", "srt")
            )
            include_rttm = _as_bool(params, "include_rttm", False)
            include_srt = _as_bool(params, "include_srt", False)
            timeout = _as_float(params, "timeout", 0.0, 0.0, 86400.0)
        except InvalidParams as exc:
            return _error(422, "INVALID_PARAMS", f"参数校验失败: {exc}")

        if target_sr not in supported_rates:
            return _error(
                422,
                "INVALID_PARAMS",
                f"当前权重仅支持采样率 {supported_rates}，请求 {target_sr}",
            )

        # ---- 读取与推理 ----
        try:
            audio, src_sr = _read_audio(src_path)
        except Exception as exc:  # noqa: BLE001
            return _error(400, "INVALID_INPUT", f"无法读取音频文件: {exc}")
        if audio.size == 0:
            return _error(400, "INVALID_INPUT", "音频为空")

        t0 = time.monotonic()
        deadline = t0 + timeout if timeout > 0 else None
        try:
            prepared, used_sr = _prepare_audio(audio, src_sr, target_sr)
            probs = _run_vad(prepared, used_sr, deadline, session)
            raw_segments = _probs_to_segments(
                probs,
                used_sr,
                threshold,
                neg_threshold,
                min_speech_ms,
                max_speech_s,
                min_silence_ms,
                speech_pad_ms,
                len(prepared),
            )
        except InferenceTimeout as exc:
            return _error(504, "TIMEOUT", str(exc), f"timeout={timeout}s")
        except Exception as exc:  # noqa: BLE001
            log.exception("VAD 推理失败")
            return _error(500, "INFERENCE_ERROR", f"VAD 推理失败: {exc}")

        window = 512 if used_sr == 16000 else 256
        duration = len(prepared) / used_sr
        segments = []
        for seg in raw_segments:
            start_s = max(round(seg["start"] / used_sr, 3), 0.0)
            end_s = min(round(seg["end"] / used_sr, 3), round(duration, 3))
            segments.append(
                {
                    "start": start_s,
                    "end": end_s,
                    # 段内平均概率（可低于 threshold，见 _segment_confidence 语义说明）
                    "confidence": _segment_confidence(
                        probs, seg["start"], seg["end"], window
                    ),
                    # 段内最大概率（与 threshold 同口径可比，恒 >= threshold）
                    "peak_probability": _segment_peak_probability(
                        probs, seg["start"], seg["end"], window
                    ),
                }
            )
        elapsed = time.monotonic() - t0

        file_id = src_path.stem or "audio"
        rttm_text = _to_rttm(segments, file_id) if (include_rttm or output_format == "rttm") else None
        srt_text = _to_srt(segments) if (include_srt or output_format == "srt") else None

        result: Dict[str, Any] = {
            "segments": segments,
            "model": model_id or None,
            "duration_seconds": round(duration, 3),
            "source_sample_rate": src_sr,
            "sample_rate": used_sr,
            "threshold": threshold,
            "neg_threshold": round(neg_threshold, 4),
            # 口径声明（避免调用方把 confidence 当成与 threshold 同口径的过滤门限）
            "threshold_semantics": "per_frame_trigger_with_hysteresis",
            "confidence_semantics": "segment_mean_speech_probability",
            "speech_seconds": round(sum(s["end"] - s["start"] for s in segments), 3),
            "speech_ratio": round(
                sum(s["end"] - s["start"] for s in segments) / duration, 4
            )
            if duration > 0
            else 0.0,
        }
        if rttm_text is not None:
            result["rttm"] = rttm_text
        if srt_text is not None:
            result["srt"] = srt_text

        # ---- 模块产物协议（MODULE_SPEC §5）：output_format != json 且有 output_path → 写文件 ----
        output_path = params.get("output_path")
        if output_format in ("rttm", "srt") and output_path:
            text = rttm_text if output_format == "rttm" else srt_text
            out_path = Path(str(output_path))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(text or "", encoding="utf-8")
            return {
                "status": "completed",
                "output_type": "file",
                "result": str(out_path),
                "output_path": str(out_path),
                "metadata": {
                    "format": output_format,
                    "segments": len(segments),
                    "model": model_id or None,
                    "duration_seconds": result["duration_seconds"],
                },
                "elapsed_seconds": round(elapsed, 3),
            }
        if output_format in ("rttm", "srt") and not output_path:
            log.warning(
                "output_format=%s 但未注入 output_path（独立调用），文本随 JSON 返回",
                output_format,
            )

        return {
            "status": "completed",
            "output_type": "json",
            "result": result,
            "output_path": None,
            "elapsed_seconds": round(elapsed, 3),
        }
    finally:
        if tmp_input is not None and tmp_input.exists():
            shutil.rmtree(tmp_input.parent, ignore_errors=True)


if __name__ == "__main__":
    log.info("启动 %s，端口 %d", EP_MODULE_ID, EP_PORT)
    uvicorn.run(app, host=EP_HOST, port=EP_PORT, log_level="info")
