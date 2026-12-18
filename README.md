# Silero VAD 语音活动检测模块

基于 [snakers4/silero-vad](https://github.com/snakers4/silero-vad) 的语音活动检测（VAD）模块：
输入音频，输出语音时间段 JSON（`start` / `end` 秒 + `confidence`），可选 RTTM / SRT 文本。

> 状态：**已实测跑通**（2026-12-13，本机 CPU）。权重已下载（GitHub raw v6.3，
> 2,204,103 B），adapter 手动启动后 `/health` ready、`/predict/vad` 端到端真实推理通过。

## 功能

- 纯 CPU 推理（ONNX Runtime），权重约 2.1 MiB，不占显存
- 支持 8 kHz / 16 kHz 推理；其它采样率自动重采样（16000 的整数倍直接抽取）
- 后处理参数与上游 `get_speech_timestamps` 对齐（阈值 / 静音 / 填充 / 最大段长）
- 可选 RTTM、SRT 文本产物（MODULE_SPEC §5 产物协议）

## 接口

| 端点 | 方法 | 说明 |
|------|------|------|
| `/health` | GET | 健康检查（模型未就绪返回 503） |
| `/info` | GET | 模块信息（含支持的采样率） |
| `/predict/vad` | POST | 语音活动检测 |

### POST /predict/vad

输入（两种）：

1. **JSON body** — `{"input_path": "D:/path/audio.wav", "params": {...}}`
2. **multipart** — `file=@audio.wav` + `params={"threshold": 0.5}`（或表单字段 `input_path`）

参数：

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `threshold` | float | 0.5 | 语音判定阈值（概率 ≥ 该值视为语音） |
| `neg_threshold` | float | -1.0 | 退出阈值（滞回）；< 0 表示按 `threshold - 0.15` 推导（下限 0.01） |
| `min_speech_duration_ms` | int | 250 | 短于该时长的语音段丢弃 |
| `min_silence_duration_ms` | int | 100 | 语音段结束前需持续静音的时长 |
| `speech_pad_ms` | int | 30 | 每段两侧填充时长 |
| `max_speech_duration_s` | float | 0.0 | 单段最长时长（秒）；0 = 不限 |
| `sample_rate` | select | 16000 | 推理采样率（`8000` / `16000`） |
| `output_format` | select | json | `json` / `rttm` / `srt`；非 json 时按产物协议写 `params.output_path` |
| `include_rttm` | bool | false | JSON 结果内附带 RTTM 文本 |
| `include_srt` | bool | false | JSON 结果内附带 SRT 文本 |
| `timeout` | float | 0.0 | 推理超时秒数（0 = 不限；超时返回 504 `TIMEOUT`） |

成功响应（JSON）：

```json
{
  "status": "completed",
  "output_type": "json",
  "result": {
    "segments": [{"start": 0.32, "end": 2.11, "confidence": 0.8731}],
    "duration_seconds": 12.5,
    "source_sample_rate": 48000,
    "sample_rate": 16000,
    "threshold": 0.5,
    "neg_threshold": 0.35,
    "speech_seconds": 5.4,
    "speech_ratio": 0.432
  },
  "output_path": null,
  "elapsed_seconds": 0.42
}
```

文件产物模式（`output_format=rttm|srt` 且执行器注入了 `output_path`）：

```json
{
  "status": "completed",
  "output_type": "file",
  "result": "D:/workspace/task-1/vad_1_output.rttm",
  "output_path": "D:/workspace/task-1/vad_1_output.rttm",
  "elapsed_seconds": 0.42
}
```

错误码遵循 ADAPTER_API §3：`INVALID_CAPABILITY`(404) / `INVALID_PARAMS`(422) /
`INVALID_INPUT`(400) / `FILE_NOT_FOUND`(400) / `MODEL_NOT_LOADED`(503) /
`INFERENCE_ERROR`(500) / `TIMEOUT`(504)。

> `confidence` 是 **adapter 自定义指标**（段内帧概率均值），上游不提供逐段置信度。

## 权重获取（已核实，2026-12-13）

- 上游最新 release **v6.3 没有 release 资产**（GitHub API `assets: []`），
  权重只存在于仓库 `src/silero_vad/data/` 与 PyPI 包 `silero-vad` 内。
- 官方 HuggingFace **不存在** `snakers4/silero-vad` 仓库（HF API 返回 401），
  因此本模块主源用 `source = "url"` 直链，**未声明 mirrors**（ModelScope 镜像未核实）。

| 变体 id | 文件 | 字节数（GitHub contents API） | target_dir |
|---------|------|------------------------------|------------|
| `v6.3`（默认） | `silero_vad.onnx`（8k/16k，opset 16） | 2,204,103 | `silero-vad-v6.3` |
| `v6.3-16k-op15` | `silero_vad_16k_op15.onnx`（仅 16k，无 If 节点） | 1,250,932 | `silero-vad-v6.3-16k-op15` |

URL 固定到 tag `v6.3`（两条直链均已 HEAD 核验返回 200）。手动获取：

```powershell
# 直接下载到平台模型目录（目录名 = target_dir）
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/snakers4/silero-vad/v6.3/src/silero_vad/data/silero_vad.onnx" `
  -OutFile "models/silero-vad-v6.3/silero_vad.onnx"
```

> 备选：`pip install silero-vad[onnx-cpu]` 的包内自带同名权重（`silero_vad/data/`），
> 但该包硬依赖 `torch>=1.12`，本模块**不采用**（保持最轻依赖）。

## 手动启动（MODULE_SPEC §9）

```powershell
$env:EP_ROOT = "F:\EntryPoint"
$env:EP_MODULE_DIR = "F:\EntryPoint\modules\silero-vad"
$env:EP_MODEL_DIR = "F:\EntryPoint\models\silero-vad-v6.3"
$env:EP_PORT = "18090"
$env:EP_DEVICE = "cpu"
$env:EP_BACKEND = "cpu"
python adapter.py
```

```bash
# 健康检查 / 信息 / 调用
curl http://127.0.0.1:18090/health
curl http://127.0.0.1:18090/info
curl -X POST http://127.0.0.1:18090/predict/vad -F "file=@test.wav" -F 'params={"threshold":0.5}'
curl -X POST http://127.0.0.1:18090/predict/vad -H "Content-Type: application/json" `
  -d '{"input_path":"D:/tmp/test.wav","params":{"output_format":"rttm"}}'
```

## 已知限制

- 音频读取走 `soundfile`/libsndfile：wav / flac / ogg 开箱可用；**mp3 需 libsndfile ≥ 1.1**，
  m4a 等格式不支持（返回 400 `INVALID_INPUT`）。
- 单进程同步服务，`max_concurrent` 未声明（缺省 1 = 串行）。
- 长音频：逐 512 样本窗口推理，耗时与时长线性相关；超时由调用方 per-node 控制，
  本模块另提供 `params.timeout`（超时返回 504）。
- 客户端断开（ADAPTER_API §4.3）：平台断开连接后推理无法中断，会自然收尾；
  adapter 不在断开后回写响应，临时上传文件在 `finally` 中清理。
- 支持 `params.model` 请求级变体覆盖（ADAPTER_API §1.3 可选行为）：
  `v6.3` / `v6.3-16k-op15`，按变体缓存 ONNX 会话；未知 id 返回 422
  `INVALID_PARAMS`，缺权重返回 503 `MODEL_NOT_LOADED`。不带 `model` 时走
  active 变体（variant API + 重启模块）。
- 不支持异步模式（§4.2）：VAD 吞吐高，长音频同步即可；进度经 `[EP-PROGRESS]` 行上报。

## 未核实项（TODO）

- **已实测（2026-12-13）**：17.64 s / 16 kHz 语音 → 2 段（0.0–10.846 s、11.106–17.64 s，
  confidence 0.951 / 0.959），推理耗时 0.031 s；adapter 进程工作集 ≈97 MB
  （`ram_estimate_mb` 已回填为 128）。未测：8 kHz 分支、RTTM / SRT 产物、超长音频。
- `sha256` / `sha256s` 未声明：GitHub contents API 只给 git blob sha，
  文件内容 sha256 需下载后计算。
- 上游「单 chunk < 1 ms」为上游 README 说法，本模块未实测。
- ModelScope **无 v6.3 权重**（2026-12-13 核实：候选仓 `pengzhendong/silero-vad` 仅 v4/v5、
  `onnx-community/silero-vad` 的 `onnx/model.onnx` = 2,243,022 B、`manyeyes/silero-vad-v6-onnx`
  = 2,327,524 B，均非 v6.3 的 2,204,103 B / 1,250,932 B）→ **保留 GitHub raw 直链**，故无 `[[models.mirrors]]`。

## 需要平台侧支持的事项

- **扩 category 枚举**：MODULE_SPEC §2.1 的枚举为
  `asr / tts / denoise / ocr / image / translate / video / face / custom`，**没有 vad**。
  本模块按要求未擅自扩枚举，暂取最接近的 `custom`。
  诉求：新增 `vad`（语音活动检测）类目；届时把本模块 `category` 改为 `vad`。
  （注：ep-core `ModuleCategory` 有 `Other(String)` 兜底，未知值不会导致清单加载失败，
  但规范词表与前端展示需要正式扩展。）

## 许可证

- 上游代码与权重：**MIT**（`snakers4/silero-vad` LICENSE，Copyright (c) 2020-present Silero Team）。
  本目录 `LICENSE` 为上游 MIT 原文，与 `module.toml [module].license = "MIT"` 对齐。
- 本适配层代码（`adapter.py` 等）为 EntryPoint 编写，未单独声明许可证。
