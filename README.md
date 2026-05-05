# Prompt Vessel

本地 VLM 辅助标注头部 CE 增强图像。当前流程是：给模型传入一组 in-context 示例图（原图 + 标记图）和一张待处理 CE 切片，让模型输出候选强化血管区域 JSON；本地再把 JSON 坐标渲染成半透明 overlay PNG，方便后续在软件里和原始 CE 图叠加。

这不是诊断系统，只用于把人工复核注意力引导到候选区域。

## Environment

```bash
uv lock --default-index "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
uv sync
```

## 目录

- `scripts/download_model.py`: 从 Hugging Face 或 ModelScope 下载模型快照到 `modelsweights/`
- `scripts/convert_ima_to_png.py`: 把 CTA CE IMA/DICOM 文件夹转换成按空间顺序排列的 PNG 序列
- `scripts/export_ce_stl_to_nifti.py`: 把 CTA CE DICOM 序列和血管 STL 导出为同空间对齐的 CE/mask NIfTI
- `scripts/prepare_prompt_images.py`: 从 DICOM CE 序列和血管 STL 投影生成 in-context reference 图和 target 图
- `scripts/test_gemma_single_slice.py`: 加载本地 Gemma，对 `test_data/` 中一张切片做单张 JSON boxes + overlay 测试
- `scripts/test_qwen_single_slice.py`: 调 Qwen-VL API，对 `test_data/` 中一张切片做同样的 JSON boxes + overlay 测试
- `scripts/test_gemini_single_slice.py`: 调 Gemini API，对 `test_data/` 中一张切片做同样的 JSON boxes + overlay 测试
- `scripts/test_openai_single_slice.py`: 调 OpenAI API，对 `test_data/` 中一张切片做同样的 JSON boxes + overlay 测试
- `infer_vessel_boxes.py`: 调用 OpenAI/vLLM compatible VLM 输出 JSON boxes，并渲染 overlay/mask
- `src/promptvessel/api.py`: FastAPI 服务，提供 `/annotate-paths`
- `scripts/annotate_ce_series.py`: 批量调用服务处理一个目录里的多张切片
- `outputs/annotations/`: 默认输出 JSON 和 overlay

## 配置

复制 `.env.example` 为 `.env` 后按需修改：

```bash
HF_HOME=./modelsweights
PROMPTVESSEL_DOWNLOAD_BACKEND=hf
PROMPTVESSEL_MODEL_ID=google/gemma-4-e4b-it
# PROMPTVESSEL_MODELSCOPE_MODEL_ID=your-org/your-model
PROMPTVESSEL_MODEL_PATH=modelsweights/gemma-4-e4b
PROMPTVESSEL_DEVICE=auto
PROMPTVESSEL_DTYPE=auto
PROMPTVESSEL_MAX_NEW_TOKENS=768
PROMPTVESSEL_OUTPUT_DIR=outputs/annotations
```

`PROMPTVESSEL_DEVICE=auto` 会优先使用 Apple MPS，其次 CUDA，最后 CPU。代码也兼容 `PROMPTVESSEL_DEVIDE`，但推荐保留正确拼写 `PROMPTVESSEL_DEVICE`。

`HF_HOME` 会在代码里归一成项目内绝对路径，然后再让 Hugging Face 客户端读取。注意 `scripts/download_model.py` 仍然会把最终模型文件下载到 `PROMPTVESSEL_MODEL_PATH`，`HF_HOME` 主要控制 Hugging Face 缓存和 token 等位置。

`PROMPTVESSEL_DOWNLOAD_BACKEND` 支持 `hf`/`huggingface` 和 `ms`/`modelscope`。如果使用 ModelScope，把它设为 `ms` 或 `modelscope`，并设置对应的 `PROMPTVESSEL_MODELSCOPE_MODEL_ID`。下载后的最终目录仍然是 `PROMPTVESSEL_MODEL_PATH`。

Mac 上如果遇到 MPS 算子不支持，可以临时用：

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python main.py
```

## 下载模型

默认从 Hugging Face 下载 Gemma 4 E4B 到 `modelsweights/gemma-4-e4b`：

```bash
uv run python scripts/download_model.py
```

从 ModelScope 下载到同一个目录：

```bash
uv run python scripts/download_model.py \
  --backend ms \
  --model-id your-org/your-model \
  --local-dir modelsweights/gemma-4-e4b
```

也可以显式指定：

```bash
uv run python scripts/download_model.py \
  --backend hf \
  --model-id google/gemma-4-e4b-it \
  --local-dir modelsweights/gemma-4-e4b
```

如果 Hugging Face 仓库需要授权，先设置：

```bash
export HF_TOKEN=hf_xxx
```

## 启动服务

```bash
uv run python main.py
```

或：

```bash
uv run promptvessel-api
```

检查状态：

```bash
curl http://127.0.0.1:8000/health
```

手动预加载模型：

```bash
curl -X POST http://127.0.0.1:8000/warmup
```

## IMA/DICOM 转 PNG

给定一个 CTA CE IMA/DICOM 文件夹，默认输出到 `datasets/pngs/<输入文件夹名>/`：

```bash
uv run python scripts/convert_ima_to_png.py \
  --dicom-dir datasets/raw/DENG_ZHENG_HUA_05617022/CT_HEAD_PERFUSION_20180311_173712_370000/__0501
```

指定输出路径：

```bash
uv run python scripts/convert_ima_to_png.py \
  --dicom-dir /path/to/IMA_FOLDER \
  --out-dir /path/to/output_pngs
```

脚本会按 DICOM patient z 方向排序，应用 `RescaleSlope/RescaleIntercept`，优先使用 DICOM 自带窗宽窗位；如果没有窗宽窗位，会用灰度百分位兜底。输出目录里会写 `conversion_metadata.json`，记录每张 PNG 对应的原始 DICOM 路径、sorted index、instance number、z 位置和窗宽窗位。

## DICOM/STL 转 NIfTI

导出一对同空间对齐的 NIfTI：

```bash
uv run python scripts/export_ce_stl_to_nifti.py
```

默认读取：

- `datasets/raw/DENG_ZHENG_HUA_05617022/CT_HEAD_PERFUSION_20180311_173712_370000/__0501`
- `datasets/labled/01004/最终的血管图.stl`

默认输出：

- `datasets/nii/01004/ce.nii.gz`
- `datasets/nii/01004/vessel_mask.nii.gz`
- `datasets/nii/01004/nifti_export_metadata.json`

`ce.nii.gz` 保存 rescale 后的 HU 强度，dtype 为 `int16`；`vessel_mask.nii.gz` 是二值 mask，dtype 为 `uint8`，只有 `0/1`。两个文件使用相同 shape、spacing 和 affine。STL mask 会按 DICOM patient 坐标切到每个 CE 切片平面，生成每层血管横截面后填充为二值区域。

指定路径：

```bash
uv run python scripts/export_ce_stl_to_nifti.py \
  --dicom-dir /path/to/ce_ima_folder \
  --stl /path/to/vessel.stl \
  --out-dir /path/to/out_nifti
```

## 从 DICOM/STL 准备 prompt 图

默认读取：

- `datasets/raw/DENG_ZHENG_HUA_05617022/CT_HEAD_PERFUSION_20180311_173712_370000/__0501`
- `datasets/labled/01004/最终的血管图.stl`

生成两张 reference panel、一张带网格的 target、一张不带网格的 target raw：

```bash
uv run python scripts/prepare_prompt_images.py
```

输出：

- `prompt/ref1_panel.png`
- `prompt/ref2_panel.png`
- `prompt/target_grid.png`
- `prompt/target_raw.png`
- `prompt/prompt_image_metadata.json`

如果要手工指定切片，使用 0-based sorted slice index：

```bash
uv run python scripts/prepare_prompt_images.py \
  --ref-indices 111 50 \
  --target-index 92
```

## Gemma/vLLM 输出 coarse boxes

先把模型用 OpenAI-compatible server 暴露出来，例如将 served model name 设成 `gemma4-vessel`。然后运行：

```bash
uv run python infer_vessel_boxes.py \
  --ref1 prompt/ref1_panel.png \
  --ref2 prompt/ref2_panel.png \
  --target-grid prompt/target_grid.png \
  --target-raw prompt/target_raw.png \
  --model gemma4-vessel \
  --out-json work/vessel_candidates.json \
  --out-overlay work/target_overlay.png \
  --out-mask work/target_candidate_mask.png
```

`box_2d` 使用 `[ymin, xmin, ymax, xmax]`，每个值是 0 到 1000 的归一化坐标；脚本会转换为 target raw 的像素坐标并叠加红色半透明热区。

## 本地 Gemma 单张测试

`test_data/` 里放一张待处理 CE PNG。默认脚本会读取：

- `prompt/ref1_panel.png`
- `prompt/ref2_panel.png`
- `prompt/vessel_boxes_prompt.txt`
- `test_data/` 下第一张图片

运行：

```bash
uv run python scripts/test_gemma_single_slice.py
```

指定目标图：

```bash
uv run python scripts/test_gemma_single_slice.py \
  --target test_data/cta_ce_slice_0092.png
```

默认输出和目标图在同一路径下：

- `test_data/cta_ce_slice_0092_processed.json`
- `test_data/cta_ce_slice_0092_processed.png`
- `test_data/cta_ce_slice_0092_processed_mask.png`
- `test_data/cta_ce_slice_0092_processed_report.json`

脚本会加载 `modelsweights/gemma-4-e4b`，把两张 reference panel 和一张临时加黄色网格的 target 图送给 Gemma。Gemma 只输出 JSON boxes；脚本再把 boxes 叠加到原始 target PNG 上。Mac 上可能因为显存或算子支持失败，正式跑建议放到 48G 4090 机器。

控制台和 report 会包含：实际使用的 reference 图片路径/尺寸、target 路径/尺寸、完整 prompt 文本、模型路径、device/dtype、输入/输出 token 数、模型加载/预处理/generate/decode/parse/render/total 用时、进程 RSS，以及 CUDA/MPS 可用时的显存统计。需要把完整 prompt 也打印到控制台时，加 `--print-prompt`。

## Qwen-VL API 单张测试

`.env` 中配置：

```bash
QWEN_API_KEY=sk-...
QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
QWEN_MODEL=qwen-vl-max-latest
```

运行：

```bash
uv run python scripts/test_qwen_single_slice.py
```

指定目标图：

```bash
uv run python scripts/test_qwen_single_slice.py \
  --target test_data/cta_ce_slice_0092.png
```

默认读取：

- `prompt/ref1_panel.png`
- `prompt/ref2_panel.png`
- `prompt/vessel_boxes_prompt.txt`
- `test_data/` 下第一张图片

脚本会把三张输入图转成 base64 data URL，通过 DashScope OpenAI-compatible `/chat/completions` 调 Qwen。目标图会临时加黄色网格后发给模型；输出 boxes 再叠加到原始 target PNG 上。

默认输出和目标图在同一路径下：

- `test_data/cta_ce_slice_0092_processed.json`
- `test_data/cta_ce_slice_0092_processed.png`
- `test_data/cta_ce_slice_0092_processed_mask.png`
- `test_data/cta_ce_slice_0092_processed_report.json`

如果不想覆盖 Gemma 测试结果，可以改后缀：

```bash
uv run python scripts/test_qwen_single_slice.py \
  --output-suffix _qwen_processed
```

## Gemini API 单张测试

`.env` 中配置：

```bash
GEMINI_API_KEY=
GEMINI_BASE_URL=
GEMINI_MODEL=gemini-3.1-pro-preview-thinking
```

如果 `GEMINI_BASE_URL` 留空，脚本默认使用：

```text
https://generativelanguage.googleapis.com/v1beta/openai
```

运行：

```bash
uv run python scripts/test_gemini_single_slice.py
```

默认输出后缀是 `_gemini_processed`，例如：

```text
test_data/cta_ce_slice_0092_gemini_processed.json
test_data/cta_ce_slice_0092_gemini_processed.png
test_data/cta_ce_slice_0092_gemini_processed_mask.png
test_data/cta_ce_slice_0092_gemini_processed_report.json
```

## OpenAI API 单张测试

`.env` 中配置：

```bash
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-5
```

运行：

```bash
uv run python scripts/test_openai_single_slice.py
```

默认输出后缀是 `_openai_processed`，例如：

```text
test_data/cta_ce_slice_0092_openai_processed.json
test_data/cta_ce_slice_0092_openai_processed.png
test_data/cta_ce_slice_0092_openai_processed_mask.png
test_data/cta_ce_slice_0092_openai_processed_report.json
```

Gemini/OpenAI/Qwen 三个 API 测试脚本的输入方式一致：读取两张 reference panel、读取同一个文字 prompt、给目标图临时加黄色网格，把三张图都转成 base64 data URL 发给模型。模型只输出 JSON boxes，本地再生成 overlay/mask/report。

## 单张路径调用

服务和图片在同一台机器时，直接传本地路径：

```bash
curl -X POST http://127.0.0.1:8000/annotate-paths \
  -H 'Content-Type: application/json' \
  -d '{
    "image_path": "/abs/path/to/ce_slice_001.png",
    "example_original_path": "/abs/path/to/example_original.png",
    "example_marked_path": "/abs/path/to/example_marked.png",
    "output_dir": "outputs/annotations",
    "case_id": "case001",
    "slice_index": 1,
    "save_overlay": true
  }'
```

返回里会包含：

- `raw_text`: 模型原始输出
- `parsed`: 解析后的 JSON
- `json_path`: 保存的完整记录
- `overlay_path`: 可叠加到原图上的候选区域 PNG

## 批量处理 399 张切片

```bash
uv run python scripts/annotate_ce_series.py \
  --image-dir inputs/case001_ce \
  --example-original inputs/examples/example_original.png \
  --example-marked inputs/examples/example_marked.png \
  --out-dir outputs/case001 \
  --case-id case001
```

先试跑 5 张：

```bash
uv run python scripts/annotate_ce_series.py \
  --image-dir inputs/case001_ce \
  --example-original inputs/examples/example_original.png \
  --example-marked inputs/examples/example_marked.png \
  --out-dir outputs/case001_smoke \
  --case-id case001 \
  --limit 5
```

当前 `/annotate-paths` 支持 PIL 可打开的图像格式：PNG、JPG、JPEG、BMP、TIFF、WEBP。DICOM/STL 到 PNG prompt 图的准备先通过 `scripts/prepare_prompt_images.py` 完成。

## Gemma 4

|模型版本|实际参数量 (Total)|有效参数量 (Effective)|推荐显存 (4-bit 压缩)|推荐显存 (8-bit / 原生)|
|-|-|-|-|-|
|Gemma 4 E2B|~5.1B|2.3B|~3.5 GB|~8 GB|
|Gemma 4 E4B|~9.6B|4.5B|~6 GB|~12 GB|
|Gemma 4 26B (MoE)|26B|3.8B (Active)|~18 GB|~30 GB|
|Gemma 4 31B|31B|31B|~20 GB|~38 GB|
