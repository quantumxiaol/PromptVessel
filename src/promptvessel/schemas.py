from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AnnotatePathsRequest(BaseModel):
    image_path: str = Field(..., description="待处理 CE 图像路径")
    example_original_path: str | None = Field(None, description="in-context 示例原图路径")
    example_marked_path: str | None = Field(None, description="in-context 示例标记图路径")
    prompt: str | None = Field(None, description="追加任务要求")
    output_dir: str | None = Field(None, description="覆盖默认输出目录")
    case_id: str | None = Field(None, description="病例或序列 ID")
    slice_index: int | None = Field(None, description="切片序号")
    save_overlay: bool = True
    max_new_tokens: int | None = None


class AnnotationResponse(BaseModel):
    image_path: str
    json_path: str | None
    overlay_path: str | None
    model_source: str
    device: str
    elapsed_seconds: float
    raw_text: str
    parsed: dict[str, Any] | None
