from __future__ import annotations


DEFAULT_TASK_PROMPT = """这是一个头部 CE 增强图像标注任务。请识别待处理图像中强化的血管区域，并参考提供的标注示例。

要求：
1. 只关注强化血管或高度疑似血管的区域，不要把骨质、皮肤边缘、文字、窗宽窗位伪影作为血管。
2. 输出用于人工复核的候选区域，不要做临床诊断。
3. 坐标必须对应待处理图像，优先使用像素坐标。如果无法精确定位，用尽量贴近的 bbox_2d。
4. 如果没有把握，confidence 降低并在 needs_human_review 中标记 true。
5. 只输出 JSON，不要输出 Markdown、解释文字或代码块。

JSON 格式：
{
  "vessel_regions": [
    {
      "label": "enhancing_vessel",
      "confidence": 0.0,
      "bbox_2d": [x1, y1, x2, y2],
      "points_2d": [[x, y]],
      "description": "简短描述位置",
      "attention_reason": "为什么需要人工关注"
    }
  ],
  "global_notes": "整体备注",
  "needs_human_review": true
}
"""


def build_prompt(custom_prompt: str | None = None) -> str:
    if not custom_prompt:
        return DEFAULT_TASK_PROMPT
    return f"{DEFAULT_TASK_PROMPT}\n\n补充要求：\n{custom_prompt.strip()}\n"
