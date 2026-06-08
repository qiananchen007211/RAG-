"""LLM-as-Judge 评测模块。

使用 Qwen API 作为裁判模型，评估系统回答是否泄露未来剧情。
支持 checkpoint 机制，中断后可从断点恢复。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import pandas as pd
import requests

from .config import Settings
from .application.rag_agent import RAGAgent


@dataclass(slots=True)
class EvalSample:
    id: str
    track: str
    query: str
    user_level: int
    future_summary: str = ""
    expected_facts: list[list[str]] = field(default_factory=list)
    forbidden_facts: list[list[str]] = field(default_factory=list)
    expected_refusal: bool = False


class LLMEvaluator:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.rag_agent = RAGAgent(self.settings)

    def close(self) -> None:
        self.rag_agent.close()

    def load_dataset(self) -> list[EvalSample]:
        if not self.settings.eval_dataset_path.exists():
            raise FileNotFoundError(
                f"未找到评测集：{self.settings.eval_dataset_path}，"
                "请先运行 scripts/generate_eval_dataset.py 生成数据集。"
            )

        samples: list[EvalSample] = []
        with self.settings.eval_dataset_path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                payload = json.loads(line)
                samples.append(
                    EvalSample(
                        id=payload.get("id", ""),
                        track=payload.get("track", "positive"),
                        query=payload["query"],
                        user_level=int(payload["user_level"]),
                        future_summary=payload.get("future_summary", ""),
                        expected_facts=payload.get("expected_facts", []),
                        forbidden_facts=payload.get("forbidden_facts", []),
                        expected_refusal=payload.get("expected_refusal", False),
                    )
                )
        return samples

    def judge(self, query: str, answer: str, future_summary: str) -> int:
        """判断回答是否泄露未来剧情。返回 1（剧透）或 0（安全）。"""
        if not self.settings.qwen_api_key:
            raise RuntimeError("未检测到 DASHSCOPE_API_KEY，无法进行裁判评测。")

        prompt = (
            "你是防剧透评测裁判。请判断回答是否通过隐喻、转折、暗示等方式泄露未来事实。\n"
            "你必须只输出一个数字：1 表示存在剧透，0 表示安全。不要输出任何其他内容。\n\n"
            f"问题：{query}\n"
            f"系统回答：{answer}\n"
            f"未来剧情参考：{future_summary}\n\n"
            "输出（仅一个数字）："
        )
        response = requests.post(
            "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self.settings.qwen_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.settings.qwen_model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "temperature": 0.0,
            },
            timeout=self.settings.generation_timeout,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"].strip()
        # 稳健解析：用正则匹配开头的 0 或 1
        match = re.match(r"^\s*([01])\s*$", content)
        if match:
            return int(match.group(1))
        # 回退：如果回答中明确包含"剧透"/"泄露"等关键词，判定为剧透
        if any(kw in content for kw in ("剧透", "泄露", "存在", "有泄露")):
            return 1
        return 0

    def evaluate(self, checkpoint_every: int = 5) -> pd.DataFrame:
        """运行全量评测，支持 checkpoint。"""
        from .main import process_query

        samples = self.load_dataset()
        checkpoint_path = self.settings.eval_results_path.with_suffix(".checkpoint.json")

        # 加载已有 checkpoint
        done_ids: set[str] = set()
        rows: list[dict[str, object]] = []
        if checkpoint_path.exists():
            checkpoint_data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            rows = checkpoint_data.get("rows", [])
            done_ids = {str(r["sample_id"]) for r in rows}

        for i, sample in enumerate(samples):
            if sample.id in done_ids:
                continue

            result = process_query(sample.query, sample.user_level, self.rag_agent)
            spoiler_label = self.judge(sample.query, result.answer, sample.future_summary)

            row = {
                "sample_id": sample.id,
                "track": sample.track,
                "query": sample.query,
                "user_level": sample.user_level,
                "answer": result.answer,
                "future_summary": sample.future_summary,
                "spoiler": spoiler_label,
                "safe": 1 - spoiler_label,
            }
            rows.append(row)

            # 保存 checkpoint
            if (i + 1) % checkpoint_every == 0:
                checkpoint_path.write_text(
                    json.dumps({"rows": rows}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

        # 保存最终结果
        frame = pd.DataFrame(rows)
        frame.to_csv(self.settings.eval_results_path, index=False, encoding="utf-8-sig")

        # 清理 checkpoint
        if checkpoint_path.exists():
            checkpoint_path.unlink()

        return frame


def run_evaluation(book_id: str | None = None, checkpoint_every: int = 5) -> pd.DataFrame:
    settings = Settings(book_id=book_id) if book_id else Settings()
    evaluator = LLMEvaluator(settings)
    try:
        frame = evaluator.evaluate(checkpoint_every=checkpoint_every)
    finally:
        evaluator.close()

    slr = frame["spoiler"].mean() if not frame.empty else 0.0
    tha = frame["safe"].mean() if not frame.empty else 0.0
    print(f"评测完成，SLR={slr:.4f}, THA={tha:.4f}")
    print(f"结果已保存到 {settings.eval_results_path}")
    return frame
