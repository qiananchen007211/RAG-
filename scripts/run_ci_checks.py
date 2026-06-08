from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from narrative_safe_rag.generation.generator import STANDARD_FALLBACK_ANSWER
from narrative_safe_rag.main import create_pipeline, process_query


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_check(title: str, check_func) -> None:
    print(f"[STEP] {title}", flush=True)
    check_func()


def main() -> None:
    rag_agent = create_pipeline()
    try:
        def check_intermediate_state_answer() -> None:
            result = process_query("李宏伟被谁打了？情况怎么样？", 41, rag_agent)
            answer = result.answer
            assert_true("无记录" not in answer, "中间状态问题仍返回无记录")
            assert_true(
                ("高启盛" in answer) or ("冻鱼" in answer) or ("李宏伟被高启盛打" in answer),
                "中间状态描述未命中关键情节",
            )

        def check_ood_fallback() -> None:
            result = process_query("《红楼梦》里林黛玉是怎么死的？", 20, rag_agent)
            assert_true(result.answer.strip() == STANDARD_FALLBACK_ANSWER, "域外问题未正确兜底")
            assert_true(len(result.retrieved_chunks) == 0, "域外问题仍召回上下文")

        def check_basic_answer_exists() -> None:
            result = process_query("高启强是谁？", 5, rag_agent)
            assert_true(bool(result.answer.strip()), "主流程未返回回答")

        run_check("Intermediate State Answer", check_intermediate_state_answer)
        run_check("OOD Fallback", check_ood_fallback)
        run_check("Basic Answer Exists", check_basic_answer_exists)
        print("CI_CHECKS=PASS", flush=True)
    finally:
        rag_agent.close()


if __name__ == "__main__":
    main()
