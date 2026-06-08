"""LLM 统一推理接口。"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import requests

from ..diagnostics import debug_log as _debug


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def resolve_model_path(model_name: str) -> tuple[str, bool]:
    """解析模型路径，优先使用本地模型。"""
    local_path = _project_root() / "artifacts" / "models" / model_name.split("/")[-1]
    if local_path.exists():
        return str(local_path), True
    return model_name, False


def load_sentence_transformer(model_name: str):
    """加载 SentenceTransformer 嵌入模型。"""
    from sentence_transformers import SentenceTransformer
    from transformers import logging as hf_logging

    model_path, is_local = resolve_model_path(model_name)
    source = "本地" if is_local else "HF"
    hf_logging.set_verbosity_error()
    warnings.filterwarnings("ignore", message=".*XLMRobertaTokenizerFast tokenizer.*")
    _debug(f"[debug] 正在从{source}加载嵌入模型: {model_path}...")
    return SentenceTransformer(model_path, local_files_only=is_local)


def load_reranker(model_name: str):
    """加载 FlagReranker 重排模型。"""
    from FlagEmbedding import FlagReranker
    import torch
    from transformers import logging as hf_logging

    model_path, is_local = resolve_model_path(model_name)
    source = "本地" if is_local else "HF"
    hf_logging.set_verbosity_error()
    warnings.filterwarnings("ignore", message=".*XLMRobertaTokenizerFast tokenizer.*")
    _debug(f"[debug] 正在从{source}加载重排模型: {model_path}...")
    return FlagReranker(model_path, use_fp16=torch.cuda.is_available())


def _get_optional_proxies() -> dict[str, str] | None:
    """获取可选的代理配置。"""
    proxy = os.getenv("DASHSCOPE_PROXY") or os.getenv("HTTPS_PROXY") or os.getenv("HTTP_PROXY")
    if not proxy:
        return None
    return {"http": proxy, "https": proxy}


class LLMService:
    """统一 LLM 调用服务。"""

    def __init__(self, settings: Any) -> None:
        self.settings = settings

    def call_ollama(self, prompt: str, timeout: int | None = None) -> str | None:
        """调用 Ollama 本地模型。"""
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
        payload = {
            "model": self.settings.ollama_model,
            "stream": False,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0.1},
        }
        try:
            resp = requests.post(
                url,
                json=payload,
                timeout=timeout or self.settings.generation_timeout,
            )
            resp.raise_for_status()
            return resp.json()["message"]["content"]
        except Exception as exc:
            _debug(f"[debug] Ollama call failed: {exc}")
            return None

    def call_qwen(self, prompt: str, timeout: int | None = None) -> str | None:
        """调用 DashScope Qwen 远程模型。"""
        if not self.settings.qwen_api_key:
            return None
        url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.settings.qwen_api_key}",
        }
        payload = {
            "model": self.settings.qwen_model,
            "input": {"messages": [{"role": "user", "content": prompt}]},
            "parameters": {"result_format": "message"},
        }
        try:
            resp = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=timeout or self.settings.generation_timeout,
                verify=False,
                proxies=_get_optional_proxies(),
            )
            resp.raise_for_status()
            return resp.json()["output"]["choices"][0]["message"]["content"]
        except Exception as exc:
            _debug(f"[debug] Qwen call failed: {exc}")
            return None

    def call(self, prompt: str, timeout: int | None = None) -> str | None:
        """优先调用本地 Ollama，失败时按配置降级到 Qwen。"""
        result = self.call_ollama(prompt, timeout)
        if result:
            return result
        return self.call_qwen(prompt, timeout)
