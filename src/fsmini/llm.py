"""OpenAI 兼容（DeepSeek）LLM 采样器。

FunSearch 原始实现使用 Codey（PaLM2 代码模型）的 *代码续写* 接口。
这里使用 OpenAI 兼容的 Chat Completions 接口（DeepSeek 文档：
base_url=https://api.deepseek.com，model=deepseek-flash / deepseek-v4-pro），
并把上游 prompt（以“待补全函数头”结尾的完整程序）作为 user 消息，
要求模型只输出该函数的完整代码，再从回复中抽取函数体。

注意（来自 DeepSeek 官方文档）：
- thinking 模式默认开启，且 thinking 模式下 temperature 不生效；
  因此默认关闭 thinking（{"thinking": {"type": "disabled"}}），以保留采样温度。
- deepseek-flash 在非 thinking 模式下 top_p 固定为 1.0（传值会被忽略）。
- FIM 补全（Beta，仅非 thinking 模式，max_tokens 4K）需要 base_url=https://api.deepseek.com/beta，
  本实现默认走更稳妥的 chat 模式，mode="fim" 时改用 FIM 续写。
"""
from __future__ import annotations

import asyncio
import dataclasses
import os
import pathlib
import re
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI

# 项目根目录下的 .env 会被自动加载；其中三项 AI 参数（DEEPSEEK_API_KEY /
# DEEPSEEK_MODEL / DEEPSEEK_BASE_URL）优先级高于 experiments/*.json 里的 llm 配置。
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / '.env')

SYSTEM_PROMPT = (
    'You are an expert Python programmer working on a program-search task.\n'
    'You will be given a Python program in which the LAST function has a header '
    'but an empty body. Your job is to write a better implementation of that '
    'function, so that the whole program achieves a higher score.\n'
    'Rules:\n'
    '1. Output ONLY the complete Python code of that last function '
    '(the `def ...` line plus its body).\n'
    '2. No explanations, no comments outside the function, no markdown fences.\n'
    '3. The function must be self-contained and must not call any other '
    'versioned function of the same name.\n'
    '4. It must return the documented type and must not raise exceptions.'
)


@dataclasses.dataclass
class LLMConfig:
  base_url: str = 'https://api.deepseek.com'
  model: str = 'deepseek-flash'
  api_key_env: str = 'DEEPSEEK_API_KEY'
  api_key: str | None = None  # 留空则从 .env / 环境变量读取
  mode: str = 'chat'  # chat | fim
  temperature: float = 1.0
  max_tokens: int = 1024
  thinking: str = 'disabled'  # enabled | disabled
  max_retries: int = 3
  timeout_seconds: float = 180.0

  def with_env_overrides(self) -> 'LLMConfig':
    """Returns a copy where .env / 环境变量中的三项 AI 参数覆盖 JSON 配置。

    DEEPSEEK_BASE_URL、DEEPSEEK_MODEL、DEEPSEEK_API_KEY（变量名由
    `api_key_env` 指定）若已设置且非空，则覆盖 `base_url` / `model` / `api_key`。
    """
    return dataclasses.replace(
        self,
        base_url=os.environ.get('DEEPSEEK_BASE_URL') or self.base_url,
        model=os.environ.get('DEEPSEEK_MODEL') or self.model,
        api_key=os.environ.get(self.api_key_env) or self.api_key,
    )


@dataclasses.dataclass
class Usage:
  requests: int = 0
  prompt_tokens: int = 0
  completion_tokens: int = 0
  cache_hit_tokens: int = 0

  def add(self, other: 'Usage') -> None:
    self.requests += other.requests
    self.prompt_tokens += other.prompt_tokens
    self.completion_tokens += other.completion_tokens
    self.cache_hit_tokens += other.cache_hit_tokens

  @property
  def total_tokens(self) -> int:
    return self.prompt_tokens + self.completion_tokens

  def to_dict(self) -> dict[str, int]:
    return {
        'requests': self.requests,
        'prompt_tokens': self.prompt_tokens,
        'completion_tokens': self.completion_tokens,
        'cache_hit_tokens': self.cache_hit_tokens,
        'total_tokens': self.total_tokens,
    }


def _strip_fences(text: str) -> str:
  """Removes markdown code fences if the model added them."""
  fence = re.search(r'```(?:python)?\s*\n(.*?)(?:```|\Z)', text, re.DOTALL)
  return fence.group(1) if fence else text


def extract_body(text: str, function_name: str,
                 function_to_evolve: str | None = None) -> str:
  """Returns the body of `function_name` found in an LLM reply.

  优先匹配 prompt 末尾的函数名（如 `priority_v2`）；匹配不到时，只要回复里的
  函数名是同一族（`priority` 或 `priority_v<任意数字>`）也接受——模型经常
  写成 `priority` 或版本号不一致，之前这类回复会被整段当函数体而白白浪费一次采样。
  都不匹配时退回“把整段回复当函数体”（上游 `_trim_function_body` 会修复截断代码）。
  """
  import ast  # pylint: disable=g-import-not-at-top

  from funsearch.implementation import evaluator  # pylint: disable=g-import-not-at-top

  text = _strip_fences(text)
  lines = text.splitlines()

  candidates = [function_name]
  if function_to_evolve and function_to_evolve != function_name:
    candidates.append(function_to_evolve)
    candidates.append(rf'{function_to_evolve}_v\d+')

  header_idx, header_name = None, None
  for pattern in candidates:
    for i, line in enumerate(lines):
      m = re.match(rf'\s*def\s+({pattern})\s*\(', line)
      if m:
        header_idx, header_name = i, m.group(1)
        break
    if header_idx is not None:
      break
  if header_idx is None:
    return evaluator._trim_function_body(text)  # pylint: disable=protected-access

  snippet = '\n'.join(lines[header_idx:])
  try:
    tree = ast.parse(snippet)
    node = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == header_name)
    body_lines = snippet.splitlines()[node.body[0].lineno - 1:node.end_lineno]
    return '\n'.join(body_lines) + '\n\n'
  except (SyntaxError, StopIteration):
    after_header = '\n'.join(lines[header_idx + 1:])
    return evaluator._trim_function_body(after_header)  # pylint: disable=protected-access


class DeepSeekLLM:
  """Draws program continuations from an OpenAI-compatible endpoint."""

  def __init__(self, config: LLMConfig, samples_per_prompt: int):
    config = config.with_env_overrides()
    self._config = config
    self._samples_per_prompt = samples_per_prompt
    api_key = config.api_key or ''
    if not api_key:
      raise ValueError(
          f'未找到 API Key：请在项目根目录 .env 中填写 {config.api_key_env}，'
          f'或设置同名环境变量 / 配置文件 llm.api_key。')
    base_url = config.base_url
    if config.mode == 'fim' and not base_url.endswith('/beta'):
      base_url = base_url.rstrip('/') + '/beta'
    self._client = AsyncOpenAI(api_key=api_key, base_url=base_url,
                               timeout=config.timeout_seconds)
    self.usage = Usage()

  async def _one_request(self, prompt: str) -> tuple[str, Usage]:
    cfg = self._config
    extra_body: dict[str, Any] = {}
    if cfg.thinking in ('enabled', 'disabled'):
      extra_body['thinking'] = {'type': cfg.thinking}

    last_error: Exception | None = None
    for attempt in range(cfg.max_retries):
      try:
        if cfg.mode == 'fim':
          response = await self._client.completions.create(
              model=cfg.model,
              prompt=prompt,
              max_tokens=min(cfg.max_tokens, 4096),
              temperature=cfg.temperature,
          )
          text = response.choices[0].text
        else:
          response = await self._client.chat.completions.create(
              model=cfg.model,
              messages=[
                  {'role': 'system', 'content': SYSTEM_PROMPT},
                  {'role': 'user', 'content': prompt},
              ],
              max_tokens=cfg.max_tokens,
              temperature=cfg.temperature,
              extra_body=extra_body,
          )
          text = response.choices[0].message.content or ''
        usage = response.usage
        return text, Usage(
            requests=1,
            prompt_tokens=getattr(usage, 'prompt_tokens', 0) or 0,
            completion_tokens=getattr(usage, 'completion_tokens', 0) or 0,
            cache_hit_tokens=getattr(usage, 'prompt_cache_hit_tokens', 0) or 0,
        )
      except Exception as e:  # noqa: BLE001 - 网络/限流错误统一重试
        last_error = e
        await asyncio.sleep(2 ** attempt * 2)
    raise RuntimeError(f'LLM 请求失败（重试 {cfg.max_retries} 次）: {last_error}')

  async def draw_samples(self, prompt: str) -> tuple[list[str], Usage]:
    """Returns `samples_per_prompt` continuations and the token usage."""
    results = await asyncio.gather(
        *[self._one_request(prompt) for _ in range(self._samples_per_prompt)])
    texts = [r[0] for r in results]
    usage = Usage()
    for _, u in results:
      usage.add(u)
    self.usage.add(usage)
    return texts, usage


class MockLLM:
  """不调用任何 API 的假 LLM，用于离线验证整条流程（`--mock`）。

  返回的“样本”是把 prompt 中 v0 的函数体做随机增删改得到的，
  因此能真实走通 抽取函数体 -> 沙箱评估 -> 数据库注册 的全链路。
  """

  def __init__(self, samples_per_prompt: int, seed: int = 0):
    self._samples_per_prompt = samples_per_prompt
    self._rng = __import__('random').Random(seed)
    self.usage = Usage()

  async def draw_samples(self, prompt: str) -> tuple[list[str], Usage]:
    import re  # pylint: disable=g-import-not-at-top
    name = re.findall(r'^def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(', prompt, re.MULTILINE)[-1]
    header = re.search(rf'^def\s+{re.escape(name)}\s*\(.*$', prompt, re.MULTILINE).group(0) # type: ignore
    bodies = re.findall(r'^def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(.*?\n(?:  .*\n|\n)*', prompt,
                        re.MULTILINE)
    base = bodies[0] if bodies else header + '\n  return 0.0\n'
    out = []
    for _ in range(self._samples_per_prompt):
      lines = base.splitlines()[1:]
      k = self._rng.randint(0, min(3, len(lines)))
      for _ in range(k):
        if lines and self._rng.random() < 0.5:
          lines.pop(self._rng.randrange(len(lines)))
        else:
          lines.insert(self._rng.randrange(len(lines) + 1), '  score = 0.0')
      out.append(header + '\n' + '\n'.join(lines) + '\n')
    usage = Usage(requests=self._samples_per_prompt,
                  prompt_tokens=len(prompt) // 4,
                  completion_tokens=60 * self._samples_per_prompt)
    self.usage.add(usage)
    return out, usage
