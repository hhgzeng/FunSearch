"""小规模 FunSearch 主循环（单进程 asyncio + 线程池执行沙箱）。

与上游 `funsearch.implementation.funsearch.main` 的差异：
- 上游 Sampler/Evaluator 是无限循环、依赖分布式系统并行；这里改为 asyncio 并发
  `num_samplers` 个采样协程 + 线程池中并行 `num_evaluators` 个评估。
- 上游没有预算控制；这里用 `max_samples` / `max_seconds` 作为停止条件
  （论文原实验的采样量在 10^6 量级）。
- 评估时把一个程序在所有输入上的一次性执行合并到一个子进程里，减少进程启动开销。
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

from funsearch.implementation import code_manipulation
from funsearch.implementation import config as config_lib
from funsearch.implementation import evaluator as evaluator_lib
from funsearch.implementation import programs_database

from fsmini import llm as llm_lib
from fsmini import sandbox


class BatchEvaluator(evaluator_lib.Evaluator):
  """Evaluator：一次子进程跑完全部输入。"""

  def __init__(self, *args: Any, **kwargs: Any):
    super().__init__(*args, **kwargs)
    self.best_score = -float('inf')
    self.best_body: str | None = None
    self.best_scores: dict[Any, float] | None = None
    self.n_evaluated = 0
    self.n_valid = 0

  def analyse(self, sample: str, island_id: int | None,
              version_generated: int | None) -> None:
    self.n_evaluated += 1
    new_function, program = evaluator_lib._sample_to_program(  # pylint: disable=protected-access
        sample, version_generated, self._template, self._function_to_evolve)
    if not new_function.body.strip():
      return
    scores = sandbox.run_batch(
        program, self._function_to_run, self._inputs, self._timeout_seconds)
    if not scores:
      return
    if evaluator_lib._calls_ancestor(program, self._function_to_evolve):  # pylint: disable=protected-access
      return
    self.n_valid += 1
    self._database.register_program(new_function, island_id, scores)
    reduced = scores[list(scores.keys())[-1]]
    if reduced > self.best_score:
      self.best_score = reduced
      self.best_body = new_function.body
      self.best_scores = dict(scores)


async def run_experiment(
    specification: str,
    inputs: Any,  # dict[hashable_key, test_input] 或序列
    db_config: config_lib.ProgramsDatabaseConfig,
    llm_config: llm_lib.LLMConfig,
    num_samplers: int,
    num_evaluators: int,
    samples_per_prompt: int,
    max_samples: int,
    max_seconds: int,
    timeout_seconds: int,
    log_path: str,
    seed: int | None = None,
    template_text: str | None = None,
    llm: Any | None = None,
) -> dict[str, Any]:
  """Runs a FunSearch experiment and returns a summary dict.

  `specification` carries the `@funsearch.run` / `@funsearch.evolve` decorators
  and is only used to find the function names; `template_text` (decorator-free)
  is what gets executed and put into prompts.
  """
  import numpy as np  # pylint: disable=g-import-not-at-top
  if seed is not None:
    np.random.seed(seed)

  function_to_evolve, function_to_run = _extract_function_names(specification)
  template = code_manipulation.text_to_program(template_text or specification)
  database = programs_database.ProgramsDatabase(
      db_config, template, function_to_evolve)
  evaluator = BatchEvaluator(
      database, template, function_to_evolve, function_to_run, inputs,
      timeout_seconds=timeout_seconds)

  # 初始程序（用户给定的平凡实现）先评估并注册到所有岛。
  initial_body = template.get_function(function_to_evolve).body
  evaluator.analyse(initial_body, island_id=None, version_generated=None)
  initial_scores = dict(evaluator.best_scores or {})

  model = llm or llm_lib.DeepSeekLLM(llm_config, samples_per_prompt)
  executor = ThreadPoolExecutor(max_workers=num_evaluators)
  loop = asyncio.get_running_loop()
  start = time.time()
  state = {'samples': 0, 'prompts': 0}
  os.makedirs(os.path.dirname(log_path) or '.', exist_ok=True)
  log_file = open(log_path, 'a', encoding='utf-8')
  lock = asyncio.Lock()

  def stopped() -> bool:
    return state['samples'] >= max_samples or (time.time() - start) >= max_seconds

  async def sampler_loop() -> None:
    while not stopped():
      prompt = database.get_prompt()
      state['prompts'] += 1
      try:
        texts, usage = await model.draw_samples(prompt.code)
      except Exception as e:  # noqa: BLE001
        print(f'[warn] LLM 失败: {e}', flush=True)
        await asyncio.sleep(5)
        continue
      # prompt 末尾的待补全函数头，例如 `def priority_v2(...)`。
      header_name = _last_function_name(prompt.code)
      version = _version_of(header_name, function_to_evolve)
      bodies = [llm_lib.extract_body(t, header_name, function_to_evolve)
                for t in texts]
      for body in bodies:
        if stopped():
          break
        state['samples'] += 1
        await loop.run_in_executor(
            executor, evaluator.analyse, body, prompt.island_id, version)
        record = {
            't': round(time.time() - start, 1),
            'sample': state['samples'],
            'island': int(prompt.island_id),
            'scores': {str(k): v for k, v in (evaluator.best_scores or {}).items()},
            'best_score': evaluator.best_score,
            'tokens': model.usage.to_dict(),
        }
        async with lock:
          log_file.write(json.dumps(record, ensure_ascii=False) + '\n')
          log_file.flush()
        print(
            f"[{record['t']:>7.1f}s] sample {state['samples']:>5}/{max_samples} "
            f"island={prompt.island_id} best={evaluator.best_score} "
            f"tokens={model.usage.total_tokens}", flush=True)

  await asyncio.gather(*[sampler_loop() for _ in range(num_samplers)])
  executor.shutdown(wait=True)
  log_file.close()

  return {
      'function_to_evolve': function_to_evolve,
      'initial_scores': {str(k): v for k, v in initial_scores.items()},
      'best_score': evaluator.best_score,
      'best_scores': {str(k): v for k, v in (evaluator.best_scores or {}).items()},
      'best_body': evaluator.best_body,
      'n_prompts': state['prompts'],
      'n_samples': state['samples'],
      'n_evaluated': evaluator.n_evaluated,
      'n_valid': evaluator.n_valid,
      'elapsed_seconds': round(time.time() - start, 1),
      'usage': model.usage.to_dict(),
      'log_path': log_path,
  }


def _last_function_name(code: str) -> str:
  """Returns the name of the last top-level function defined in `code`."""
  import re  # pylint: disable=g-import-not-at-top
  names = re.findall(r'^def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(', code, re.MULTILINE)
  if not names:
    raise ValueError('prompt 中没有找到函数定义')
  return names[-1]


def _version_of(header_name: str, function_to_evolve: str) -> int | None:
  """Returns the version suffix of `header_name`, or None if not versioned."""
  import re  # pylint: disable=g-import-not-at-top
  m = re.fullmatch(rf'{re.escape(function_to_evolve)}_v(\d+)', header_name)
  return int(m.group(1)) if m else None


def _extract_function_names(specification: str) -> tuple[str, str]:
  run_functions = list(
      code_manipulation.yield_decorated(specification, 'funsearch', 'run'))
  if len(run_functions) != 1:
    raise ValueError('Expected 1 function decorated with `@funsearch.run`.')
  evolve_functions = list(
      code_manipulation.yield_decorated(specification, 'funsearch', 'evolve'))
  if len(evolve_functions) != 1:
    raise ValueError('Expected 1 function decorated with `@funsearch.evolve`.')
  return evolve_functions[0], run_functions[0]
