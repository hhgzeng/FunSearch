"""预估一次实验的 Token 消耗、费用与耗时（不调用 LLM）。

用法：
  uv run scripts/estimate.py experiments/cap_set_small.json
  uv run scripts/estimate.py experiments/cap_set_small.json --measure
`--measure` 会真实调用 LLM 若干次以测量单请求延迟与输出长度（需要 API Key）。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, ROOT)

from funsearch.implementation import code_manipulation  # noqa: E402
from funsearch.implementation import config as config_lib  # noqa: E402
from funsearch.implementation import programs_database  # noqa: E402
from fsmini import llm as llm_lib  # noqa: E402
from scripts.run_experiment import build_task  # noqa: E402

# DeepSeek 官方定价（美元 / 1M tokens，2026-12 抓取自 api-docs.deepseek.com）
PRICES = {
    'deepseek-flash': {'in_miss_peak': 0.30, 'in_miss_offpeak': 0.15,
                       'out_peak': 1.20, 'out_offpeak': 0.60},
    'deepseek-v4-pro': {'in_miss_peak': 1.32, 'in_miss_offpeak': 0.66,
                        'out_peak': 3.96, 'out_offpeak': 1.98},
}
# 经验默认值：单次补全的输出 token 数、chat 请求端到端延迟（秒）
DEFAULT_OUTPUT_TOKENS = 300
DEFAULT_LATENCY_SECONDS = 6.0


def build_prompts(cfg: dict, num_prompts: int, realistic: bool = True) -> list[str]:
  specification, inputs, _ = build_task(cfg)
  fn_evolve, _ = _names(specification)
  from tasks import bin_packing, cap_set  # pylint: disable=g-import-not-at-top
  module = bin_packing if cfg['task'] == 'bin_packing' else cap_set
  template = code_manipulation.text_to_program(module.PROGRAM_TEMPLATE)
  db = cfg['database']
  database = programs_database.ProgramsDatabase(
      config_lib.ProgramsDatabaseConfig(
          functions_per_prompt=db['functions_per_prompt'],
          num_islands=db['num_islands'],
          reset_period=db['reset_period_seconds'],
          cluster_sampling_temperature_init=db['cluster_sampling_temperature_init'],
          cluster_sampling_temperature_period=db['cluster_sampling_temperature_period']),
      template, fn_evolve)
  # 用初始程序填充数据库，得到接近真实分布的 prompt。
  from fsmini import runner  # pylint: disable=g-import-not-at-top
  from funsearch.implementation import evaluator as evaluator_lib  # pylint: disable=g-import-not-at-top
  ev = runner.BatchEvaluator(database, template, fn_evolve, _run_name(specification),
                             inputs, timeout_seconds=20)
  ev.analyse(template.get_function(fn_evolve).body, None, None)
  if realistic:
    # 论文发现的函数体长度可代表进化中后期的程序规模，用来得到更贴近实际的 prompt 长度。
    paper_body = module.PAPER_PRIORITY_BODY
    for _ in range(4):
      for island in range(db['num_islands']):
        ev.analyse(paper_body, island, None)
  np.random.seed(0)
  return [database.get_prompt().code for _ in range(num_prompts)]


def _names(specification: str) -> tuple[str, str]:
  evolve = list(code_manipulation.yield_decorated(specification, 'funsearch', 'evolve'))
  run = list(code_manipulation.yield_decorated(specification, 'funsearch', 'run'))
  return evolve[0], run[0]


def _run_name(specification: str) -> str:
  return _names(specification)[1]


def count_tokens(text: str) -> int:
  try:
    import tiktoken  # pylint: disable=g-import-not-at-top
    return len(tiktoken.get_encoding('cl100k_base').encode(text))
  except Exception:  # noqa: BLE001
    return max(1, round(len(text) / 3.5))  # 代码经验值：约 3.5 字符/token


async def measure(cfg: dict, prompts: list[str]) -> tuple[float, int]:
  llm_config = llm_lib.LLMConfig(**cfg['llm'])
  model = llm_lib.DeepSeekLLM(llm_config, 1)
  latencies, out_tokens = [], []
  for prompt in prompts:
    t0 = time.time()
    text, usage = await model._one_request(prompt)  # pylint: disable=protected-access
    latencies.append(time.time() - t0)
    out_tokens.append(usage.completion_tokens or count_tokens(text))
  return float(np.mean(latencies)), int(np.mean(out_tokens))


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('config')
  parser.add_argument('--num-prompts', type=int, default=50)
  parser.add_argument('--initial-only', action='store_true',
                      help='只用初始平凡程序构造 prompt（会低估实际 prompt 长度）')
  parser.add_argument('--measure', action='store_true')
  parser.add_argument('--latency', type=float, default=DEFAULT_LATENCY_SECONDS)
  parser.add_argument('--output-tokens', type=int, default=DEFAULT_OUTPUT_TOKENS)
  args = parser.parse_args()

  with open(args.config, encoding='utf-8') as f:
    cfg = json.load(f)
  prompts = build_prompts(cfg, args.num_prompts, realistic=not args.initial_only)
  overhead = count_tokens(llm_lib.SYSTEM_PROMPT) if cfg['llm']['mode'] == 'chat' else 0
  in_tokens = [count_tokens(p) + overhead for p in prompts]
  avg_in = float(np.mean(in_tokens))

  latency, out_tokens = args.latency, args.output_tokens
  if args.measure:
    latency, out_tokens = asyncio.run(measure(cfg, prompts[:5]))
    print(f'[实测] 平均延迟 {latency:.2f}s，平均输出 {out_tokens} tokens')

  n_samples = cfg['budget']['max_samples']
  per_prompt = cfg['samples_per_prompt']
  n_requests = n_samples  # 每个样本 = 1 次 LLM 请求
  total_in = n_requests * avg_in
  total_out = n_requests * out_tokens
  resolved = llm_lib.LLMConfig(**cfg['llm']).with_env_overrides()
  price = PRICES.get(resolved.model, PRICES['deepseek-flash'])
  cost_peak = (total_in / 1e6 * price['in_miss_peak'] +
               total_out / 1e6 * price['out_peak'])
  cost_off = (total_in / 1e6 * price['in_miss_offpeak'] +
              total_out / 1e6 * price['out_offpeak'])
  rounds = n_requests / (cfg['num_samplers'] * per_prompt)
  est_seconds = rounds * latency

  report = {
      'model': resolved.model,
      'prompt_tokens_avg': round(avg_in),
      'prompt_tokens_min_max': [int(min(in_tokens)), int(max(in_tokens))],
      'output_tokens_assumed': out_tokens,
      'latency_seconds_assumed': round(latency, 2),
      'n_samples': n_samples,
      'n_requests': n_requests,
      'total_input_tokens': round(total_in),
      'total_output_tokens': round(total_out),
      'total_tokens': round(total_in + total_out),
      'cost_usd_peak': round(cost_peak, 3),
      'cost_usd_offpeak': round(cost_off, 3),
      'est_wall_clock_minutes': round(est_seconds / 60, 1),
  }
  print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
  main()
