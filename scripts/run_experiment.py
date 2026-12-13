"""运行一次小规模 FunSearch 实验。

用法：
  uv run scripts/run_experiment.py experiments/cap_set_small.json
  uv run scripts/run_experiment.py experiments/bin_packing_small.json --smoke
`--smoke` 不调用 LLM，只用初始程序验证评估与数据通路是否正常。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, ROOT)

from funsearch.implementation import config as config_lib  # noqa: E402
from fsmini import llm as llm_lib  # noqa: E402
from fsmini import runner  # noqa: E402
from tasks import bin_packing, cap_set  # noqa: E402


def build_task(cfg: dict):
  """Returns (specification, inputs, task_params)."""
  task = cfg['task']
  params = cfg['task_params']
  if task == 'cap_set':
    return (cap_set.SPECIFICATION,
            {n: n for n in params['train_n']}, params)
  if task == 'bin_packing':
    with open(os.path.join(ROOT, 'data', 'bin_packing_small.json'),
              encoding='utf-8') as f:
      data = json.load(f)
    inputs = {f'train_{i}': data['train'][i] for i in params['train_sets']}
    return bin_packing.SPECIFICATION, inputs, params
  raise ValueError(f'未知任务: {task}')


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('config')
  parser.add_argument('--mock', action='store_true',
                      help='用假 LLM 跑通全流程，不消耗 API')
  parser.add_argument('--smoke', action='store_true',
                      help='不调用 LLM，只评估初始程序')
  parser.add_argument('--max-samples', type=int)
  parser.add_argument('--max-seconds', type=int)
  parser.add_argument('--out')
  args = parser.parse_args()

  with open(args.config, encoding='utf-8') as f:
    cfg = json.load(f)
  specification, inputs, params = build_task(cfg)
  db = cfg['database']
  db_config = config_lib.ProgramsDatabaseConfig(
      functions_per_prompt=db['functions_per_prompt'],
      num_islands=db['num_islands'],
      reset_period=db['reset_period_seconds'],
      cluster_sampling_temperature_init=db['cluster_sampling_temperature_init'],
      cluster_sampling_temperature_period=db['cluster_sampling_temperature_period'],
  )
  llm_config = llm_lib.LLMConfig(**cfg['llm'])
  budget = cfg['budget']
  max_samples = args.max_samples or budget['max_samples']
  max_seconds = args.max_seconds or budget['max_seconds']
  tag = cfg.get('name', cfg['task'])
  out_dir = args.out or os.path.join(ROOT, 'results', tag)
  os.makedirs(out_dir, exist_ok=True)

  if args.smoke:
    from fsmini import sandbox  # pylint: disable=g-import-not-at-top
    from funsearch.implementation import code_manipulation  # pylint: disable=g-import-not-at-top
    module = bin_packing if cfg['task'] == 'bin_packing' else cap_set
    template = code_manipulation.text_to_program(module.PROGRAM_TEMPLATE)
    fn_evolve, fn_run = runner._extract_function_names(specification)  # pylint: disable=protected-access
    body = template.get_function(fn_evolve).body
    program = module.program_with_body(body)
    t0 = time.time()
    scores = sandbox.run_batch(program, fn_run, inputs,
                               params['timeout_seconds'])
    print('smoke test 初始程序得分:', scores, f'({time.time() - t0:.2f}s)')
    return

  summary = asyncio.run(runner.run_experiment(
      specification=specification,
      inputs=inputs,
      db_config=db_config,
      llm_config=llm_config,
      num_samplers=cfg['num_samplers'],
      num_evaluators=cfg['num_evaluators'],
      samples_per_prompt=cfg['samples_per_prompt'],
      max_samples=max_samples,
      max_seconds=max_seconds,
      timeout_seconds=params['timeout_seconds'],
      log_path=os.path.join(out_dir, 'samples.jsonl'),
      seed=cfg.get('seed'),
      template_text=(bin_packing if cfg['task'] == 'bin_packing'
                     else cap_set).PROGRAM_TEMPLATE,
      llm=(llm_lib.MockLLM(cfg['samples_per_prompt']) if args.mock else None),
  ))
  summary['config'] = cfg
  with open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
  with open(os.path.join(out_dir, 'best_program.py'), 'w', encoding='utf-8') as f:
    module = bin_packing if cfg['task'] == 'bin_packing' else cap_set
    f.write(module.program_with_body(summary['best_body']))
  print(json.dumps({k: v for k, v in summary.items() if k != 'config'},
                   ensure_ascii=False, indent=2))


if __name__ == '__main__':
  main()
