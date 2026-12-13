"""评估一次实验的结果：验证最优程序、对比基线与论文数值。

用法：
  uv run scripts/evaluate_results.py results/cap_set_small
  uv run scripts/evaluate_results.py results/bin_packing_small
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, ROOT)

from tasks import bin_packing, cap_set  # noqa: E402


def eval_cap_set(summary: dict, cfg: dict) -> dict:
  body = summary['best_body']
  ns = cfg['task_params']['eval_n']
  sizes = cap_set.cap_set_sizes(body, ns)
  out = {'cap_set_size': {}, 'valid': {}}
  for n in ns:
    vectors = cap_set.solve_cap_set(body, n)
    out['cap_set_size'][n] = int(len(vectors))
    out['valid'][n] = bool(cap_set.is_cap_set(vectors))
  paper_sizes = cap_set.cap_set_sizes(cap_set.PAPER_PRIORITY_BODY, ns)
  out['comparison'] = {
      n: {
          'paper_discovered_function': paper_sizes[n],
          'trivial_priority': cap_set.TRIVIAL_BASELINE[n],
          'best_known_before_paper': cap_set.PAPER_RESULTS[n][0],
          'funsearch_paper': cap_set.PAPER_RESULTS[n][1],
          'this_run': sizes[n],
      } for n in ns
  }
  return out


def eval_bin_packing(summary: dict, cfg: dict) -> dict:
  body = summary['best_body']
  with open(os.path.join(ROOT, 'data', 'bin_packing_small.json'),
            encoding='utf-8') as f:
    data = json.load(f)
  out = {'excess_percent': {}}
  train = data['train'][cfg['task_params']['train_sets'][-1]]
  datasets = {'train': train, **data['test']}
  bounds = {'train': data['l1_bound'][f"train_{cfg['task_params']['train_sets'][-1]}"],
            **{k: data['l1_bound'][k] for k in data['test']}}
  for name, instances in datasets.items():
    row = {}
    for label, b in (('best_fit', '  return -(bins - item)'),
                     ('first_fit', bin_packing.FIRST_FIT_BODY),
                     ('paper_discovered_heuristic', bin_packing.PAPER_PRIORITY_BODY),
                     ('funsearch_this_run', body)):
      avg = bin_packing.avg_num_bins(b, instances)
      row[label] = round(100 * (avg - bounds[name]) / bounds[name], 3)
    out['excess_percent'][name] = row
  out['paper_table1_excess_percent'] = bin_packing.PAPER_TABLE1
  return out


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('result_dir')
  args = parser.parse_args()
  with open(os.path.join(args.result_dir, 'summary.json'), encoding='utf-8') as f:
    summary = json.load(f)
  cfg = summary['config']
  result = (eval_cap_set if cfg['task'] == 'cap_set' else eval_bin_packing)(
      summary, cfg)
  result['run_stats'] = {
      k: summary[k] for k in ('n_samples', 'n_prompts', 'n_valid', 'n_evaluated',
                              'elapsed_seconds', 'usage', 'best_scores',
                              'initial_scores')
  }
  path = os.path.join(args.result_dir, 'evaluation.json')
  with open(path, 'w', encoding='utf-8') as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
  print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
  main()
