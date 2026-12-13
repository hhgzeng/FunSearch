"""生成小规模 bin packing 训练/测试数据，并拟合 Weibull 参数。

用法： uv run scripts/prepare_data.py
输出： data/bin_packing_small.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, ROOT)

from tasks import bin_packing  # noqa: E402  pylint: disable=wrong-import-position

# 小规模设定（论文原实验在 OR1 同规模、120 items 的实例上进化）
TRAIN_NUM_INSTANCES = 3
TRAIN_NUM_ITEMS = 60
CAPACITY = 100
TEST_OR3_INSTANCES = 5      # 论文用 OR1–OR4 全量；这里取 OR3 的 5 个实例
TEST_WEIBULL_INSTANCES = 2  # 论文用 Weibull 5k 全量 5 个实例


def main() -> None:
  datasets = bin_packing.load_datasets()
  weibull5k = datasets['Weibull 5k']
  or3 = datasets['OR3']

  # 拟合 Weibull 形状/尺度（以 capacity 归一化），用于生成同分布训练实例。
  all_items = np.concatenate(
      [np.array(v['items'], dtype=float) / v['capacity'] for v in weibull5k.values()])
  shape, loc, scale = stats.weibull_min.fit(all_items, floc=0)
  print(f'拟合 Weibull 参数（归一化到 capacity）: shape={shape:.3f} scale={scale:.3f}')

  train = [
      bin_packing.make_weibull_instances(
          TRAIN_NUM_INSTANCES, TRAIN_NUM_ITEMS, CAPACITY, shape, scale, seed=1),
      bin_packing.make_weibull_instances(
          TRAIN_NUM_INSTANCES, TRAIN_NUM_ITEMS, CAPACITY, shape, scale, seed=2),
  ]
  test = {
      'OR3(5x500)': bin_packing.subset(or3, TEST_OR3_INSTANCES),
      'Weibull5k(2x5000)': bin_packing.subset(weibull5k, TEST_WEIBULL_INSTANCES),
  }

  out = {
      'weibull_fit': {'shape': float(shape), 'scale': float(scale),
                      'capacity': CAPACITY},
      'train': train,
      'test': test,
      'l1_bound': {
          'train_0': bin_packing.l1_bound_dataset(train[0]),
          'train_1': bin_packing.l1_bound_dataset(train[1]),
          **{k: bin_packing.l1_bound_dataset(v) for k, v in test.items()},
      },
  }
  path = os.path.join(ROOT, 'data', 'bin_packing_small.json')
  with open(path, 'w', encoding='utf-8') as f:
    json.dump(out, f)
  print('写出', path)
  print('L1 下界:', out['l1_bound'])

  best_fit = bin_packing.avg_num_bins('  return -(bins - item)', test['OR3(5x500)'])
  print('best fit 在 OR3 子集上的平均箱子数:', best_fit)


if __name__ == '__main__':
  main()
