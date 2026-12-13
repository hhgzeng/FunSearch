"""在线一维装箱（online 1D bin packing）任务，对应论文 “Bin packing” 一节。

规格（skeleton）与上游 `bin_packing/bin_packing.ipynb` 一致：
`priority(item, bins)` 给每个可用箱子打分，`online_binpack` 选分数最高的箱子。
初始实现 `-(bins - item)` 即 best fit。
论文原实验：在与 OR1 同规模（120 items）的生成实例上进化，然后在 OR1–OR4 与
Weibull 数据集上测试，用“超出 L1 下界的箱子比例”衡量。
小规模复现：在小规模 Weibull 实例上进化，在 OR3 子集与 Weibull 5k 子集上测试。
"""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS_PATH = os.path.join(os.path.dirname(HERE), 'data', 'bin_packing_datasets.json')

SPECIFICATION = '''"""Finds heuristics for online 1d binpacking."""
import numpy as np


def get_valid_bin_indices(item: float, bins: np.ndarray) -> np.ndarray:
  """Returns indices of bins in which item can fit."""
  return np.nonzero((bins - item) >= 0)[0]


def online_binpack(
    items: tuple[float, ...], bins: np.ndarray
) -> tuple[list[list[float, ...], ...], np.ndarray]:
  """Performs online binpacking of `items` into `bins`."""
  # Track which items are added to each bin.
  packing = [[] for _ in bins]
  # Add items to bins.
  for item in items:
    # Extract bins that have sufficient space to fit item.
    valid_bin_indices = get_valid_bin_indices(item, bins)
    # Score each bin based on heuristic.
    priorities = priority(item, bins[valid_bin_indices])
    # Add item to bin with highest priority.
    best_bin = valid_bin_indices[np.argmax(priorities)]
    bins[best_bin] -= item
    packing[best_bin].append(item)
  # Remove unused bins from packing.
  packing = [bin_items for bin_items in packing if bin_items]
  return packing, bins


@funsearch.run
def evaluate(instances: dict) -> float:
  """Evaluate heuristic function on a set of online binpacking instances."""
  # List storing number of bins used for each instance.
  num_bins = []
  # Perform online binpacking for each instance.
  for name in instances:
    instance = instances[name]
    capacity = instance['capacity']
    items = instance['items']
    # Create num_items bins so there will always be space for all items,
    # regardless of packing order. Array has shape (num_items,).
    bins = np.array([capacity for _ in range(instance['num_items'])])
    # Pack items into bins and return remaining capacity in bins_packed, which
    # has shape (num_items,).
    _, bins_packed = online_binpack(items, bins)
    # If remaining capacity in a bin is equal to initial capacity, then it is
    # unused. Count number of used bins.
    num_bins.append((bins_packed != capacity).sum())
  # Score of heuristic function is negative of average number of bins used
  # across instances (as we want to minimize number of bins).
  return -np.mean(num_bins)


@funsearch.evolve
def priority(item: float, bins: np.ndarray) -> np.ndarray:
  """Returns priority with which we want to add item to each bin.

  Args:
    item: Size of item to be added to the bin.
    bins: Array of capacities for each bin.

  Return:
    Array of same size as bins with priority score of each bin.
  """
  return -(bins - item)
'''

# 论文 Table 1：超出最优下界的箱子比例（越低越好）
PAPER_TABLE1 = {
    'First fit': {'OR1': 6.42, 'OR2': 6.45, 'OR3': 5.74, 'OR4': 5.23,
                  'Weibull 5k': 4.23, 'Weibull 10k': 4.20, 'Weibull 100k': 4.00},
    'Best fit': {'OR1': 5.81, 'OR2': 6.06, 'OR3': 5.37, 'OR4': 4.94,
                 'Weibull 5k': 3.98, 'Weibull 10k': 3.90, 'Weibull 100k': 3.79},
    'FunSearch': {'OR1': 5.30, 'OR2': 4.19, 'OR3': 3.11, 'OR4': 2.47,
                  'Weibull 5k': 0.68, 'Weibull 10k': 0.32, 'Weibull 100k': 0.03},
}

# 论文在 OR 数据集上发现的启发式（来自上游 bin_packing.ipynb），用作参考基线。
PAPER_PRIORITY_BODY = '  """Heursitic discovered for the OR datasets."""\n  def s(bin, item):\n    if bin - item <= 2:\n      return 4\n    elif (bin - item) <= 3:\n      return 3\n    elif (bin - item) <= 5:\n      return 2\n    elif (bin - item) <= 7:\n      return 1\n    elif (bin - item) <= 9:\n      return 0.9\n    elif (bin - item) <= 12:\n      return 0.95\n    elif (bin - item) <= 15:\n      return 0.97\n    elif (bin - item) <= 18:\n      return 0.98\n    elif (bin - item) <= 20:\n      return 0.98\n    elif (bin - item) <= 21:\n      return 0.98\n    else:\n      return 0.99\n\n  return np.array([s(b, item) for b in bins])'


FIRST_FIT_BODY = '  return -np.arange(len(bins))[::-1]'


def load_datasets() -> dict:
  with open(DATASETS_PATH, encoding='utf-8') as f:
    return json.load(f)['datasets']


def l1_bound(items, capacity) -> float:
  """L1 lower bound on the optimal number of bins (upstream helper)."""
  return float(np.ceil(np.sum(items) / capacity))


def l1_bound_dataset(instances: dict) -> float:
  return float(np.mean([l1_bound(v['items'], v['capacity'])
                        for v in instances.values()]))


def make_weibull_instances(num_instances: int, num_items: int, capacity: int,
                           shape: float, scale: float, seed: int) -> dict:
  """Generates Weibull-distributed bin packing instances.

  论文使用 Castiñeiras et al. 的 Weibull 基准；这里用 numpy 的 Weibull 分布
  生成同类实例（参数由 data/ 中的 Weibull 5k 数据拟合得到，见 README）。
  """
  rng = np.random.default_rng(seed)
  instances = {}
  for i in range(num_instances):
    raw = capacity * scale * rng.weibull(shape, size=num_items)
    items = np.clip(np.rint(raw), 1, capacity - 1).astype(int).tolist()
    instances[f'w{num_items}_{i:02d}'] = {
        'capacity': capacity, 'num_items': num_items, 'items': items}
  return instances


def subset(dataset: dict, num_instances: int) -> dict:
  return dict(list(dataset.items())[:num_instances])


# 程序模板：去掉 `@funsearch.*` 装饰器行（上游 notebook 中这些装饰器是注释掉的，
# 生成的 prompt 与被执行的程序中都不应出现装饰器）。
PROGRAM_TEMPLATE = SPECIFICATION.replace('@funsearch.run\n', '').replace(
    '@funsearch.evolve\n', '')


def program_with_body(body: str) -> str:
  from funsearch.implementation import code_manipulation  # pylint: disable=g-import-not-at-top
  program = code_manipulation.text_to_program(PROGRAM_TEMPLATE)
  program.get_function('priority').body = body
  return str(program)


def avg_num_bins(body: str, instances: dict) -> float:
  """Returns the average number of bins used by the heuristic in `body`."""
  namespace: dict = {}
  exec(program_with_body(body), namespace)  # noqa: S102
  return -float(namespace['evaluate'](instances))
