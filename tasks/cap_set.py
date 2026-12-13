"""Cap set 任务（论文 “Extremal combinatorics” 中的直接构造法）。

规格（skeleton）与上游仓库 `cap_set/cap_set.ipynb` 完全一致：
贪心地按 `priority` 从高到低把向量加入 cap set，直到所有向量都被屏蔽。
论文原实验：n=8 维，目标 512（140 次实验里只有 4 次成功）。
小规模复现：训练输入 n=4,5,6；评估 n=3..8。
"""
from __future__ import annotations

import itertools

import numpy as np

SPECIFICATION = '''"""Finds large cap sets."""
import itertools
import numpy as np


@funsearch.run
def evaluate(n: int) -> int:
  """Returns the size of an `n`-dimensional cap set."""
  capset = solve(n)
  return len(capset)


def solve(n: int) -> np.ndarray:
  """Returns a large cap set in `n` dimensions."""
  all_vectors = np.array(list(itertools.product((0, 1, 2), repeat=n)), dtype=np.int32)

  # Powers in decreasing order for compatibility with `itertools.product`, so
  # that the relationship `i = all_vectors[i] @ powers` holds for all `i`.
  powers = 3 ** np.arange(n - 1, -1, -1)

  # Precompute all priorities.
  priorities = np.array([priority(tuple(vector), n) for vector in all_vectors])

  # Build `capset` greedily, using priorities for prioritization.
  capset = np.empty(shape=(0, n), dtype=np.int32)
  while np.any(priorities != -np.inf):
    # Add a vector with maximum priority to `capset`, and set priorities of
    # invalidated vectors to `-inf`, so that they never get selected.
    max_index = np.argmax(priorities)
    vector = all_vectors[None, max_index]  # [1, n]
    blocking = np.einsum('cn,n->c', (- capset - vector) % 3, powers)  # [C]
    priorities[blocking] = -np.inf
    priorities[max_index] = -np.inf
    capset = np.concatenate([capset, vector], axis=0)

  return capset


@funsearch.evolve
def priority(el: tuple[int, ...], n: int) -> float:
  """Returns the priority with which we want to add `element` to the cap set."""
  return 0.0
'''

# 论文 Fig. 4a：n -> (此前已知最好, FunSearch)
PAPER_RESULTS = {
    3: (9, 9), 4: (20, 20), 5: (45, 45),
    6: (112, 112), 7: (236, 236), 8: (496, 512),
}

# 论文在 n=8 发现的 512-cap 构造函数（来自上游 cap_set.ipynb），用作参考基线。
PAPER_PRIORITY_BODY = '  score = n\n  in_el = 0\n  el_count = el.count(0)\n\n  if el_count == 0:\n    score += n ** 2\n    if el[1] == el[-1]:\n      score *= 1.5\n    if el[2] == el[-2]:\n      score *= 1.5\n    if el[3] == el[-3]:\n      score *= 1.5\n  else:\n    if el[1] == el[-1]:\n      score *= 0.5\n    if el[2] == el[-2]:\n      score *= 0.5\n\n  for e in el:\n    if e == 0:\n      if in_el == 0:\n        score *= n * 0.5\n      elif in_el == el_count - 1:\n        score *= 0.5\n      else:\n        score *= n * 0.5 ** in_el\n      in_el += 1\n    else:\n      score += 1\n\n  if el[1] == el[-1]:\n    score *= 1.5\n  if el[2] == el[-2]:\n    score *= 1.5\n\n  return score'


# 平凡初始实现（priority 恒为 0）得到的 cap set 大小，用作基线。
TRIVIAL_BASELINE = {3: 8, 4: 16, 5: 32, 6: 64, 7: 128, 8: 256}


def is_cap_set(vectors: np.ndarray) -> bool:
  """Returns whether `vectors` form a valid cap set (upstream helper)."""
  _, n = vectors.shape
  powers = np.array([3 ** j for j in range(n - 1, -1, -1)], dtype=int)
  raveled = np.einsum('in,n->i', vectors, powers)
  is_blocked = np.full(shape=3 ** n, fill_value=False, dtype=bool)
  for i, (new_vector, new_index) in enumerate(zip(vectors, raveled)):
    if is_blocked[new_index]:
      return False
    if i >= 1:
      blocking = np.einsum(
          'nk,k->n', (- vectors[:i, :] - new_vector[None, :]) % 3, powers)
      is_blocked[blocking] = True
    is_blocked[new_index] = True
  return True


# 程序模板：去掉 `@funsearch.*` 装饰器行（上游 notebook 中这些装饰器是注释掉的，
# 生成的 prompt 与被执行的程序中都不应出现装饰器）。
PROGRAM_TEMPLATE = SPECIFICATION.replace('@funsearch.run\n', '').replace(
    '@funsearch.evolve\n', '')


def program_with_body(body: str) -> str:
  """Returns a runnable program whose `priority` body is `body`."""
  from funsearch.implementation import code_manipulation  # pylint: disable=g-import-not-at-top
  program = code_manipulation.text_to_program(PROGRAM_TEMPLATE)
  program.get_function('priority').body = body
  return str(program)


def cap_set_sizes(body: str, ns: list[int]) -> dict[int, int | None]:
  """Runs `priority` (given by `body`) and returns cap set sizes for each n.

  某个 n 上抛出异常（例如函数只对特定维度有效）时记为 None。
  """
  namespace: dict = {}
  exec(program_with_body(body), namespace)  # noqa: S102 - 本地可信代码
  sizes: dict[int, int | None] = {}
  for n in ns:
    try:
      sizes[n] = int(namespace['evaluate'](n))
    except Exception:  # noqa: BLE001
      sizes[n] = None
  return sizes


def solve_cap_set(body: str, n: int) -> np.ndarray:
  """Returns the cap set itself (for verification)."""
  namespace: dict = {}
  exec(program_with_body(body), namespace)  # noqa: S102
  return namespace['solve'](n)
