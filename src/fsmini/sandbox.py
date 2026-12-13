"""在独立子进程中执行 LLM 生成的程序（带超时），充当 FunSearch 的 evaluator 沙箱。

上游仓库明确说明：官方实现不包含执行不可信代码的沙箱（`evaluator.Sandbox.run`
是 NotImplementedError），这里用“子进程 + 超时 + 临时工作目录”实现一个最小可用版本。
注意：这只是隔离与超时保护，不是安全沙箱；请只在你信任的模型与环境下运行。
"""
from __future__ import annotations

import os
import pickle
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from typing import Any

_WORKER = r'''
import pickle, sys
job = pickle.load(open(sys.argv[1], 'rb'))
namespace = {'__name__': '__main__'}
try:
    exec(job['program'], namespace)  # noqa: S102 - executing LLM-generated code
    fn = namespace[job['function_to_run']]
except Exception:
    pickle.dump({}, open(sys.argv[2], 'wb'))
    sys.exit(0)
scores = {}
for key, test_input in job['inputs'].items():
    try:
        value = fn(test_input)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        value = float(value)
        if value != value or value in (float('inf'), float('-inf')):
            continue
        scores[key] = value
    except Exception:
        pass
pickle.dump(scores, open(sys.argv[2], 'wb'))
'''


def run_batch(
    program: str,
    function_to_run: str,
    inputs: Mapping[Any, Any] | Sequence[Any],
    timeout_seconds: int,
) -> dict[Any, float]:
  """Runs `function_to_run` on every input in a subprocess.

  Returns the subset of inputs for which a finite numeric score was produced.
  """
  with tempfile.TemporaryDirectory(prefix='fsmini_sandbox_') as tmpdir:
    job_path = os.path.join(tmpdir, 'job.pkl')
    out_path = os.path.join(tmpdir, 'out.pkl')
    with open(job_path, 'wb') as f:
      pickle.dump(
          {'program': program, 'function_to_run': function_to_run,
           'inputs': dict(inputs)}, f)
    try:
      subprocess.run(
          [sys.executable, '-I', '-c', _WORKER, job_path, out_path],
          cwd=tmpdir, timeout=timeout_seconds, check=False,
          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
      return {}
    if not os.path.exists(out_path):
      return {}
    try:
      with open(out_path, 'rb') as f:
        return pickle.load(f)
    except Exception:  # noqa: BLE001
      return {}
