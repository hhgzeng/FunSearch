# FunSearch 小规模复现实验

复现对象：Romera-Paredes et al., *Mathematical discoveries from program search with
large language models*, Nature 625, 468–473 (2024)。
论文 PDF：`paper/`，官方源码：`funsearch_repo/`（未改动，通过 `src/funsearch/implementation` 软链接直接复用）。

本实验把论文的规模整体缩小一个量级（采样量 10^6 → 600，15 samplers/150 evaluators → 4/4，
n=8 cap set → n=4,5,6 训练），算法机制（岛屿模型、best-shot prompting、按 signature 聚类、
Boltzmann 采样、短程序偏好）完全沿用官方实现。

---

## 1. 你需要填写的内容（只有一处）

打开项目根目录的 **`.env`** 文件，填 API Key：

```dotenv
DEEPSEEK_API_KEY=sk-你的key        # 【必填】DeepSeek 开放平台 -> API Keys 页面创建
DEEPSEEK_MODEL=deepseek-flash      # 模型：deepseek-flash（便宜快）/ deepseek-v4-pro（更强，约 4.4 倍费用）
DEEPSEEK_BASE_URL=https://api.deepseek.com   # OpenAI 兼容接口地址（DeepSeek 官方地址）
```

- 程序启动时会自动加载 `.env`，**这三项的优先级高于 `experiments/*.json` 里的 `llm` 配置**；
  改完直接重跑脚本即可，不用改代码。
- 也可以用同名环境变量临时覆盖（`export DEEPSEEK_MODEL=deepseek-v4-pro`），优先级同上。
- `.env.example` 只是模板备份，可删；真实参数改 `.env`。
- 其余参数（temperature、max_tokens、thinking、采样预算等）仍在 `experiments/*.json` 里。

> 说明：DeepSeek 的 thinking 模式默认开启且**不支持 temperature**，因此配置里显式关闭
> thinking（`"thinking": "disabled"`），以保留 FunSearch 依赖的采样温度。

## 2. 运行

环境是用**系统 uv**（`/opt/homebrew/bin/uv`）以 uv 项目方式管理的：
`pyproject.toml` + `uv.lock` 记录依赖，虚拟环境为默认的 `.venv/`（Python 3.12）。
所有命令都用 `uv run`（uv 会自动使用 `.venv`，并按 `uv.lock` 校验依赖）。

> **从 GitHub 克隆后需先执行一次**（官方源码 `funsearch_repo/` 与论文 PDF 不随仓库上传）：
> ```bash
> bash scripts/setup_upstream.sh   # 拉取 google-deepmind/funsearch 并建立软链接
> ```
> 之后 `uv sync` 即可。

```bash
cd /Users/jingzeng/Documents/xidian/实验/FunSearch

# 如需重建（可选）：删除旧环境后重新同步依赖
# rm -rf .venv && uv sync

# 增删依赖
# uv add <包名>
```

```bash
cd /Users/jingzeng/Documents/xidian/实验/FunSearch

# 0) 不调 API 的自检（验证评估/数据通路）
uv run scripts/run_experiment.py experiments/cap_set_small.json --smoke

# 1) 预估 Token / 费用 / 耗时（不调 API；加 --measure 会真实调用几次测延迟）
uv run scripts/estimate.py experiments/cap_set_small.json

# 2) 正式跑（进度实时打印，结果写入 results/<name>/）
uv run scripts/run_experiment.py experiments/cap_set_small.json
uv run scripts/run_experiment.py experiments/bin_packing_small.json

# 3) 评估：验证解的合法性 + 与基线/论文数值对比
uv run scripts/evaluate_results.py results/cap_set_small
uv run scripts/evaluate_results.py results/bin_packing_small
```

其他开关：`--max-samples N`、`--max-seconds S`、`--out 目录`、`--mock`（假 LLM 跑通全流程，不花钱）。

## 3. 参数对照：本次实验 vs 论文原实验

| 参数 | 论文 / 官方代码 | 本次小规模 | 说明 |
|---|---|---|---|
| LLM | Codey（PaLM2 代码模型），代码续写 | `deepseek-flash`，chat 接口，temperature=1.0 | 论文未公布温度；采样多样性靠温度 |
| 总采样量 | ~10^6 | **600**（可在 `budget.max_samples` 调） | 主要成本项 |
| `functions_per_prompt` (k) | 2 | 2 | 保持 |
| 岛屿数 `num_islands` | 10 | **4** | |
| 岛屿重置周期 | 4 小时 | **300 秒** | 见下方“与论文的差异说明”① |
| 簇采样温度 T0 / 周期 N | 0.1 / 30000 | 0.1 / **600** | 见下方“与论文的差异说明”② |
| `num_samplers` | 15 | **4**（asyncio 并发） | |
| `num_evaluators` | 150（分布式 CPU） | **4**（线程池 + 子进程沙箱） | |
| `samples_per_prompt` | 4 | **2** | |
| 评估超时 | 30 s | 20 s | |
| cap set 输入 | n=8（140 次实验仅 4 次到 512） | **训练 n=4,5,6；评估 n=3..8** | |
| 装箱训练集 | 与 OR1 同规模（120 items）生成实例 | **2 组 × 3 个 Weibull 实例 × 60 items** | Weibull 参数由官方 Weibull 5k 拟合（shape≈2.95, scale≈0.445） |
| 装箱测试集 | OR1–OR4 全量 + Weibull 5k/10k/100k | **OR3 取 5 个实例、Weibull 5k 取 2 个实例** | |
| 指标 | 超出 L2 下界的箱子比例 | 超出 **L1** 下界的比例（官方 notebook 同款） | 论文正文用 L2，官方代码用 L1 |

### 与论文的差异说明（按比例缩放之外的改动）

论文的参数是按 10^6 量级采样、跑数小时设计的，直接等比缩小会让两个核心机制"失效"。
下面三项是刻意调整的，都可以在 `experiments/*.json` 里改回：

1. **岛屿重置周期：4 小时 → 300 秒。**
   论文每 4 小时淘汰最弱的一半岛屿。本次总运行时间只有 ~8 分钟，若沿用 30 分钟周期，
   重置机制**一次都不会触发**，等于退化成"只有 4 个独立种群、互不交流"。
   改为 300 秒后，一次运行大约触发 1–2 次重置，岛屿间的信息流（论文的核心设计）才真正生效。
   注意：这是"让机制在小规模下仍能发生"的改动，**不是**论文设定的等价缩放。

2. **簇采样温度衰减周期 N：30000 → 600（= `max_samples`）。**
   论文中 N=30000 对应 ~10^6 样本，温度会在整个运行中从 0.1 线性衰减到 0；
   若这里沿用 3000，600 个样本只走完 20% 的衰减，温度几乎停在 0.1，
   采样会极度偏向高分簇、几乎没有探索。设为 600 让"先探索、后利用"的节奏完整走一遍。
   副作用：后期探索性低于论文（大实验后期仍在缓慢降温），小规模下这是有意的取舍。

3. **函数体抽取放宽（实现细节，非论文参数）。**
   原实现只接受回复中函数名与 prompt 末尾完全一致（如 `priority_v2`）；
   现在只要是同一族（`priority` 或 `priority_v<任意数字>`）都接受。
   原因：模型经常写成 `priority` 或版本号不一致，旧逻辑会把整段回复当函数体、
   直接浪费一次采样。这会**提高有效样本率**，因此与论文的"有效样本数"口径略有差异。

## 4. 预估消耗（`scripts/estimate.py` 实测 prompt 长度 + 假设单请求 6 s、输出 300 tokens）

prompt 长度按“官方 prompt 结构 + 论文发现函数规模”实测：cap set 平均 ≈390 tokens，bin packing ≈689 tokens。

| 实验 | 采样数 | 输入 tokens | 输出 tokens | 合计 | 费用（高峰/非高峰） | 预计墙钟时间 |
|---|---|---|---|---|---|---|
| cap_set_small | 600 | ~0.23 M | ~0.18 M | **~0.41 M** | ~$0.29 / ~$0.14 | **~8 分钟** |
| bin_packing_small | 600 | ~0.41 M | ~0.18 M | **~0.59 M** | ~$0.34 / ~$0.17 | **~8 分钟** |
| 两个任务合计 | 1200 | ~0.65 M | ~0.36 M | **~1.0 M** | **~$0.63 / ~$0.31** | **~16 分钟** |
| （可选）cap set 放大到 | 2000 | ~0.78 M | ~0.60 M | ~1.38 M | ~$0.95 / ~$0.48 | ~25 分钟 |

- 计价取自 DeepSeek 官方定价页（`deepseek-flash`：输入 $0.30/$0.15、输出 $1.20/$0.60 每百万 tokens，
  分别为高峰/非高峰）。若改用 `deepseek-v4-pro`，费用约为 4.4 倍。
- 时间 = 请求数 ÷（samplers × samples_per_prompt）× 单请求延迟；评估是本地子进程（每个样本 0.1–0.3 s，
  4 路并行），相对 LLM 延迟可忽略。
- 想拿到真实数字：填好 Key 后跑 `scripts/estimate.py experiments/cap_set_small.json --measure`。
- 600 个样本只是“能看出进化趋势”的量级；若要接近论文在小维度上的最好结果（n=6 的 112），
  建议把 `max_samples` 提到 2000–5000（费用仍在 $1–3 量级）。

## 5. 评估方式

- **cap set**：`scripts/evaluate_results.py` 会用最优 `priority` 重新构造 n=3..8 的 cap set，
  用官方 `is_cap_set` 验证合法性，并输出四方对比：平凡初始实现、论文发现的 512-cap 函数、
  论文发表前最好结果、FunSearch 论文结果、本次结果。
  注意：论文那个 512-cap 函数是针对 n=8 特化的，在 n=4..7 上只给出 16/32/64/128，
  所以在小维度上它**不是**强基线——这正是本次实验要重新搜索的原因。
- **bin packing**：输出 best fit / first fit / 论文发现的启发式 / 本次进化结果在训练集与两个测试集上
  超出 L1 下界的百分比，并附论文 Table 1 数值对照。
  本次环境下的基线实测（未进化）：OR3 子集 best fit 5.74%、first fit 5.94%
  （论文 Table 1 OR3：5.37% / 5.74%），论文发现的启发式在本子集上 3.17%（论文 3.11%），
  说明数据与评测口径是对齐的。

## 6. 目录结构

> 标注说明：🔒 = 含密钥，已在 `.gitignore` 中、不随仓库上传；📦 = 体积大/版权内容，默认不上传，克隆后需重建；
> ⚙️ = 运行时自动生成；🔗 = 软链接。

```
FunSearch/
├── README.md                      本说明文档（复现范围、运行方式、参数对照、评估口径）
├── .env                        🔒 实际使用的密钥配置（DEEPSEEK_API_KEY / MODEL / BASE_URL），需自行填写
├── .env.example                   .env 的模板备份，可删；仅作字段说明
├── .gitignore                     忽略 .venv/、.env、results/、funsearch_repo/、paper PDF、软链接等
├── pyproject.toml                 uv 项目定义：包名、requires-python>=3.12、依赖清单（numpy/scipy/openai/tiktoken/…）
├── uv.lock                        uv 锁定的依赖精确版本，保证 `uv sync` 可复现
│
├── paper/                      📦 论文原文与抽取文本
│   ├── Mathematical discoveries …pdf   Nature 625, 468–473 (2024) 论文 PDF
│   └── paper.txt                       从 PDF 抽取的纯文本，便于检索/引用原文数值
│
├── funsearch_repo/             📦 官方仓库 google-deepmind/funsearch 的克隆（未改动）
│   ├── implementation/             核心算法实现，被 src/funsearch/implementation 软链接直接复用
│   │   ├── funsearch.py                主循环编排：Sampler/Evaluator 与 IsolatedProgramsDatabase 的调度
│   │   ├── sampler.py                  构造 best-shot prompt、调用 LLM、按 temperature 采样
│   │   ├── evaluator.py                运行程序评估打分（官方 Sandbox 为 NotImplementedError，本项目另实现）
│   │   ├── programs_database.py        岛屿模型、按 signature 聚类、Boltzmann 采样、周期重置
│   │   ├── code_manipulation.py        从回复中抽取/改写函数体、解析函数签名与版本号
│   │   ├── config.py                   实验参数数据结构（本项目 experiments/*.json 映射到此）
│   │   └── *_test.py                   官方自带的单元测试（code_manipulation/evaluator/funsearch/programs_database）
│   ├── cap_set/                    官方 cap set 任务 notebook（本项目规格来源）
│   ├── bin_packing/                官方装箱任务 notebook + 数据集脚本
│   ├── admissible_set/             官方其它任务：可采纳集
│   ├── corner_free_set/            官方其它任务：无角集
│   ├── cyclic_graphs/              官方其它任务：循环图（cap set 的上界构造）
│   ├── README.md / CONTRIBUTING.md / LICENSE   官方仓库说明、贡献指南、Apache-2.0 许可
│   └── .gitignore
│
├── src/
│   ├── fsmini/                     ★ 本项目自写的小规模实现（替换上游的分布式/续写依赖）
│   │   ├── llm.py                      OpenAI 兼容（DeepSeek）采样器：chat / FIM 两种模式，关闭 thinking 以保留温度
│   │   ├── runner.py                   主循环：asyncio 并发采样 + 线程池并行评估，加入 max_samples/max_seconds 预算控制
│   │   └── sandbox.py                  子进程沙箱：超时 + 临时目录执行 LLM 生成代码（仅隔离，非安全沙箱）
│   └── funsearch/
│       ├── __init__.py                 使 funsearch 成为可导入包
│       └── implementation          🔗 软链接 → ../../funsearch_repo/implementation（由 setup_upstream.sh 建立）
│
├── tasks/                        两个复现任务的规格与基线
│   ├── cap_set.py                    cap set 贪心构造的 skeleton、初始 priority、合法校验（is_cap_set）与 n 配置
│   └── bin_packing.py                在线一维装箱的 skeleton、best/first fit 基线、Weibull 数据生成与 L1 下界指标
│
├── scripts/                      可执行入口脚本
│   ├── __init__.py                   包标记
│   ├── setup_upstream.sh             克隆官方仓库并建立 src/funsearch/implementation 软链接（克隆后第一步）
│   ├── prepare_data.py               拟合 Weibull 参数、生成小规模装箱训练/测试集 → data/bin_packing_small.json
│   ├── run_experiment.py             跑一次实验（--smoke 自检 / --mock 假 LLM / 预算与输出开关），结果写入 results/
│   ├── estimate.py                   不调 API 预估 token/费用/耗时（--measure 实测单请求延迟）
│   └── evaluate_results.py           评估某次 results/ 输出：校验解合法性 + 与基线/论文数值四方对比
│
├── experiments/                  实验配置（JSON，映射到上游 config；含 paper_reference 原始参数备查）
│   ├── cap_set_small.json            cap set 小规模参数（岛屿数、采样预算、温度周期、n 训练/评估范围等）
│   └── bin_packing_small.json        装箱小规模参数（训练/测试实例、预算、基线对照等）
│
├── data/                         数据文件
│   ├── bin_packing_datasets.json     从官方抽取的 OR / Weibull 装箱实例（测试集来源）
│   └── bin_packing_small.json    ⚙️ prepare_data.py 生成的小规模训练/测试集
│
└── results/                      ⚙️ 每次实验的输出目录（gitignore，跑完才出现；--out 可改路径）
    ├── cap_set_small/                该次实验产出：
    │   └── （samples.jsonl / summary.json / best_program.py / evaluation.json）
    └── bin_packing_small/            同上，装箱实验的产出目录
```

## 7. 已知差异与风险

1. 论文用代码**续写**接口，本实现默认用 chat 接口 + 系统提示要求“只输出该函数”，再从回复里抽取函数体
   （`llm.mode` 可改成 `fim` 走 DeepSeek 的 FIM Beta 接口，max_tokens 上限 4K）。
2. 沙箱是“子进程 + 20 s 超时 + 临时目录”，只提供隔离与超时，**不是安全沙箱**（官方仓库同样不提供沙箱）。
   请只在信任的模型与环境下运行。
3. 官方 `Island.get_prompt` 返回的 `version_generated` 比 prompt 中函数头的版本号大 1，
   会导致自递归调用改名错位；本实现改为从 prompt 末尾的函数头解析版本号，行为与论文描述一致。
4. 论文的 cap set 直接构造在 n=8 上极难（140 次实验 4 次成功），小规模实验**不预期**复现 512；
   合理的成功标准是：在 n=4,5,6 上显著超过平凡实现（16/32/64），并尽可能逼近 20/45/112。
5. 随机性：LLM 采样与进化过程都有随机性，单次结果会有波动；可改 `seed` 复跑。
