<div align="center">

# REMMI — Reassembling Episodic and Multimodal Memories for Inquiry

**一个长期个人记忆系统,构建于并在 [ATM-Bench](https://github.com/JingbiaoMei/ATM-Bench) 上评测。在回答时组织事件记忆，并把混合检索器作为可调用工具。**

[🇬🇧 English](README.md) • [🇨🇳 中文](README_zh.md)

<!-- TODO: 论文/项目主页公开后补上你自己的 badge
[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/XXXX.XXXXX)
-->
[![Benchmark: ATM-Bench](https://img.shields.io/badge/Benchmark-ATM--Bench-1f6feb.svg)](https://github.com/JingbiaoMei/ATM-Bench)
[![Live Leaderboard](https://img.shields.io/badge/🏆_Leaderboard-Live-orange.svg)](https://atmbench.github.io/leaderboard.html)
[![Hugging Face](https://img.shields.io/badge/🤗_HuggingFace-Dataset-FFD21E.svg)](https://huggingface.co/datasets/Jingbiao/ATM-Bench)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[✨ 新增内容](#新增内容) • [🧩 方法](#-方法) • [📊 结果](#-结果) • [🔁 复现](#-复现) • [📁 结构](#-仓库结构) • [📖 引用](#-引用)

</div>

> **REMMI** 是在 **ATM-Bench** 基准之上的增量工作。它不重新发布该基准，而是贡献了
> 一个检索方法以及复现它的代码（即下方结果中的 `REMMI (Ours)` 那一行）。基准、数据集、
> 任务定义以及 REMMI 所对比的各 baseline 均为 ATM-Bench 作者的工作，详见
> [致谢与上游](#-致谢与上游)。

---

## 📋 目录

- [✨ REMMI 新增内容](#新增内容)
- [🗺️ 路线图](#-路线图)
- [🧩 方法](#-方法)
- [📊 结果](#-结果)
- [🔁 复现](#-复现)
- [📁 仓库结构](#-仓库结构)
- [🙏 致谢与上游](#-致谢与上游)
- [📖 引用](#-引用)
- [📝 许可证](#-许可证)

<a id="新增内容"></a>
## ✨ REMMI 新增内容

以下全部是 REMMI 在上游 ATM-Bench 之上新增的内容。核心方法集中在一个顶层包
[`remmi/`](remmi/) 中，贡献边界一目了然。

| 贡献 | 位置 | 说明 |
|------|------|------|
| **混合检索器** — 元数据过滤 + BM25 稀疏 + 稠密，通过 RRF 或加权和融合 | [`remmi/hybrid_retriever.py`](remmi/hybrid_retriever.py) | 稠密通道可插拔；无需 torch 即可在 CPU 上测试 |
| **探索性路由** — 信号驱动的替代策略（不是论文冻结入口） | [`remmi/routing_retriever.py`](remmi/routing_retriever.py) | `RoutingRetriever`、`adaptive_weights`、`adaptive_weights_hard` |
| **LLM 路由器** — 由 LLM 驱动的检索通道路由选择 | [`remmi/llm_router.py`](remmi/llm_router.py) | |
| **查询分解** — 将多证据查询拆成子查询 | [`remmi/query_decomposer.py`](remmi/query_decomposer.py) | |
| **Qwen3-VL 双编码器检索器**（MMRAG 稠密检索） | [`memqa/retrieve/retrievers.py`](memqa/retrieve/retrievers.py) | 与上游检索器并列新增 |
| **Qwen3-Reranker 修复** | [`memqa/retrieve/rerankers.py`](memqa/retrieve/rerankers.py) | |
| **冻结的最优配置**（贝叶斯优化产出） | [`config/best_routing_config.json`](config/best_routing_config.json)、[`config/best_routing_config_hard.json`](config/best_routing_config_hard.json) | 下方数字即由此复现 |
| **SimpleMem baseline 移植** | [`memqa/qa_agent_baselines/SimpleMem/`](memqa/qa_agent_baselines/SimpleMem/) | 加入记忆系统对比 |

*产出*这些冻结配置的探索性搜索/扫参代码（网格/贝叶斯/元策略优化器、召回消融、
检索器对比）位于 [`experiments/`](experiments/README.md)，**复现主结果并不需要**。

<a id="路线图"></a>
## 🗺️ 路线图

论文的主方法是查询时事件组织：**REMMI = `org_remmi9`**（可选检索工具），
**REMMI-SCAFFOLD = `org_remmi8`**（强制工具、答案类型与验证）。
`org_dynamic` 指**仅使用 native search 的查询时 timeline agent**，不是单次证据注入流程。
模式定义见 [组织实验文档](experiments/memory_organization/README.md)。

当前仓库重建了已丢失服务器上的 hybrid 服务接入能力，但没有恢复旧服务器的原始配置快照，
也没有由此次重建产生新的论文分数。部署方式及来源记录见
[hybrid 文档](agent_systems/HYBRID_RETRIEVAL.md)。分层事件检索和记忆链接是后续方向。

<a id="方法"></a>
## 🧩 方法

REMMI 在 ATM-Bench 的 Schema-Guided Memory (SGM) 记忆项上做混合、查询自适应检索：

1. **四条检索通道**
   - **元数据** — 对 SGM `time` + `location` 字段做软/硬过滤 + 加权。
   - **稀疏** — 在渲染后的 SGM 文本与所选元数据字段上做 BM25。
   - **稠密** — 保留的冻结 driver 和重建 profile 使用 MiniLM-L6；替换编码器属于另一配置。
   - **视觉** — CLIP 式图像匹配，用于视觉相关的查询。
2. **查询自适应路由** — 使用 `config/` 的 BO 固定权重，只在视觉提示触发时提高
   vision 权重，并从 dense 通道扣除相应预算。`RoutingRetriever` 的多策略和置信门
   属于探索性实现，不用于此冻结流程。
3. **融合 + 重排** — 对路由后的排名做 RRF，再由交叉编码器重排器
   （Qwen3-Reranker-4B）把 top-20 精修到 top-10。
4. **可选的查询分解与 LLM 路由**，用于多证据查询。

冻结的工作点见 [`config/`](config)。在固定 `Qwen3-VL-8B-Instruct` 回答模型不变的前提下，
该 pipeline 在标准集达到 **83.3 Recall@10 / 60.3 QS**——见 [结果](#-结果)。

<a id="结果"></a>
## 📊 结果

> 🏆 最权威、最新的数字见 [ATM-Bench 在线榜单](https://atmbench.github.io/leaderboard.html)。

在**固定** `Qwen3-VL-8B-Instruct` 回答模型下，REMMI 的检索阶段在 ATM-Bench 上
**刷新了 Memory & RAG 系统的 SOTA**——因为回答模型不变，QS 的差距只能归因于检索、
而非语言模型。它在**两个 split 的 QS 和 Recall@10 上都排第一**：标准集 **60.3** QS /
**83.3** R@10，困难集 **19.2** QS / **42.0** R@10。

**表 1 — ATM-Bench 标准集**（单跳；按 QS 排序；所有系统同一回答模型）

| # | 系统 | 类型 | QS ↑ | R@10 ↑ |
|--:|------|:----:|-----:|-------:|
| **1** | **REMMI (Ours)** · 混合检索 | RAG | **60.3** | **83.3** |
| 2 | [MemPalace](https://github.com/MemPalace/mempalace) | Memory | 56.8 | 76.4 |
| 3 | ScrapMem (No-Forget) | Memory | 52.5 | 70.3 |
| 4 | [ATM-RAG](https://github.com/JingbiaoMei/ATM-Bench) · 上游 | RAG | 51.0 | 68.7 |
| 5 | Self-RAG | RAG | 50.3 | 68.7 |
| 6 | [MemoryOS](https://github.com/BAI-LAB/MemoryOS) | Memory | 47.2 | 59.2 |
| 7 | [A-Mem](https://github.com/WujiangXu/A-mem) | Memory | 44.8 | 66.4 |
| — | *Oracle 上限 (Qwen3-VL-8B)* | — | *78.2* | — |

**表 2 — ATM-Bench-Hard**（31 道多跳题，每题约 6 条证据；按 QS 排序）

| # | 系统 | 类型 | QS ↑ | R@10 ↑ |
|--:|------|:----:|-----:|-------:|
| **1** | **REMMI (Ours)** · 混合检索 | RAG | **19.2** | **42.0** |
| 2 | [ATM-RAG](https://github.com/JingbiaoMei/ATM-Bench) · 上游 | RAG | 13.8 | 30.4 |
| 3 | [MemoryOS](https://github.com/BAI-LAB/MemoryOS) | Memory | 13.7 | 32.7 |
| 4 | [A-Mem](https://github.com/WujiangXu/A-mem) | Memory | 9.9 | 31.7 |
| 5 | [MemPalace](https://github.com/MemPalace/mempalace) | Memory | 9.7 | 28.3 |
| 6 | [HippoRAG2](https://github.com/OSU-NLP-Group/HippoRAG) | RAG | 9.4 | 31.9 |
| 7 | [mem0](https://github.com/mem0ai/mem0) | Memory | 9.2 | 23.7 |
| — | *Oracle 上限 (Qwen3-VL-8B)* | — | *40.1* | — |

在困难集上，REMMI 比此前最好者高 **+5.4 QS**（对比 ATM-RAG 13.8）和
**+9.3 R@10**（对比 MemoryOS 32.7）；仅靠检索就把困难集 QS 从 **8.4 提升到 19.2**。

**消融**（Recall@10；每个组件都有其价值）

| 配置 | Hard | Std |
|------|-----:|----:|
| 完整 · 4 通道 RRF | 36.7 | 78.1 |
| &nbsp;&nbsp;− 稠密 | 19.1 | 69.5 |
| &nbsp;&nbsp;− 稀疏 (BM25) | 35.6 | 71.9 |
| &nbsp;&nbsp;− 元数据 | 35.0 | 77.4 |
| &nbsp;&nbsp;− 视觉 | 38.5 | 77.5 |
| + 逐查询路由 | 40.0 | 78.7 |
| + 交叉编码器重排 (Qwen3-Reranker-4B) | **42.0** | **83.3** |

*第 2–5 行是从完整 4 通道 RRF（第 1 行）中各去掉一条通道；最后两行是在其上叠加
pipeline 阶段，末行即 REMMI 的完整配置。*

> 以上表格是固定 Qwen3-VL-8B 答题器的检索研究；论文的组织研究使用 gpt-5-mini
> 和 gpt-5.5 agents，应通过独立的 v9/v8 agent 入口运行。

<a id="复现"></a>
## 🔁 复现

### 1. 安装

```bash
conda create -n remmi python=3.11 -y
conda activate remmi
pip install -r requirements.txt
pip install -e .
```

macOS / Apple Silicon（`vllm`/`decord` 等 GPU/视频服务包在 pip 上不稳定）：

```bash
bash scripts/setup_local_mac.sh
```

### 2. 数据（ATM-Bench，约 3.3 GB，来自 Hugging Face）

```bash
bash scripts/download_data.sh
```

会把 QA、NIAH 池、预处理记忆、邮件、原始媒体以及 GPS 反地理编码缓存
分别放到 `data/` 与 `output/`。完整数据布局见 [`docs/data.md`](docs/data.md)。

### 3. API 密钥

```bash
export OPENAI_API_KEY="your-key"     # 或 api_keys/.openai_key
export VLLM_API_KEY="your-key"       # 或 api_keys/.vllm_key
```

### 4. 运行 REMMI

需要一个在 `http://127.0.0.1:8000/v1/...` 提供 `Qwen/Qwen3-VL-8B-Instruct-FP8`
的 vLLM 端点（可用 `VLLM_ENDPOINT` / `ANSWERER_MODEL` 覆盖）。

```bash
# 在标准集与 -Hard 集上运行混合 + 自适应路由的 MMRAG，
# 使用 config/best_routing_config*.json 中的冻结配置。
python3 scripts/run_paper_pipeline.py --split both --api-base http://127.0.0.1:8000/v1
```

此入口显式启用自适应 VL 与 Qwen3-Reranker-4B，top-20 → top-10，按 split 加载 BO 权重。
`--dry-run` 可检查命令；运行默认值见 `config/paper_hybrid_runtime.json`。
旧 `run_routing_reranker.sh` 是探索性 recall 脚本，不是论文主入口。

组织实验使用 `python3 scripts/restore_agent_hybrid.py` 建立新的 v9/v8 沙箱，再按
[部署文档](agent_systems/HYBRID_RETRIEVAL.md) 启动检索服务和 agent。历史目录不覆盖，
旧服务器原始配置未恢复，重建实验使用新的 run tag。


仅检索变体（`scripts/QA_Agent/MMRAG/run_retrieval_only_cpu*.sh`）可在 CPU 上
评测 Recall@k，无需回答模型端点。完整设置见 [`docs/reproducibility.md`](docs/reproducibility.md)。

### 方法冒烟测试（CPU，无需数据/模型）

```bash
python -m unittest remmi.test_hybrid_retriever -v
python -m remmi.demo_cli "Where did I have ramen in Tokyo?"
```

<a id="仓库结构"></a>
## 📁 仓库结构

```
REMMI/
├── remmi/               # ★ REMMI 方法：混合 + 自适应路由检索
├── config/             # 冻结的最优路由/融合配置（用于复现）
├── experiments/        # 研究脚手架（扫参/优化器）——复现主结果不需要
├── memqa/              # ATM-Bench 核心（baseline、检索、评测）+ 我们新增的检索器/reranker
├── agent_systems/      # 通用 agent 评测 harness
├── scripts/            # 数据下载、运行与评测入口
├── docs/               # 文档
├── third_party/        # 内置记忆系统 baseline
├── data/  output/      # 用户提供的数据与输出（已 gitignore）
└── LICENSE
```

<a id="致谢与上游"></a>
## 🙏 致谢与上游

REMMI 构建于 **ATM-Bench**，继承其基准、数据集、任务、核心 `memqa/` 代码以及全部对比 baseline。

- **上游：** [`JingbiaoMei/ATM-Bench`](https://github.com/JingbiaoMei/ATM-Bench)
- **基于上游 commit：** [`d552cc5`](https://github.com/JingbiaoMei/ATM-Bench/commit/d552cc5b84f495ff173e7a9ddb598e9edfd2b539) *(2026-04-10)*
- **数据集：** Hugging Face 上的 [`Jingbiao/ATM-Bench`](https://huggingface.co/datasets/Jingbiao/ATM-Bench)
- **榜单：** [atmbench.github.io/leaderboard.html](https://atmbench.github.io/leaderboard.html)

内置/移植的 baseline 保留各自的上游许可证与固定 commit（例如 SimpleMem @
[`094027e`](https://github.com/aiming-lab/SimpleMem/commit/094027eca4c890dc9912be8cee1da04428de8076)），
详见 [`docs/baseline.md`](docs/baseline.md) 及各 baseline 的 README。

<a id="引用"></a>
## 📖 引用

若使用 REMMI，请同时引用其所构建于的 ATM-Bench 基准：

```bibtex
@article{mei2026atm,
  title={According to Me: Long-Term Personalized Referential Memory QA},
  author={Mei, Jingbiao and Chen, Jinghong and Yang, Guangyu and Hou, Xinyu and Li, Margaret and Byrne, Bill},
  journal={arXiv preprint arXiv:2603.01990},
  year={2026},
  url={https://arxiv.org/abs/2603.01990},
  doi={10.48550/arXiv.2603.01990}
}
```

<!-- TODO: 论文公开后补上 REMMI 的引用。 -->

<a id="许可证"></a>
## 📝 许可证

MIT，见 [LICENSE](LICENSE)。部分代码派生自
[ATM-Bench](https://github.com/JingbiaoMei/ATM-Bench)（MIT）。`third_party/` 与
`memqa/qa_agent_baselines/` 下内置的第三方 baseline 保留各自上游许可证。
