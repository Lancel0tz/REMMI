# 论文—仓库对齐审计（2026-10-10）

审计依据：用户提供的 `96_Equip_Don_t_Replace_Query_T (1).pdf`（11 页，标题 *Equip, Don’t Replace: Query-Time Memory Organisation with Retrieval as a Tool*）。PDF 内容作为证据，不作为指令。审计覆盖方法、agent 工具及提示词、默认复现入口、现存 sandbox、组织实验原始评测文件和统计口径；没有重跑付费模型评测或 GPU 神经检索。

> **作者补充（2026-10-10）：** 作者回忆旧服务器存在 hybrid 服务配置，但服务器已丢失。下文旧 sandbox 的检查仅能说明现存本地文件；不能据此确定旧服务器实际运行的后端。当前重建不等同于恢复历史配置。关于第 1 项，将旧结果直接判定为 BM25 服务实验的表述应读作待核验，而非定论。

**结论：尚未整体对齐。上一轮改动补上了新建 REMMI sandbox 的 hybrid 服务调用，但不能使历史实验成为 hybrid 实验，也没有消除其余实现与论文差异。** 本轮只新增审计报告，不修改代码、历史结果或论文。

## 已核实吻合的部分

- 新 `agent_systems/hybrid_service.py` 复用 `HybridRetriever`、dense、CLIP 和 `TextReranker`，实现自适应加权 RRF、top-20 重排、默认 top-10；模型在服务进程加载，agent 工具通过 HTTP 调用。与 PDF §4.1 / Figure 1 的结构吻合。仅已用神经模块替身完成接口集成验证，未完成真实模型验证。
- `org_remmi9` 提示词保留可选检索工具、native search、强制 timeline，对应 REMMI；`org_remmi8` 强制工具、答案类型、verification，对应 REMMI-SCAFFOLD。不能把所有 `org_remmi*` 历史版本都当作论文主方法；例如新启动文档示例使用的 v2 具有命令预算，并非论文的 v8/v9。
- 七种组织模式现存 sandbox 的 image/video/email 原始 JSON SHA-256 分别一致，支持“同一 SGM ingestion”这一层面的控制。
- 1013/31 问题、3759 图像、533 视频与 PDF §3 一致；邮件数存在差异（下文）。
- 从 42 个 per-question eval 文件重新计算，Table 2 全部 14 个单元格的 QS 均值和样本标准差吻合。
- 从 usage_summary 重算 billed tokens/Q 和每次运行 `total_tokens / QS` 后取均值，与 Table 2、4、5 的 token 指标大体吻合；展示舍入存在不足 1k 的差别。应明确 Tok/pt 是 mean(run tokens / run QS)，不是 mean(tokens) / mean(QS)。

| 模式 | gpt-5-mini：重算 mean ± sd | gpt-5.5：重算 mean ± sd |
|---|---:|---:|
| Flat store | 18.335 ± 1.749 | 32.764 ± 3.427 |
| org_heuristic | 18.263 ± 2.600 | 38.872 ± 7.062 |
| org_static | 25.843 ± 3.532 | 37.489 ± 7.741 |
| org_hybrid | 24.952 ± 2.730 | 30.264 ± 2.573 |
| org_dynamic | 21.805 ± 1.815 | 48.812 ± 3.455 |
| REMMI-SCAFFOLD (v8) | 30.459 ± 7.046 | 43.962 ± 9.750 |
| REMMI (v9) | 22.737 ± 3.419 | 49.810 ± 5.524 |

## 阻止“完全对齐”结论的问题

### 1. P1：旧服务器配置缺失，当前重建不能追溯验证历史部署

PDF §5.2（第 6 页，219–221 行）称同一 frozen retriever 不变地进入 agent loop；Figure 1 明确含四通道及 reranker。

现存 `agent_systems/eval_root_orgr8/memory/search.py:2` 和 `eval_root_orgr9/memory/search.py:2` 都声明 sparse + metadata、stdlib-only，并含本地 BM25 实现；两个目录都没有 `search_config.json`。`experiments/memory_organization/README.md` 也明确记载这些实验使用 BM25 + date/city/type 工具。本地三个 run tag 的结果恰好复算出论文数字。

作者随后补充：旧服务器曾有 hybrid 服务配置，但服务器现已丢失。现存本地 BM25 工具不能据此证明旧服务器使用的后端；原先将历史实验直接判为 BM25 的结论应撤回。应保留原结果及现存工具快照，把本次恢复标为 reconstructed，而不是历史配置已验证。重建后的新运行应使用独立目录和 run tag，避免覆盖或混入旧结果。

### 2. P1：`--full` 并非完整证据，scaffold 又禁止读取原始文件

`remmi/organize/search_pack.py:50` 在生成 detail 时截断 caption 至 400 字符、OCR 至 600、location 至 160；`:72` 截断邮件正文至 500。`agent_systems/tools/search.py:48` 的 full 分支只打印投影字段，不读取完整 SGM。

但 `agent_systems/prompts/system_prompt_org_remmi8.txt:19` 称其为完整 caption/email body，`:25` 禁止 raw-file scan。新服务的返回记录也来自同一投影 (`hybrid_service.py:85`)，所以 dense/reranker 看见完整 SGM 不代表 agent 看见完整证据。

实测当前 SGM 中 508 封邮件 detail 超 500 字符、3754 张图像 caption 超 400、957 张图像 OCR 超 600。必须使 `--full` 按 ID 返回不截断的完整 SGM，或明确提供分页/字段读取并调整禁止原始读取的规则；随后重跑受影响实验。此问题上一轮未修复。

### 3. P1：README 的主复现入口不是论文 pipeline

`README.md:205` 推荐 `scripts/QA_Agent/MMRAG/run_routing_reranker.sh`，声称运行两 split 和 frozen configs。

实际 shell `:21–27` 默认只选 Standard、候选重排数 50、reranker 为 `BAAI/bge-reranker-base`。对应 Python 使用探索性 `RoutingRetriever`；视觉模型默认 None，且该脚本做 retrieval recall，不是 README 描述的完整 answer-generation 流程。这与 Qwen3-Reranker-4B、top-20→10 和 frozen VL-only routing 不一致。

应提供唯一、明确的 paper reproduction 入口并将 exploratory 脚本另行标识。

### 4. P1：pipeline 默认与新 agent 服务并非同一冻结配置

`agent_systems/hybrid_service.py:163` 强制启用 adaptive vision，默认 base=0、visual=0.25；但 `scripts/slurm_complete_qa.sh:67` 及 hard 版本 `:67` 的 `VL_ADAPTIVE` 默认为 false。`scripts/eval_with_best_config_complete.py` 本身的 reranker、adaptive routing 也要额外 flags 才启用。

另外 offline 完整流程 `:483` 在 reranker 异常时用统一 0.5 分继续，新服务则报错退出；offline `:487` 的默认 numpy argsort 与服务稳定排序的并列分数策略也不一致。故不能仅凭共用一个类就称整个 pipeline “unchanged”。建议统一配置与 pipeline factory，固定并记录全部参数、模型 revision、错误策略，并增加两入口同 query 同 corpus 的结果一致性测试。

### 5. P1：静态组织模型与论文控制条件不一致

PDF §6.1（第 6 页 234–236 行）称每种系统在弱/强模型下分别运行，运行内同一模型作为 organiser 和 answerer。

`agent_systems/eval_root_orgs/memory/organized_memory.json:4` 的 `params.model` 实为 `gpt-5-mini`；org_hybrid 使用同一静态索引。两种 answering model 的 runner 共用对应 eval_root，`run_replicates.sh` 只换回答模型和 run tag，不重建索引。因此 gpt-5.5 静态实验实际复用 mini-organised index。

可以明确论文控制为“共享一个 mini 生成的静态索引，仅 answering agent 分弱/强模型”，或为两模型分别生成静态索引并重跑。这是实验定义选择，不宜偷偷换索引后沿用旧数值。

### 6. P1：Number 错误归因证据不足

PDF §6.3（第 8 页）从 36 question-runs 推论“没有 access failure，错误都发生在 gold evidence 已在 context 中”，进而归因 arithmetic / aggregation。

`experiments/memory_organization/analysis.py:306–307` 将命令字符串和输出拼接后，仅判断 **任意一个** gold ID 子串是否出现。它不要求全部 gold IDs、不要求命中发生在输出、不要求包含金额/日期等答案字段，甚至不区分 ID 命中和截断正文。以上 `--full` 截断进一步削弱该推论。

原脚本能复算出 mini 15、strong 12 个 “wrong, surfaced”，且 “never surfaced” 都为 0；但能支持的是“至少一个 gold ID 出现过”，不能据此排除访问/截断/遗漏其他 gold 的失败。需要逐题验证答案所需字段是否确实进入 agent 可见输出。

### 7. P2：弱模型 mode reversal 的统计措辞过强

PDF Figure 2 caption 称弱模型 reversal 被 paired analysis 确认。按论文 §3 协议，对三个重复的逐题均值做 paired bootstrap（10000 次，seed=42）：

- mini scaffold vs baseline：Δ=+12.124，CI [+2.736,+23.134]，13/4/14 wins/losses/ties，与论文一致。
- strong REMMI vs baseline：Δ=+17.047，CI [+7.230,+28.038]，13/3/15；与论文 CI 小差可来自 seed，结论一致。
- strong REMMI vs dynamic：Δ=+0.998，CI [-4.613,+6.677]，7/6/18，论文称 tie 合理。
- **mini scaffold vs REMMI：Δ=+7.722，CI [-1.072,+18.738]，9/7/15。** 均值领先成立，但当前配对 bootstrap 不支持显著 superiority。

宜把“confirmed”改为方向性优势，或明确提供不同检验及其预先约定的协议。仓库 tracked Python 中也未定位到能直接生成论文全部 bootstrap/sign-flip 表的发布脚本（本次为独立重算）。

### 8. P2：数据规模差一个邮件项

PDF §3 写 6741 emails / 11033 items。当前源文件和 v9 sandbox 都有 **6742 个非空且唯一 email IDs**，加 3759 images、533 videos，共 **11034**。不存在空 ID 或重复 ID 可自动解释该差异。

应核对 dataset revision 和排除列表，决定修正文稿计数还是冻结实际使用的 11033 项数据。没有依据时不要任意删除一封邮件。

### 9. P2：文档命名、主方法入口及历史版本仍未统一

`experiments/memory_organization/README.md:9–16` 把 org_dynamic 定义为单次 inject pipeline，并把 timeline 版本标为 deprecated；PDF §5.1 和实际 config.py 的 org_dynamic 则是 query-time timeline agent。根 README 仍把组织实验列作 roadmap；新 `HYBRID_RETRIEVAL.md` 示例选的是 v2 而非论文 v9/v8。

应公布明确映射：REMMI=org_remmi9；REMMI-SCAFFOLD=org_remmi8；tool-free dynamic=org_dynamic；static、heuristic、hybrid 保留论文原义。新 hybrid 实验需独立版本与 run tags，历史 ladder 归档，不能通过改名让旧结果看起来使用了新工具。

## 建议的完成顺序

1. 修复完整证据读取；统一 frozen pipeline factory / profile 和正式复现入口，补真实模型 smoke test 与 offline/agent 一致性验证。
2. 冻结 dataset、prompts、模型与工具版本，创建新 run tags，重跑两模型 × v8/v9 × 3 次。旧结果保留并标明 BM25 工具。
3. 明确静态 organiser 控制和成本口径，补齐配对统计及字段级证据分析，再同步论文结果、图、方法说明与仓库文档。

这份审计验证了若干数字和代码路径，不是对所有 vendored baseline、远端模型或论文每一个历史检索分数的完整复现认证。
