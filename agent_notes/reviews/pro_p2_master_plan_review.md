# 独立 `Pro` 对抗审稿报告：针对五专家合议版《Step 3 (`P2`) 总计划初稿 (`v1`)》的审查与修正指令

- **审计时间 (UTC)**：`2026-12-05T11:11Z`
- **被审对象**：5 位 `Gemini 4 Neon (xhigh)` 专家两轮辩论 + 首席架构师整合版初稿 (`p2_master_plan_draft_v1.md`)
- **核对基准**：`LoopAttention` 源码 (`src/models/loop_attention.py`, `qwen35_patch.py`)、`agent_notes/07_experiment_log.md`、`htree` (`docs/71, 72, 73, 80`, `paper/OUTLINE.md`)、`htree-m3-pretrain-data` 磁盘真实文件与本地 Conda 环境 (`loopattn`)。
- **初审结论**：**`REVISE BEFORE LAUNCH`（战略骨架正确，但查出 8 项硬性代码/数学/资产偏差与 4 项排期/消融漏洞，必须全部修正后定稿为 `v2`）**。

---

## 一、肯定并保留的顶层共识
1. **三阶段解耦架构合理**：`Stage 1（分块精确路由共训主干+桥接） -> Stage 2（全冻结在线掩码重归一 IdxKL 蒸馏 BlockIndexer） -> Stage 3（冻结索引器极短部署几何对齐）`，同时满足 `P0.4b/4c`（冻结主干线性探针 `<= 6%`）与 `htree/docs/80`（语言模型 CE 训选择器 `-0.213` 失败）两条硬约束。
2. **锁定 `Qwen/Qwen3.5-4B`（非思考模式 `enable_thinking=False`）+ `r_block = 4` + `progressive_lse = True` + `prob_max` + 先跑 `Gate P2-0` 快筛证伪** 的路线完全正确。

---

## 二、初稿 (`v1`) 被当场抓出的 8 个硬性事实 / 数学 / 代码漏洞（已在定稿 `v2` 全部修复）

1. **后缀边界公式 `s = align4_floor(max(last_user_start, N - 512))` 存在严重训推错位**：
   - 单轮 ChatML 中 `last_user_start == 0`；且训练时 `N` 含回答区（如 `R2` 自蒸馏长回答可达数千词元），`N - 512` 会落入回答内部，把携带第 2 跳关系的 `Question:` 切成 `T=1`！
   - 此外初稿颠倒了 `LongBench v2` 与 `BABILong` 的问题位置（实测磁盘模板：`LongBench v2` 问题本就在末尾，**`BABILong` 才是指令前置**）；且 `PG-19 Panel B` 按 512 步幅连续滑窗跑 `T=2` 会破坏前文 `T=1` 缓存契约。
   - **修复 (`v2`)**：改为**基于提示词末尾锚定** `s = align4_floor(max(prompt_question_start, N_prompt - 384))`（整个回答区恒为 `keep=1`，保证问题与生成区 100% 落入 `T>=2`）；`BABILong` 统一在文档末尾复述单行问题（全基线同改）；`PG-19 Panel B` 改为互不重叠的独立前缀评估窗（前缀恒走 `T=1`）。
2. **`BlockIndexer` 代码现状与 `06_spec` 打分公式不一致 + Stage 2 冷启动偏移**：
   - 核查 `src/models/loop_attention.py`：当前 `past_len > 0` 抛 `NotImplementedError`、`indexer` 被 `torch.no_grad()` 包裹，且 `score()` 是**无偏置线性点积跨组内头求均值**（而非 `06_spec` 旧稿的 `w * relu`）。此外 Stage 2 初始 `BlockIndexer` 随机选出的 $S_1^*$ 会产出分布外 $c_2$ 污染第 2 轮蒸馏。
   - **修复 (`v2`)**：将 `BlockIndexer` KV 缓存与梯度开关列为 Phase 1 前置代码项，`idx_kl` 严格对齐线性组均值 `score()`，并将 Stage 2 拆为 **前 `200` 步教师精确 $S_1^{\text{exact}}$ 热启动 + 后 `450` 步学生自选 $S_1^*$ 闭环蒸馏**。
3. **`loopattn` 环境缺失 `causal_conv1d` 导致 24 层 GDN 退化为慢速 PyTorch `conv1d`**：
   - 实测 `loopattn` 中 `fla==0.5.0` 已就绪，但 `causal_conv1d` 未装（`is_fast_path_available = False`）。
   - **修复 (`v2`)**：在 Phase 0 首步补装匹配 `torch 2.7.1+cu128` 的 `causal_conv1d`（或挂载轻量 Triton 4-tap 深度因果卷积核），消除 24 层 GDN 的预填充显存膨胀与解码瓶颈。
4. **未安装的 `tree-sitter` 四语言 AST 管线与集群不存在的离线评测集**：
   - 环境无 `tree_sitter`，且 `htree` `code_task_pilot` 已证明单窗口跨文件唯一调用极其稀疏（268 仓库仅产出 32 行）；同时集群离线盘上**不存在** `FRAMES`、`MRCR v2`、`HELMET`、`GraphWalks` 与 `2Wiki-Long (64K+)`（且 `PG-19` 9 本长书来自去重后的 `train` 集 `MAIN set` 而非 `test`）。
   - **修复 (`v2`)**：`A3` 改为零外部依赖的 **Python 标准库 `ast` 仓库内调用/常量链追踪（`1,200` 行）**，差额 `1,600` 行并入 `A1` 多跳/汇合图；离线必测集严格锚定**本地已就绪资产**（`BABILong 32K–256K`、`LongBench v2`、`LongBench v1`、`MuSiQue-Long Dev`、`RULER-13`、`PG-19 MAIN 9 长书 + Test <=131K` 及 6 项短任务）。
5. **数据池行数透支与跨长度 FSDP 泡沫**：
   - `MuSiQue r7` 共 `7,514` 条，扣除闭卷命中与拼装损耗后约剩 `~6,800` 条：已将 `A2` 压至 `5,600` 行，且 `MuSiQue-Long` 评测严格使用上游 `dev` 集（与 `r7` 零交集）；
   - `ruler_r2` 含 200 条两跳题：改为在 `248K` 词表下纯单跳重新生成 `A4`；
   - `retention_r1` 去污后仅剩 `420` 条 `32K` 行：明确从 `source_docs.jsonl` 新切 `>= 600` 条并通过门 2 Shingle 扫描；Stage 1b (`128K`) 严禁混抽 `32K` 的 `R2` 行；Stage 2 步数定为 `650` 步（`20,800` 行 = 严格 `1.0` epoch），`P2-0` 定为 `240` 步（`2,400` 行 = 严格 `1.0` epoch）。
6. **`T=3` 预算口径冲突（`768` vs `512`）**：
   - 初稿将 `T=3` 训成 `(256, 256, 256) = 768`，比 `1R-QSA (512)` 多读 `50%` KV，同表对比会被审稿人一票否决。
   - **修复 (`v2`)**：训练期 `20% T=3` 对半拆为 **`10%` 严格等总预算 `(256, 128, 128) = 512`**（用于同预算主表/消融公平对比）+ **`10%` 恒定单轮预算 `(256, 256, 256) = 768`**（仅用于 Fig 6 测试时算力扩展曲线，双轨分画）。
7. **参数量、词元数与学习率衔接修正**：
   - 8 层 `r=128` 桥接精确参数量为 **`+11.01M` (`0.26%`)**（非 `+12.1M`）；Stage 3 词元数为 **`0.15B` (`146.8M`)**（非 `0.19B`）；Stage 1a 与 1b 合并为**单条连续 WSD 学习率曲线**（避免 `htree` 曾踩过的二次预热损耗）。
8. **消除 `"Answer: "` 前缀模板泄漏矛盾**：
   - `htree` `docs/73` 实测监督 `"Answer: "` 前缀会导致 `GSM8K` 出现 `33%–50%` 模板泄漏。`v2` 统一将格式提示放在用户 `Prompt` 侧，`A1–A4` 标签直接监督纯 `<val><|im_end|>`。

---

## 三、战略与排期修正（已在 `v2` 落实）
1. **修正违反 `P0.0/P0.2` 事实的 `4L-Loop` 回退选层与缺失基线**：`P0.0` 实测 `L27, L31` 门控与输出范数比中层高 `4–7×`、是核心读出层，绝不可盲目砍掉！若触发减半远程 KV 支线，改为对比保留深层读出的 `{L15, L19, L23, L31}`，且**强制同场补跑等 KV 显存的 `4L 1-round QSA` 对照**。
2. **排期与算力账实事求是（拒绝虚假乐观）**：`P2-0`（含环境检查、4 臂 × 240 步与评测）如实预算为 **`~4.5 h`（5×H200）**；三大自定义核开发与 Oracle 验证预算为 **`3–4 天`**；全量主表（核心臂双种子 + 次要基线/消融单种子）8 卡训练预算如实定为 **`~3.5–4.0 节点·天`（`84–96 h`）**。
