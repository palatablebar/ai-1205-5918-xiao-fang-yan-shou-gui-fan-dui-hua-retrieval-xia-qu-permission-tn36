# 技术规格说明书 · `fire_code_rag`

## 1. 系统架构与有向无环依赖（DAG）

系统由 `core/fire_wal_store.py` 与 7 个物理隔离的领域子包组成，依赖关系为严格 DAG：

1. `fire_dialog_rewriter`（仅依赖标准库）：多轮建筑属性继承与全角/Emoji/组合字符 UTF-8 字节偏移对齐。
2. `district_acl_pruner`（依赖 `core`）：支队/大队辖区及涉密等级前置裁剪与 `config_hash` 绑定缓存。
3. `code_revision_chain`（依赖 `core`）：半开区间 `[eff_from, eff_to)` 裁决、重叠窗口检测与时间线缓存。
4. `clause_hybrid_retriever`（依赖 `core`、前三者公开 `contracts`）：稀疏 BM25 + 32 维语义余弦打分、max-shift Softmax、空集合安全返回与自由能 OOD 拒识。
5. `citation_grounding_check`（依赖 `core`、修订链与检索 `contracts`）：逐句引文 span 与字节偏移精确核查。
6. `fire_rag_transcript`（依赖 `core` 及上游 `contracts`）：多阶段 `config_hash` 校验、SQLite 持久化与 `tempfile + os.replace` 原子 JSON 导出。
7. `fire_corpus_version_db`（依赖 `core` 及 `district_acl_pruner`、`code_revision_chain`、`fire_rag_transcript` 公开 `service`）：SQLite WAL `BEGIN IMMEDIATE` 乐观锁修订/废止/回退及 `config_hash` 广播。

## 2. 数学公式与数值容限

- **Max-shift Softmax 与 LogSumExp**：
  给定温度 $T > 0$ 与打分向量 $z \in \mathbb{R}^N$：
  $$m = \max_i (z_i / T), \quad \text{LSE}(z/T) = m + \ln \sum_{i=1}^N e^{z_i / T - m}, \quad P_i = \frac{e^{z_i / T - m}}{\sum_{j=1}^N e^{z_j / T - m}}$$
  相对 50 位 `Decimal` 高精度参考实现的最大绝对误差容限：$\le 10^{-6}$。
- **归一化自由能 OOD 门限**：
  $$E_{\text{norm}}(x) = -T \left(\text{LSE}(z/T) - \ln N\right)$$
  当 $E_{\text{norm}}(x) > 0.45$ 且最大稀疏/语义对齐度 $< 0.40$ 时，触发 `OOD_OUT_OF_DOMAIN` 拒识。
- **期望校准误差（ECE）**：按 10 个等宽置信度分桶统计加权平均 $|\text{acc}(B_m) - \text{conf}(B_m)|$，空桶自动跳过。

## 3. 状态迁移与版本广播机制

1. 语料库在 `corpus_meta` 表维护单调递增 `revision` 与 24 位十六进制 SHA-256 `config_hash`。
2. 任何 `REVISE`、`REVOKE`、`ROLLBACK` 操作必须在 `BEGIN IMMEDIATE` 事务内校验 `expected_revision == current_revision`，否则回滚并返回 `409 STALE_REVISION_CONFLICT`。
3. 提交成功后立即调用下游三模块的 `on_corpus_config_updated(to_revision, new_config_hash)` 使旧缓存失效，并在后续请求中校验 `expected_config_hash` 一致性。

## 4. 退化原因码表

| 原因码 | HTTP 状态 | 触发条件 |
|---|---:|---|
| `OK` | 200 | 检索、核查与台账记录正常完成 |
| `EMPTY_AUTHORIZED_CORPUS` | 200 | 前置 ACL 或生效窗口裁剪后无可用在效条文 |
| `OOD_OUT_OF_DOMAIN` | 200 | 提问超出消防验收规范范围触发自由能拒识 |
| `STALE_REVISION_CONFLICT` | 409 | 修订/废止/回退提交的 `expected_revision` 落后于库内版本 |
| `STALE_CONFIG_HASH_MISMATCH` | 409 | 调用方或中间阶段持有的 `config_hash` 与当前激活版本不一致 |
| `REVISION_INTERVAL_OVERLAP` | 409 | 同条款号版本存在生效区间 `[eff_from, eff_to)` 重叠 |
| `GROUNDING_REVOKED_CLAUSE_CITED` | 200 | 核查单引用了已废止或已替代条文 |
| `GROUNDING_SPAN_MISMATCH` | 200 | 核查单引文片段或字节偏移与原文不一致 |

## 5. 复合问询核查单契约（双问点覆盖与分号例外保全）

1. **问点分解**：改写阶段在 NFKC 归一化文本上分解 `QuestionPoint`。强连接词 `以及/并且/而且/同时/另外/还有` 必拆；弱连接词 `和/与/及/、` 仅当两侧命中互不相交的具体主题轴（`AREA_LIMIT/ELEVATOR/ELEVATOR_LOAD/EXIT_DISTANCE/GARAGE/FACTORY/...`）时拆分，故 `一、二级耐火等级` 这类等级枚举不会被切碎；条件/限定短句合并回相邻问点；含 `加倍/增加N倍` 的问句保持单问点以保全条件链。
2. **上下文边界**：当前轮相对累计上下文出现建筑部位族切换（如 `一类高层公共建筑/地上` → `地下车库/地下`）或 `地上↔地下` 轴翻转时，`ContextBoundary.switched=true`，边界有效上下文 `effective_context` 丢弃未在新轮重述的 `building_height_m`、`fire_resistance_grade`、`has_sprinkler`、`building_category`；每问点召回查询只使用边界有效上下文，累计 `context` 仅作审计保留。
3. **覆盖优先排序**：`ClauseHybridRetrieverService.retrieve_composite` 对每个问点以同一 ACL/生效集合独立检索 `top_k`；`merge_coverage_candidates` 先按问点顺序保留各问点 Top1（覆盖通道路由），再按 `(raw_logit, calibrated_prob)` 填充去重，保证次要问点不因全局排序失真出局。
4. **分号段与取舍**：`segment_clause_text` 以 `。`/`；` 切分并保留分隔符，每段携带 `[char_start,char_end)` 与 `[byte_start,byte_end)`。每问点在其召回首位（首个过相关性阈值）候选条款内选取直接作答的最小段作为 `PRIMARY`；信号命中自喷/加倍时显式补选分号后例外/加倍段（`SEMICOLON_EXCEPTION`）；`DOUBLING` 意图由 `build_doubling_condition_span` 向左合并相邻的耐火等级/基数限定段，形成一条连续、字节对齐的条件保全引文（须同时包含加倍条件与 `一、二级` 耐火等级限定）。
5. **核查单结构与核验**：响应 `payload.checklist`（及顶层 `checklist`）含 `points[].status ∈ {COVERED, NO_EVIDENCE, OOD_REJECTED, EMPTY_CORPUS}`、`clause_ids`、`retrieved_clause_ids`、`citation_sentence_indexes` 与 `coverage_complete`；`payload.grounding.memo_sentences` 每条带 `question_point_id/quote_role/segment_indexes` 与真实 span。所有引文必须通过既有 `audit_memo_sentences` 的字符切片与 UTF-8 字节切片双路精确比对，`grounded_pass=true` 且 `revoked_citation_count=0`。
