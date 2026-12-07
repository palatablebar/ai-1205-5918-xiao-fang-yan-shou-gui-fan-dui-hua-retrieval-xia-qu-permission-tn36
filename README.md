> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 消防验收规范对话检索与辖区权限版本失效 (`fire_code_rag`)

基于 Python 3.11 纯标准库实现的消防监督验收多轮对话检索与规范版本治理系统。系统在召回前强制执行支队/大队辖区及涉密等级 ACL 裁剪，结合半开生效区间 `[eff_from, eff_to)` 过滤废止与替代条文，通过混合打分、自由能 OOD 拒识及逐句精确 span 核查生成可溯源核查依据单，并以 SQLite WAL 乐观锁与 `config_hash` 广播保证跨模块版本一致性。

## 核心子系统（7 个独立子包）

1. `fire_dialog_rewriter`：多轮建筑分类、耐火等级、建筑高度指代消解改写，维护全角/Emoji/组合字符到原文 UTF-8 字节偏移的精确映射；并将复合问询按显式连接词与主题轴拆分为双问点，在追问切换建筑部位（如地上高层公建→地下车库）时建立新上下文边界，丢弃旧建筑高度等陈旧槽位后重算每问点召回。
2. `district_acl_pruner`：在检索之前按支队/大队辖区和涉密级别完成前置 ACL 裁剪，缓存绑定语料 `config_hash`。
3. `code_revision_chain`：按半开区间 `[eff_from, eff_to)` 解析规范修订链，检测重叠生效区间冲突并隔离废止条文。
4. `clause_hybrid_retriever`：稀疏条文号+BM25 与 32 维语义余弦混合检索，含 max-shift Softmax、空授权集合安全返回与归一化自由能 OOD 拒识；`retrieve_composite` 对每个问点独立召回并做覆盖优先合并，保证次要问点的首位条文不被全局排序淹没。
5. `citation_grounding_check`：按 `。`/`；` 将条文切分为带真实字符与 UTF-8 字节偏移的原子段，逐问点选取最小可答 span（含分号后的例外/加倍段），对自喷面积加倍等意图组装“加倍条件＋耐火等级限定”的连续条件保全引文，并合成逐句精确 span 核查的核查依据单，保证零引用作废条文、每句引文与原文字节对齐。
6. `fire_corpus_version_db`：基于 SQLite WAL `BEGIN IMMEDIATE` 乐观锁处理条文修订、废止与回退，并向下游三模块广播 `config_hash`。
7. `fire_rag_transcript`：组装跨阶段核查依据单与权限裁剪审计台账（含 `checklist` 双问点覆盖结构与每问点召回明细），持久化至 SQLite 并支持 `tempfile + os.replace` 原子 JSON 导出。

### 复合问询核查单的取舍规则

- **先拆问点，再分别召回**：`以及/并且/同时/另外/还有` 等强连接词必拆；`和/与/及/、` 仅在两侧命中不同具体主题轴时拆分（因此“一、二级耐火等级”不会被切碎）；条件/限定短句合并回相邻问点。
- **排序防失真**：每问点独立走混合检索；覆盖合并先保留各问点 Top1，再按全局分数填充，核查单按问点分组输出 `checklist.points` 与带 `question_point_id`/`quote_role` 的 `memo_sentences`。
- **引文篇幅取舍**：每问点只取直接作答的最小原子段；分号后的例外/加倍段以独立紧凑引文（`SEMICOLON_EXCEPTION`）补充；只有当加倍规则缺少基数或耐火等级限定时，才向左合并相邻限定段形成一条 `DOUBLING_CONDITION` 连续引文（如 GB55037-2022-4.1.4 的“一、二级……2500平方米；设置自动灭火系统时，可按规定增加1.0倍。”）。
- **部位切换边界**：当前轮出现新建筑部位族或 `地上↔地下` 轴切换时，旧 `building_height_m`/`fire_resistance_grade`/`has_sprinkler` 除非在新轮重述否则不进入新查询前缀；累计上下文仍保留在 `rewrite.context` 供审计，召回使用 `rewrite.effective_context`。

## 快速运行（零第三方依赖）

### 1. 运行全量单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. CLI 子命令

```bash
# 正常多轮验收对话演示（输出 JSON）
PYTHONPATH=src python3 -m fire_code_rag.cli demo

# 脏数据与边界退化场景演示（输出 JSON）
PYTHONPATH=src python3 -m fire_code_rag.cli degraded

# 单次消防条文问询
PYTHONPATH=src python3 -m fire_code_rag.cli ask-code \
  --query "请核查该建筑地上防火分区最大允许建筑面积" \
  --history-json '["正在验收西湖区某58米一级耐火等级一类高层公共建筑，地上已设自动喷水灭火系统。"]' \
  --brigade HZ-ZHIDUI-01 --battalion XH-DADUI-01 --role FIELD_INSPECTOR

# 乐观锁废止条文
PYTHONPATH=src python3 -m fire_code_rag.cli revoke-clause \
  --clause-id GB55037-2022-7.1.4 --expected-revision 1
```

### 3. 启动标准库 HTTP API 服务

```bash
PYTHONPATH=src python3 -m fire_code_rag.server --host 0.0.0.0 --port 8000
```

或使用容器编排启动（映射宿主机端口 `18718`）：

```bash
docker compose up --build
```

主要接口：
- `GET /healthz`：健康检查与当前激活 `revision` / `config_hash`
- `GET /routes`：路由清单
- `POST /api/v1/fire-rag/ask`：多轮消防规范检索与核查依据单生成
- `POST /api/v1/fire-rag/corpus/revise`：乐观锁条文修订/废止并广播 `config_hash`
- `POST /api/v1/fire-rag/corpus/rollback`：乐观锁回退至历史版本快照
- `GET /api/v1/fire-rag/transcripts/recent`：查询最近核查依据单审计台账

## 详细设计文档

- [技术规格说明书](docs/SPEC.md)
- `docs/ARCHITECTURE.md`：子系统边界、关键工程约束与回归测试索引。
- [数据字典](docs/DATA-DICTIONARY.md)
