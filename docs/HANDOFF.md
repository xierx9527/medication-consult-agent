# 接续开发交接单（Handoff）

> 快照日期：2026-12-30（UTC+8）。本文件以仓库为唯一事实来源；如果提交时间与此处不一致，以 `git log` 和测试结果为准。
> 交接单最初基于同步点 `837e585` 创建；其后包含交接文档、README 产品化等提交，最新提交和推送状态以 `git log` / `origin/main` 为准。

## 1. 一句话状态

**Day 1 的“数据 + RAG 语料 + 检索抽查 + 可演示骨架”已经完成并推送到 GitHub；真实对话模型、语义嵌入模型接口、Day 4 真模型联调、Day 5 的 30 条验收题、Day 6 的正式三份文档和答辩材料尚未完成。**

用户明确要求按阶段推进、逐步提交 GitHub；不要因为仓库里已经有 UI、工具、Dockerfile，就把后续阶段算作完成。

> README.md 已定位为 v0.1 产品文档，不再写每日开发步骤或交接提示；过程性信息只保留在 AGENTS.md 与本文件，请不要再把阶段说明放回 README。

## 2. 当前已验证的状态

| 项目 | 状态 |
|---|---|
| 远端/分支 | `origin` → `https://github.com/xierx9527/medication-consult-agent.git`，`main` 跟踪 `origin/main` |
| 已验证 CI 基线 | 2026-12-30，提交 `837e585`：GitHub Actions `ci` 运行 `52713632485`，`test` 与 `docker-config` 两个 job 均成功；后续纯文档提交的 CI 以 Actions 页面为准 |
| 说明书 | 37 份**具体产品**：34 份公开接口来源 + 3 份药企官网手工录入 |
| 字段 | 适应证、用法用量、禁忌、注意事项、相互作用、特殊人群、贮藏；另有成份/不良反应/药物过量等 |
| 切块 | 739 个；每个切块有稳定 `chunk_id`，最大约 420 字符 |
| 向量检索 | 本地 384 维 hashing embedding + BM25；Qdrant REST 适配与 compose 已配置 |
| 相互作用规则 | 32 条；证据逐字校验 warning = 0 |
| 工具 | 必需五个已实现（药品检索/知识库检索/相互作用校验/剂量单位换算/服药提醒）+ 额外药品详情查询 |
| 演示脚本 | 三条主线通过自动化测试，并用真实浏览器手动走过 UI |
| 测试 | 50 个 `unittest` 全过；`scripts/audit_retrieval.py` 5 个抽查场景通过 |
| Docker | CI 镜像构建成功、compose 配置校验通过；**本机没有运行 Docker daemon，尚未真实执行 `docker compose up --build` 和真实 Qdrant 联调** |
| 人工复核 | 尚未完成；不能声称版本已获 NMPA 实时确认 |

## 3. 当前完成的详细内容

### 3.1 数据与规则

- 34 份公开接口来源：`data/raw/swin/*.json`（保留原始快照与采集元数据），清单在 `data/sources/swin_labels.json`。
- 3 份药企官网手工录入：`data/sources/official_labels/`：
  - 对乙酰氨基酚片（成都通德，国药准字H51021207，2025-11-10）
  - 阿司匹林肠溶片（江苏万高，国药准字H20243166，2024-03-12）
  - 华法林钠片（河南中杰，国药准字H19993692，2026-05-15）
- 3 个公开接口候选因不完整被排除：`100002116` 琥珀酸美托洛尔缓释片（缺贮藏字段）、`15361` 硝酸甘油片（缺版本日期）、`100001171` 吸入用硫酸沙丁胺醇溶液（缺版本日期）。不要未经补充就直接加入。
- 10 份原本没有单列特殊人群章节的说明书，在 `data/curated/population_notes.json` 中从同一说明书原文补充摘录；`heading` 标明“摘自……”。测试会核对摘录句子逐字存在于同一说明书。
- 32 条交互规则在 `data/curated/interaction_table.json`；`severity` 为项目分级（`avoid` / `major` / `moderate`），不是官方 DDI 分级。运行时还会扫描说明书相互作用字段，未命中只报 `not_found`。
- 药品别名、项目风险标签（`antibiotic` / `psychotropic` / `cardiovascular` 等）和未收录名称屏蔽表在 `data/curated/drug_catalog.json`。
- 数据完整性和证据校验测试在 `tests/test_data_quality.py`、`tests/test_interactions.py`。

### 3.2 RAG 与检索

- 入口：`src/medagent/knowledge.py`、`chunking.py`、`embeddings.py`、`vectorstore.py`。
- 混合检索 = BM25 + hashing embedding，按药品/章节过滤；编排器按意图路由到章节（如用法用量只查 `dosage`）。
- 引文包含：切块原文、章节、通用名/商品名、规格、厂家/持有人、批准文号、版本日期、来源 URL、采集时间、原始快照路径（公开接口来源）。
- Qdrant：`vectorstore.py` 通过 Qdrant REST `/collections`、`/points`、`/points/search` 读写；`compose.yaml` 用 `qdrant/qdrant:v1.15.1`。`tests/test_qdrant_adapter.py` 用进程内假 Qdrant 服务验证集合创建、upsert、过滤检索和故障回退。
- 真实 Qdrant 联调待办：启动 Docker Desktop → `docker compose up --build` → 查 `/api/stats` 的 `vector_backend` 应为 `qdrant`。

### 3.3 编排、护栏与工具

- `src/medagent/orchestrator.py`：安全筛查 → 药名识别 → 意图 → 检索 → 相互作用校验 → 服用间隔/注意事项 → 高风险提示 → 引文绑定。返回 `answer.blocks`（`label_fact`/`general_reminder`/`seek_care`/`interaction_check`/`interval_guidance`/`kb_note`/`refusal`/`emergency`/`action` 等）和 `trace`。
- `src/medagent/guardrails.py`：急症/过量/自伤识别、剂量调整与补服拒答、意图识别、提醒时间提取；`entities.py`：剂型保护和上下文指代。
- 三类强制升级药物：`antibiotic`、`psychotropic`、`cardiovascular`。急症模式优先返回急救提示，不给说明书事实或剂量。
- “这个药/它”按上一轮最后提到的具体产品解析；“布洛芬片”会报告未收录，不会套用布洛芬缓释胶囊；复方（如阿莫西林克拉维酸钾）先屏蔽再匹配。
- 儿童/特殊人群措辞：`POPULATION_RE` 已覆盖“儿童、孩子、小朋友、幼儿、小儿、新生儿”等；输入“孩子发烧能吃阿莫西林吗”会走 population 检索并追加抗菌药 `seek_care`，`tests/test_orchestrator.py` 有回归断言。
- 工具 API：`drug_search`、`knowledge_base_search`、`drug_label_lookup`、`interaction_check`、`dose_unit_convert`、`medication_reminder`。后两者只做单位换算/按用户明确时间提醒，不给剂量或推断服药时间。
- 提醒使用 SQLite `var/medagent.db`；浏览器通知要求页面保持打开并有权限。未实现服务端推送/短信/微信、漏服打卡。

### 3.4 界面与部署

- 标准库 HTTP 服务 + 无构建静态前端：`src/medagent/server.py`、`src/medagent/static/`。界面截图：`docs/ui-preview.png`。
- 本机运行：`python run.py` → http://127.0.0.1:8000（Python 3.11+，**无需 pip install**；开发机 3.11，CI 3.12）。
- API 路由：`/api/health`、`/api/stats`、`/api/drugs`、`/api/drugs/{id}`、`/api/search`、`/api/chat`、`/api/tools`、`/api/tools/convert`、`/api/interactions`、`/api/reminders`、`/api/reminders/due`。
- 部署：`Dockerfile`（`python:3.12-slim`，非 root，无 pip 安装）、`compose.yaml`（app + Qdrant）、`.dockerignore`、`.env.example`、`.github/workflows/ci.yml`。
- **当前不使用任何 LLM、没有真实外部对话/嵌入 API、没有 API key。** 当前回答是确定性模板 + 检索证据，不是自由生成。

## 4. 尚未完成 / 下一步优先级

### 阶段 B（用户列出的“后续 1”，下一步建议先做）

目标（用户原话）：“配置对话与嵌入模型接口，完成药品检索、知识库检索、配伍禁忌校验、剂量单位换算、服药提醒五个工具；实现‘识别药名→检索说明书→禁忌校验→注意事项→必要时就医’主线与安全护栏，跑通三条演示脚本。”

当前已有的基础：五个必需工具、编排主线、护栏和三条脚本的可运行确定性版本已存在；**缺的是真实对话模型接口、真实嵌入模型接口和正式联调/验收**。

开始前先向用户确认：

1. 用哪个对话模型/嵌入模型服务和 base URL？是否 OpenAI 兼容？密钥由谁提供、放在哪个环境变量？
2. 允许把用户问题、说明书片段发送给外部模型服务吗？有哪些隐私/合规要求？成本上限？
3. LLM 的职责：只做意图识别/工具选择，还是也生成最终文字？建议最终答案仍由受控模板生成，LLM 不直接改写 `label_fact`/引文；无论哪种方案必须保留护栏与引用验证。

建议实现顺序与验收：

1. 抽象 `ChatModel`/`EmbeddingProvider` 接口 + 配置（base URL/model/key/超时/重试，仅在 `.env`，不提交密钥）；无配置时保持现有确定性运行。
2. 嵌入模型：批量、维度校验、失败回退到本地 hashing 或明确报错；Qdrant collection 名与维度随模型版本更新；有使用假服务的测试。
3. 对话模型：若调用工具，工具调用轨迹写入 `trace`；若生成文本，必须实现“证据绑定/引用检查/拒答优先级不变/高风险词表到 `seek_care` 的硬校验”。先确认风险再实现。
4. 跑通三条演示脚本 + 五工具 + 新测试；真实外部服务不可用时 CI 不依赖它（使用 mock）。
5. 更新 README/HANDOFF，提交并推送。

### 阶段 C（第 4 天）

“完成 Agent、RAG、模型服务联调，验证三条演示脚本、五个工具和安全护栏。” 需要真实模型/服务配置；优先完成真实 Qdrant + Docker Desktop 的 `docker compose up --build` 验证。

### 阶段 D（第 5 天）

“用 30 条测试问题检查字段完整、厂家版本、引用、禁忌分级、特殊人群、换算与拒答。” 现有 50 个工程测试、5 个检索抽查，以及 `docs/test-cases-v0.1.xlsx` 的 45 条功能测试用例（44 条通过、1 条 Docker/Qdrant 真实容器联调待执行）。这**还不等于**用户要求的第 5 天 30 条验收题集：下一步需要确认是否直接以该工作簿为基础筛选/重排 30 条，或另建 `data/eval/` 题集（含预期命中/预期拒答/预期出处、自动 runner + 人工可读结果）。覆盖至少：字段完整与厂家/版本、引用忠实、交互烈度分级（avoid/major/moderate）、特殊人群、mg↔mL 等非法换算、单位换算正确、剂量加倍/补服拒答、高风险升级、未收录/错剂型。

### 阶段 E（第 6 天）

“整理三份文档、演示脚本和答辩材料。” 当前有 README、SAFETY、DATA_PIPELINE、DATA_SOURCES、HANDOFF，但**尚未按用户要求整理成正式三份文档**；需要先向用户确认三份文档的用途/标题（如产品与需求、技术架构与数据、测试与安全评估），再制作演示脚本和答辩 PPT/讲稿。不要直接把现有 README 当三份文档交付。

## 5. 关键命令与环境

```powershell
# 本地启动（默认 http://127.0.0.1:8000；会占用当前进程）
python run.py

# 测试与检索抽查
python -m unittest discover -s tests -v
python scripts\audit_retrieval.py

# 重新构建结构化数据（修改 data/sources 或 data/curated 后）
python scripts\build_labels.py

# 可选抓取公开说明书（有速率限制，尊重 Retry-After）
python scripts\fetch_swin_labels.py --delay 9

# Compose
docker compose config --quiet
docker compose up --build
```

### 环境坑（已确认）

- 本机 Git 的全局默认 schannel 访问 GitHub 失败（`SEC_E_NO_CREDENTIALS`）；仓库本地配置已设 `http.proxy=http://127.0.0.1:12000`、`http.sslBackend=openssl`，可正常 fetch/push。
- Git Credential Manager 已登录 `xierx9527`。在 DSH 普通沙箱中推 GitHub 时，Git 凭据助手可能因权限被拦截；使用更宽执行权限重试 `git push` 即可。不要把 token 写进回复、文件或命令历史。
- 全局 `C:/Users/HP/.gitconfig` 设置了 `http.sslVerify=false`，这是 GCM 的 TLS 警告来源；不要在未征得用户同意时改全局配置。
- 本机 Docker Desktop 未启动；`docker compose config` 可跑，`docker compose up` 尚未验证。
- 界面细节修复备忘：长答案自动滚动到回答顶部；药品详情模态框使用显式 `top/right/bottom/left:0`（`inset:0` 在旧 Chromium 下曾导致定位异常）。
- PyCharm 打开项目后会生成 `.venv/`、`.idea/` 和临时 `pip-*` 目录；`requirements.txt` 没有第三方包，虚拟环境为空也能运行。上述目录已在 `.gitignore` / `.dockerignore` 中忽略；根目录若出现随机 `tmp*` 锁文件，通常是 PyCharm 正在安装/初始化，等它结束后再清理，不要提交。

## 6. 建议留给用户的新会话模板

```text
继续开发 D:\medication-consult-agent。
先不要改代码：阅读根目录 AGENTS.md、docs/HANDOFF.md、README.md，运行 git status 和测试/检索抽查，然后先用不超过 10 行总结：当前完成状态、未完成项、你建议的下一步。
本次只做阶段【填写：后续1 / 第4天 / 第5天 / 第6天】中的【填写具体范围】，验收标准是【填写】。
保持现有安全护栏和引用约束；每完成一小步就测试、提交并推送到 origin main；结束时更新 docs/HANDOFF.md。
```

如果仍在本会话内但感觉上下文快满：直接说“**请更新 docs/HANDOFF.md、提交并推送，然后给我新会话的续接提示**”。新会话按上面的模板开始即可。

## 7. 下一位助手的第一项建议

在得到用户确认前，不要直接接真实 LLM/外部 embedding。先跑：

```powershell
git status --short --branch
git log --oneline -5
python -m unittest discover -s tests -v
python scripts\audit_retrieval.py
```

确认 50 tests、audit PASS 后，向用户确认：下一步是做阶段 B 的真实模型接口，还是先做 Docker/Qdrant 实测或 Day 5 的 30 题验收集。
