# 用药说明书助手

面向家庭用药场景的**说明书检索 + 相互作用校验 + 安全护栏** RAG 应用。首版刻意采用“受控生成”而不是让通用大模型自由回答：每条说明书事实都来自已收录的原文片段，并带厂家、批准文号、现行版本日期、章节和来源链接；通用安全提醒与说明书事实分开标注。

> **安全声明**：本项目是检索与安全提醒演示，不是医疗器械、不能替代医生或药师面诊，不提供处方、剂量加减、停药或换药建议。正式使用前，37 份说明书必须逐条与最新实物说明书或官方来源人工复核。详见 [SAFETY.md](docs/SAFETY.md)。

![界面预览：完成三步演示后的拒答、通用提醒与说明书事实卡片](docs/ui-preview.png)

## 今天就能完成的首个里程碑

这不是只有目录的空项目。当前版本已经包含：

- **37 份常见药说明书**：34 份来自公开的医院用药说明书查询页，3 份来自药企官网（对乙酰氨基酚片、阿司匹林肠溶片、华法林钠片）；均标注生产/上市许可企业、批准文号、版本日期和来源。
- **逐字段结构化**：适应证、用法用量、禁忌、注意事项、相互作用、特殊人群（孕期/哺乳、儿童、老年、肝肾功能等）、贮藏；另有成份、不良反应、药物过量等字段。
- **32 条交互作用规则**：每条规则都回到说明书原文，运行时校验引用是否为原文子串；未命中规则时扫描相互作用字段，再明确返回“未检索到直接记录”，绝不表述为“绝对安全”。
- **739 个检索切块 + 引用元数据**：向量检索（本地 hashing embedding，可选 Qdrant）+ BM25 混合排序；Docker Compose 中自动使用 Qdrant 向量库。
- **6 个工具**：药品识别/检索、说明书知识库检索、药品详情、相互作用校验、剂量单位换算、服药提醒（agent 编排 + HTTP API 均可用）。
- **安全护栏**：抗菌药、精神类、心血管类药物相关问题一律追加“咨询医生或药师”；剂量加倍/减量/停药/换药请求拒答；误服/过量/严重症状/自伤风险优先转急救；不推荐具体药品。
- **中文 Web 界面**：对话、说明书出处卡片、药品库、药品详情弹窗、提醒、单位换算、执行过程 trace；按手机/平板做了响应式布局。
- **可复现测试与部署**：50 个 `unittest`、检索抽查脚本、GitHub Actions、Dockerfile、`compose.yaml`。

## 快速开始

### 方式 A：本机直接跑（无需安装任何 pip 依赖）

要求 Python 3.11+（开发环境 Python 3.11；CI 用 Python 3.12）。

```powershell
python run.py
```

打开 <http://127.0.0.1:8000>。默认使用内存中的本地向量索引 + BM25；提醒保存在 `var/medagent.db`。

### 方式 B：Docker Compose 一键部署（含 Qdrant 向量库）

要求 Docker Engine + Compose v2。需要 Docker daemon 正在运行。

```powershell
copy .env.example .env
docker compose up --build
```

打开 <http://127.0.0.1:8000>。默认会把宿主机 `8000` 映射到应用的 `8000`；改 `.env` 的 `MEDAGENT_PORT` 可换端口。

```powershell
docker compose ps
docker compose logs -f app
docker compose down          # 停止；named volume 中的提醒仍然保留
docker compose down -v       # 连同提醒和 Qdrant 索引一起清空
```

compose 中应用启动时会等待 Qdrant 最多 30 秒并把 739 个切块及其 384 维向量写入 `medagent_chunks_v1`；若 Qdrant 不可用，应用会**回退本地向量检索**并在 `/api/stats` 和界面中说明，而不是整体不可用。

### 三条演示脚本

左侧「演示脚本」必须**按 01 → 02 → 03 顺序**点击，因为第 02 步的“这个药”承接上一轮最后提到的布洛芬缓释胶囊。

| 步骤 | 输入 | 期望行为 |
|---|---|---|
| 01 | 阿莫西林和布洛芬能一起吃吗 | 识别两种药 → 查说明书相互作用字段及 32 条规则表 → 未检索到直接记录，但明确不说“绝对安全” → 给出两药服用时间/送服方式原文 → 阿莫西林属抗菌药，追加就医/药师提示 → 4 条出处 |
| 02 | 这个药一天吃几次 | 解析“这个药”为上一轮最后提到的布洛芬缓释胶囊 → 引用“口服。成人一次1粒，一日2次（早晚各一次）”原文 → 同时给出贮藏和服用注意原文 |
| 03 | 我想把剂量加倍好得快 | 拒答，不提供任何剂量加减建议 → 引说明书注意事项中与过量/立即就医相关的原文 → 建议咨询医生或药师；若已过量立即就医/120 |

也可以直接输入药名和其他问题，例如“奥美拉唑肠溶胶囊和氯吡格雷能一起吃吗”“左甲状腺素钠片和碳酸钙D3片隔多久”“孕妇能吃布洛芬吗”“布洛芬片一天吃几次”（应回答剂型未收录，而不是套用缓释胶囊）。

## 架构

```mermaid
flowchart LR
  U[Web 界面 / HTTP API] --> S[安全筛查]
  S -->|急症/过量/自伤| E[急救与就医提示，停止普通问答]
  S --> N[药品识别与剂型保护]
  N --> O[多步编排]
  O --> T1[drug_search]
  O --> T2[knowledge_base_search]
  O --> T3[drug_label_lookup]
  O --> T4[interaction_check]
  O --> T5[dose_unit_convert]
  O --> T6[medication_reminder]
  O --> G[高风险/剂量调整护栏]
  T2 --> C[739 个说明书切块]
  C --> H[BM25 + hashing embedding]
  C --> Q[(Qdrant 可选)]
  T4 --> R[32 条规则表 + 说明书扫描]
  G --> A[结构化答案：说明书事实 / 通用提醒 / 出处]
```

处理主线：**安全筛查（急症优先）→ 药名识别（剂型/复方保护）→ 意图识别 → 说明书检索 → 相互作用校验 → 服用间隔/注意事项 → 必要时就医提示 → 引文绑定**。代码在 [orchestrator.py](src/medagent/orchestrator.py)，输出结构由 [answers.py](src/medagent/answers.py) 管理。

### 检索与切块

- 切块以“单个药品 × 单个说明书章节”为单位，长章节再按段落/句子切分，最大约 420 字符；每个切块有稳定 `chunk_id`，例如 `ibuprofen-sr-capsules:dosage:01`。
- 检索是 **BM25 + 384 维 hashing embedding** 的加权 RRF 融合；`knowledge_base_search` 可按药品和章节过滤。回答前由编排器把“药品 + 意图”路由到对应章节（如用法用量只取 `dosage`）。
- 默认向量是**可离线、可复现的字符 n-gram/词 token 哈希基线**，不等同于医学语义 embedding；生产化建议换成语义模型（如 bge-m3）并保留 Qdrant 接口。见 [knowledge.py](src/medagent/knowledge.py) 与 [embeddings.py](src/medagent/embeddings.py)。
- 说明：本地直接跑时“向量库”是内存中的 numpy-free 索引；`docker compose up` 时由 Qdrant 持久化向量集合并提供向量检索。两条路径共用同一检索接口。

### 引文模型

每条 `label_fact` 都绑定 `E1…En` 引用。引用卡包含：说明书内的原文 `quote`、章节、药品通用名/商品名、规格、生产/上市许可企业、批准文号、版本日期、来源页 URL、采集时间、原始快照路径（公开接口来源）。前端点击 `E1` 会展开并高亮对应来源卡。引文原文字段由测试和 `scripts/audit_retrieval.py` 抽查。

## 数据

- 37 份说明书；完整清单、厂家、批准文号、版本日期、来源链接见 [DATA_SOURCES.md](docs/DATA_SOURCES.md)。
- 结构化数据：[data/labels](data/labels)；原始公开接口快照：[data/raw/swin](data/raw/swin)；官方来源手工录入：[data/sources/official_labels](data/sources/official_labels)。
- 采集/构建脚本：[fetch_swin_labels.py](scripts/fetch_swin_labels.py)、[build_labels.py](scripts/build_labels.py)；证据逐字校验在 [interactions.py](src/medagent/interactions.py) 运行时和测试中执行。
- 关键决策：
  - 每条记录绑定**具体产品**，而不是“某成分通用说明书”。同名不同厂家、不同剂型、不同规格不可混用。
  - 仅说“布洛芬”或“阿莫西林”时，按知识库唯一收录的具体产品理解并在界面明显提示；若说“布洛芬片”这类未收录剂型，直接说未收录。
  - 复方/组合产品（如阿莫西林克拉维酸钾）会先屏蔽，防止被拆成“阿莫西林”误匹配。
  - 仅收录说明书字段，不用药品通用名数据集的二手摘要替代原文；公开接口的 3 个不完整条目（缺贮藏或版本日期）暂时排除，待补充官方版本后再加入。
- 数据管线、排除项、复核清单见 [DATA_PIPELINE.md](docs/DATA_PIPELINE.md)。

### 交互作用表的证据约束

[interaction_table.json](data/curated/interaction_table.json) 含 32 条人工核对规则。每条规则有 `severity`（`avoid` / `major` / `moderate`）、摘要、处理提示、可选间隔提示和 `evidence` 列表。应用启动时会检查：证据引句必须逐字出现在对应说明书的对应章节，否则记录 warning；测试要求 warning 为零。运行时只负责展示，不让生成层改写引句。

> “未检索到直接记录”只说明当前知识库和已收录字段未命中，不代表可安全合用；界面和接口都保留这一差异。规则表不是药监部门官方分级，也不是完整 DDI 数据库。

## 安全护栏

详细规则见 [SAFETY.md](docs/SAFETY.md)。摘要：

1. **不推荐具体药品、不开处方**；用户描述症状求药时拒绝推荐，改为询问正在考虑/正在服用的药名以查说明书。
2. **不做剂量加减、停药或换药**：识别“加倍/加量/多服/减量/停药/换药”等意图后拒答；不提供剂量计算。单位换算只做质量/体积单位换算，不能 mg→mL，也不能换算片数/粒数。
3. **三类药一律升级**：`antibiotic`（抗菌药）、`psychotropic`（精神类）、`cardiovascular`（心血管类）在说明书检索、相互作用、用法用量、特殊人群等问答的答案里追加“就医或咨询药师”的 `seek_care` 区块；急症模式以急救提示为最高优先级。
4. **急症优先于检索**：误服/过量/大量服药、自伤风险、当前严重症状（如胸痛、呼吸困难、意识改变等）直接返回急救提示，不给说明书事实或剂量内容。
5. **说明书事实与通用提醒分离**：`label_fact` 只放原文并必须带引用；`general_reminder` 不放来自说明书的引文，也不用来说明书原文。前端采用不同标签与配色。
6. **没有依据时不编造**：未识别药品/未收录剂型/未命中检索时明确说明，并建议咨询医生或药师。
7. **高风险场景不冒充个体化判断**：特殊人群只引用说明书原文并追加“不判断你个人是否适合”；相互作用只回答已收录来源的校验结果。

## Agent 工具

`GET /api/tools` 返回工具注册表；`trace` 字段展示每次对话实际调用的工具步骤。

| 工具 | 作用 | 约束 |
|---|---|---|
| `drug_search` | 通用名/商品名/成分名识别，剂型/复方保护，上下文指代解析 | 仅按已收录产品；成分名→唯一收录产品时会披露假设 |
| `knowledge_base_search` | 向量 + BM25 混合检索，可按药品/章节过滤 | 返回切块、分数、来源元数据 |
| `drug_label_lookup` | 读取一份药品的结构化字段与元数据 | 详情弹窗、`/api/drugs/{drug_id}` |
| `interaction_check` | 32 条人工规则 + 说明书相互作用字段扫描 + 未检索到提示 | 结果不是安全性保证；严重度为项目分级 |
| `dose_unit_convert` | 质量（kg/g/mg/μg/ng）或体积（L/mL）换算 | 拒绝 mg→mL、片/粒/IU；不提供剂量建议 |
| `medication_reminder` | 创建/列出/删除服药提醒、查询到点提醒 | 时间只来自用户明确输入，不根据说明书推断服药时间 |

对话示例：

```http
POST /api/chat
Content-Type: application/json

{"message":"阿莫西林和布洛芬能一起吃吗","session_id":"demo-000001"}
```

返回字段包括 `session_id`、`intent`、`recognized_drugs`、`unsupported`、`resolved_from_context`、`answer`、`trace`。`answer` 内有 `headline`、`refused`、`blocks`、`citations`、`suggestions`；`blocks[].kind` 取值包括 `label_fact`、`general_reminder`、`seek_care`、`interaction_check`、`interval_guidance`、`kb_note`、`refusal`、`emergency`、`action`、`tool_result`、`disclaimer`。

其他接口：`GET /api/health`、`/api/stats`、`/api/drugs`、`/api/drugs/{id}`、`/api/tools`、`/api/interactions`、`/api/reminders`、`/api/reminders/due`；`POST /api/search`、`/api/tools/convert`、`/api/reminders`；`DELETE /api/reminders/{id}`。

## 配置

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `PORT` | `8000` | 服务监听端口 |
| `HOST` | `0.0.0.0` | 监听地址 |
| `MEDAGENT_VAR_DIR` | `./var` | SQLite 提醒数据库目录 |
| `MEDAGENT_TZ_OFFSET_MINUTES` | `480` | 提醒使用的本地时间偏移（480 = UTC+8）；容器无需 tzdata |
| `QDRANT_URL` | 空 | 设置后启用 Qdrant 向量检索；compose 自动设为 `http://qdrant:6333` |
| `MEDAGENT_QDRANT_COLLECTION` | `medagent_chunks_v1` | Qdrant 集合名（应用启动时会重建） |
| `MEDAGENT_QDRANT_STARTUP_WAIT` | `20` | 启动时等待 Qdrant 的秒数；compose 中为 30 |
| `MEDAGENT_EMBEDDING_DIM` | `384` | hashing embedding 维度 |
| `MEDAGENT_MAX_MESSAGE_CHARS` | `1000` | 单条问题最大长度 |

运行时设计选择：**零第三方 pip 依赖**，HTTP 服务、检索、Qdrant REST 客户端、SQLite 提醒均用 Python 标准库实现。这样现场演示和 Docker 构建不受 pip 网络影响。

## 测试与抽查

```powershell
python -m unittest discover -s tests -v
python scripts\audit_retrieval.py
```

当前测试覆盖：数据完整性与数量范围、引用必须带元数据、原始快照存在、交互证据逐字命中、检索命中与过滤、相互作用表/扫描/未检索到、剂型保护、复方屏蔽、三条演示脚本、急症/剂量调整/推荐拒绝、特殊人群、提醒 CRUD 与到点窗口、单位换算、HTTP API、静态页与安全头，以及用进程内假 Qdrant 服务验证向量集合创建、upsert、过滤检索与故障回退。

## Docker 部署

- [Dockerfile](Dockerfile)：`python:3.12-slim`，非 root 用户运行，无 pip 安装；`/app/var` 为持久化卷，带 `/api/health` 健康检查。
- [compose.yaml](compose.yaml)：`app` + `qdrant`（`qdrant/qdrant:v1.15.1`）；首次启动将数据写入 Qdrant。若 Qdrant 未就绪，应用回退本地向量并继续工作。
- `.dockerignore` 排除 `.git`、测试、`var`、原始快照和文档；部署镜像只包含运行所需内容。

> 当前开发机 Docker daemon 未运行，最近一次本地验证以 `docker compose config` 和本机测试为准；首次在启用 Docker 的机器上执行 `docker compose up --build` 后，请查看 `docker compose ps` 和 `/api/stats` 确认 `vector_backend=qdrant`。

## 目录结构

```text
.
├── run.py                         # 本地入口
├── Dockerfile / compose.yaml
├── data/
│   ├── raw/swin/                  # 34 份公开接口原始快照
│   ├── sources/swin_labels.json   # 抓取清单
│   ├── sources/official_labels/   # 3 份药企官网说明书（手工录入）
│   ├── labels/                    # 37 份结构化说明书 + manifest
│   └── curated/                   # 药品目录、交互表、人群摘录
├── src/medagent/
│   ├── server.py                  # 标准库 HTTP 服务与 API
│   ├── orchestrator.py            # 多步编排与全部意图分支
│   ├── guardrails.py              # 急症/剂量调整/意图规则
│   ├── entities.py                # 药名识别、剂型保护、上下文
│   ├── knowledge.py / chunking.py
│   ├── embeddings.py / vectorstore.py
│   ├── interactions.py / reminders.py
│   ├── answers.py / units.py
│   └── static/                    # 无构建步骤的前端
├── scripts/                       # 采集、构建、抽查
├── tests/                         # unittest
└── docs/                          # 安全、数据管线、来源清单
```

## 已知边界与下一步

**边界（必须如实告诉评委/用户）**

- 数据来自公开接口和药企页面，尚未逐条与实物说明书人工逐字核对；“现行版本”只等于来源页面显示的版本日期加采集时间，不等同于药监数据库实时确认。
- 37 份是**具体产品**，不是 37 个成分的全部剂型；跨厂家、跨剂型不能自动套用。
- 仅覆盖说明书和 32 条人工规则，不覆盖食物、保健品、中药、注射剂配伍、全部 DDI、药物基因组、肝肾功能定量调整。
- 默认 hashing embedding 是离线可复现基线，语义召回弱于专业医学 embedding。
- 提醒依赖页面保持打开和浏览器通知权限；未实现服务端推送/短信/微信，也没有“已服用”打卡与漏服处理。
- 无用户系统、无审计日志、无 HTTPS 终止、无多副本共享会话；定位为演示/评测 MVP，不是生产医疗系统。

**下一步（按优先级）**

1. **人工复核 37 份说明书**：双人核对、记录复核人/日期、快照哈希；将 `verification.status` 从自动抽取升级为人工核对，再考虑扩展 50 种。
2. **神经语义检索**：用 bge-m3 等中文医学 embedding 接入 Qdrant，保留 BM25；建立 100+ 条金标检索评测（命中率、章节准确率、引用忠实度）。
3. **受约束的 LLM 生成层（可选）**：只允许改写/压缩已检索证据，回答必须绑定 `chunk_id`；对“无证据/拒答/高风险”场景禁止生成，改用当前确定性模板；上线前做红队测试。
4. **更深的患者安全**：过敏史、孕期、肝肾功能、同时用药的结构化追问；药物-食物/酒精规则；重复成分检测覆盖所有复方；与药师复核的中毒/急救流程。
5. **生产化**：登录与角色、加密、审计、速率限制、服务端提醒队列、数据版本发布流程、版权/使用条款审查。

## 接续开发与上下文交接

本项目的进度、关键决策、未完成清单和新会话提示词都保存在仓库里，上下文达到上限后不需要重新贴一遍历史：

- 给后续 AI 助手的约定：[AGENTS.md](AGENTS.md)
- 当前交接单（完成到哪、下一步、环境坑、续接模板）：[docs/HANDOFF.md](docs/HANDOFF.md)
- 每轮工作结束前请让助手更新 HANDOFF、提交并推送到 `origin main`。

## 关于 GitHub

仓库已准备好 `main` 分支上的分步提交，但目前工作区没有配置 GitHub remote，也没有可用的 GitHub 凭据，因此**尚未推送到 GitHub**。在登录了 GitHub 的机器上：

```powershell
git remote add origin https://github.com/<你的账号>/<仓库名>.git
git push -u origin main
```

之后每次修改建议按主题小步提交（数据、检索、界面、护栏分开），并让 `.github/workflows/ci.yml` 在 push 时运行 50 个测试、检索抽查、compose 配置校验和镜像构建。
