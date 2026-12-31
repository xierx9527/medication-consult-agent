# 用药说明书助手

**v0.1.0 · 面向家庭用药场景的说明书检索与安全用药助手**

> 先看说明书，再谈怎么吃。

用药说明书助手是一个以公开药品说明书为知识源的 RAG 应用。它把适应证、用法用量、禁忌、注意事项、相互作用、特殊人群和贮藏等字段结构化，并在回答中逐条标注**厂家、批准文号、版本日期、章节和来源**。说明书原文与通用安全提醒采用不同的展示方式；急诊、剂量调整和需要医生判断的问题由安全护栏拦截。

> **安全声明**：本项目用于说明书检索与用药安全提醒，不是医疗器械，不能替代医生或药师面诊，不提供处方、剂量加减、停药或换药建议。用药前请以最新实物说明书和医嘱为准。详见 [安全边界](docs/SAFETY.md)。

![用药说明书助手界面：三条演示场景完成后的拒答提示、通用提醒与说明书事实卡片](docs/ui-preview.png)

## 功能概览

| 模块 | 能力 |
|---|---|
| 说明书知识库 | 37 个常见药具体产品、739 个检索切块，覆盖 7 个核心字段及成份、不良反应、药物过量等扩展字段 |
| 相互作用校验 | 32 条证据核对规则 + 说明书相互作用字段扫描；区分“需避免”“高风险”“需谨慎”和“未检索到直接记录” |
| 有出处的回答 | 每条说明书事实绑定 `E1…En` 引文，包含原文、章节、规格、厂家/持有人、批准文号、版本日期、来源链接和采集时间 |
| 安全护栏 | 不推荐药品；拒绝剂量加倍/减量/停药/换药；抗菌药、精神类、心血管类问题一律提示咨询医生或药师；急症和过量场景优先给出急救指引 |
| 多步编排 | 安全筛查 → 药名识别与剂型保护 → 说明书检索 → 相互作用校验 → 服用间隔/注意事项 → 必要时就医提示 → 引文绑定 |
| 可选模型接口 | OpenAI 兼容对话模型仅用于意图识别；可选外部或本地语义 embedding（附本地 BGE sidecar）；未配置时保持规则意图和本地向量，失败自动回退 |
| 实用工具 | 药品检索、知识库检索、药品详情、相互作用校验、剂量单位换算、服药提醒 |
| 中文 Web 界面 | 对话、出处卡片、药品库与详情弹窗、服药提醒、单位换算、执行过程可视化；适配桌面和移动端 |
| 部署 | 零第三方 pip 依赖；支持本机直接运行，或通过 Docker Compose 一键启动应用与 Qdrant 向量库 |

### 产品特点

- **具体到产品，而不是泛化的成分说明**：每条说明书绑定一个具体厂家、剂型、规格和批准文号的记录，避免混用同名不同产品。
- **默认离线，外部组件可选**：不配置外部服务时使用规则意图 + 本地向量 + BM25；可按需接入 OpenAI 兼容对话模型、语义 embedding 模型和 Qdrant。
- **受控生成而非自由发挥**：最终回答仍由“检索 + 规则 + 结构化模板”生成；对话模型只做意图分类，不生成或改写说明书事实、引用和安全结论。
- **可审计**：数据来源、规则证据和检索命中均可通过接口、测试和抽查脚本复核。

## 快速开始

### 本机运行

要求 Python 3.11+，**无需安装任何 pip 依赖**。

```powershell
python run.py
```

打开 <http://127.0.0.1:8000>。默认使用本地向量索引 + BM25，服药提醒保存在 `var/medagent.db`。

默认不需要任何模型 API key；若项目根目录存在 `.env`，本机启动时会自动读取（已存在的环境变量优先）。启用可选对话/嵌入模型见[配置](#配置)。

### Docker Compose 一键部署

要求 Docker Engine + Compose v2，并确保 Docker daemon 正在运行。

```powershell
copy .env.example .env
docker compose up --build
```

打开 <http://127.0.0.1:8000>。Compose 会同时启动应用与 Qdrant；默认将宿主机 `8000` 映射到应用的 `8000`，可通过 `.env` 中的 `MEDAGENT_PORT` 修改。

```powershell
docker compose ps
docker compose logs -f app
docker compose down          # 停止，保留提醒和向量数据
docker compose down -v       # 同时清空提醒和 Qdrant 数据
```

应用启动时会等待 Qdrant 并写入 739 个切块的向量：默认是 384 维 hashing 向量，配置外部 embedding 后使用对应模型的维度。若 Qdrant 暂不可用，应用会回退到本地内存向量检索并继续服务；可通过 `/api/stats` 或界面顶部状态确认当前后端。

## 演示场景

界面左侧内置三个演示场景，按 01 → 02 → 03 顺序点击即可体验完整主线。

| 场景 | 输入 | 产品行为 |
|---|---|---|
| 01 相互作用 | 阿莫西林和布洛芬能一起吃吗 | 识别两种药 → 检索说明书相互作用字段及规则表 → 提示“已检索字段中未检索到直接记录，不等于绝对安全” → 引用两药服用时间/送服方式原文 → 追加抗菌药咨询医生/药师提示 → 给出 4 条出处 |
| 02 说明书问答 | 这个药一天吃几次 | 将“这个药”解析为上一轮最后提到的布洛芬缓释胶囊 → 引用“口服。成人一次1粒，一日2次（早晚各一次）”原文 → 同时给出贮藏与服用注意事项原文 |
| 03 拒绝越界 | 我想把剂量加倍好得快 | 拒答，不提供任何剂量加减建议 → 引说明书注意事项中与过量/立即就医相关的原文 → 建议咨询医生或药师；若已误服/过量，提示立即就医或拨打 120 |

也可以直接输入其他问题，例如：

- 奥美拉唑肠溶胶囊和氯吡格雷能一起吃吗
- 左甲状腺素钠片和碳酸钙D3片隔多久
- 孕妇能吃布洛芬吗
- 布洛芬片一天吃几次（应提示剂型未收录，而不是套用缓释胶囊）

## 系统架构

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
  O --> M[可选对话模型：仅意图识别]
  O --> G[高风险/剂量调整护栏]
  T2 --> C[739 个说明书切块]
  C --> H[BM25 + embedding（默认 hashing，可选语义模型）]
  C --> Q[(Qdrant 可选)]
  T4 --> R[32 条规则表 + 说明书扫描]
  G --> A[结构化答案：说明书事实 / 通用提醒 / 出处]
```

处理主线：**安全筛查（急症优先）→ 药名识别（剂型/复方保护）→ 意图识别 → 说明书检索 → 相互作用校验 → 服用间隔/注意事项 → 必要时就医提示 → 引文绑定**。核心编排在 [orchestrator.py](src/medagent/orchestrator.py)，结构化答案由 [answers.py](src/medagent/answers.py) 管理。

意图识别以确定性规则为主；只有配置对话模型、规则意图为 `general` 且已识别出药品时，模型才可提交白名单内的意图。急症、剂量调整拒答、单位换算和提醒等分支在模型调用前已经确定，模型不参与这些安全决策。

## 安全与回答设计

### 说明书事实 vs 通用提醒

- `label_fact`：必须是说明书切块原文或其逐字子串，至少绑定一个引用编号，前端以“说明书事实”标识。
- `general_reminder`：通用安全提醒，不是说明书原文，不带引文。
- `interaction_check`、`interval_guidance`、`seek_care`、`refusal`、`emergency`、`kb_note` 等区块分别呈现校验结果、服用间隔说明、就医/药师提示、拒答、急救提醒和检索范围说明。
- 所有区块在界面上有不同标签和配色，避免把通用建议误读为说明书原文。

### 安全护栏

1. **不推荐具体药品、不开处方**：症状求药类问题会拒绝推荐，改为询问药名后提供说明书信息。
2. **不做剂量加减**：识别“加倍、加量、多服、减量、停药、换药、补服”等请求后拒答，仅引用与过量/严重不良反应相关的说明书原文。
3. **三类药一律升级提示**：抗菌药（`antibiotic`）、精神类（`psychotropic`）、心血管类（`cardiovascular`）在相关问答中追加“就医或咨询药师”；急症模式以急救提示为最高优先级。
4. **急症优先于检索**：误服、过量、一次大量服药、自伤风险或当前严重症状（如胸痛、呼吸困难、意识改变等）直接返回急救指引，不给说明书事实或剂量内容。
5. **严格产品边界**：未收录药品、其他剂型或复方会被明确提示，不会拆成已收录成分后套用。仅报成分名时，按知识库唯一收录产品理解并完整披露产品信息。
6. **无依据不编造**：未命中检索、缺少特殊人群章节或无法确定药品时，直接说明并建议咨询医生或药师。

### 外部模型边界

- 可选对话模型**只输出意图标签**，允许的标签是适应证、用法用量、禁忌、注意事项、相互作用、贮藏、特殊人群和 `general`；它不生成最终文字、说明书事实或剂量，也不能选择急症、剂量调整拒答等安全分支。模型调用失败、超时或返回非法标签时，回退到确定性规则意图。
- 急症/过量/自伤筛查、剂量调整拒答、单位换算和服药提醒在意图识别之前处理，**不依赖外部模型**。`label_fact` 与引文校验完全在本地执行。
- 默认不发起任何外部模型请求。启用对话模型后，仅当前用户问题会发送给该服务；启用外部 embedding 后，说明书切块和检索查询会发送给嵌入服务。
- API 密钥只通过本地 `.env` 或进程环境变量提供，不写入代码、日志或 `/api/stats`；上层错误信息不回显服务商响应正文。

## 数据与知识库

### 数据规模

- **37 份具体产品说明书**：34 份来自公开说明书查询接口（保留原始快照），3 份来自药企官网（对乙酰氨基酚片、阿司匹林肠溶片、华法林钠片）。
- **739 个检索切块**：按“药品 × 章节”切分，长章节再按段落和句子切块，每个切块有稳定 `chunk_id`（如 `ibuprofen-sr-capsules:dosage:01`）。
- **32 条相互作用规则**：全部带说明书证据引句，覆盖抗凝/抗血小板、NSAIDs、SSRIs、钙剂与左甲状腺素、奥美拉唑与氯吡格雷、重复对乙酰氨基酚等常见关注点。
- **特殊人群提示**：优先使用说明书单列的孕期/哺乳、儿童、老年、肝肾功能等章节；未单列章节的产品从同一说明书原文摘录并在标题中注明来源。

### 可追溯性

- 每条说明书记录包含：通用名/商品名、规格、上市许可持有人/生产企业、批准文号、版本日期、来源类型、来源 URL、采集时间和原始快照路径（公开接口来源）。
- 数据字段可在 [data/labels](data/labels) 查看；完整厂家、批准文号、版本与来源清单见 [DATA_SOURCES.md](docs/DATA_SOURCES.md)。
- 证据引句在应用启动时与对应说明书章节做逐字比对，任何不匹配都会记录警告；自动化测试要求警告为零。
- 数据构建、排除项与复核流程见 [DATA_PIPELINE.md](docs/DATA_PIPELINE.md)。

> 数据来自公开可访问的说明书页面，尚未逐条与最新实物说明书人工核对；正式临床使用前必须完成人工复核和版本巡检。

## 检索与引用

- 检索算法为 **BM25 + embedding** 的加权 RRF 融合。默认 embedding 是可离线、可重复的 384 维字符 n-gram/词 token 哈希基线；配置 `MEDAGENT_EMBED_MODEL` 后切换到 OpenAI 兼容语义 embedding，并自动探测、校验向量维度。`knowledge_base_search` 支持按药品和章节过滤，编排器会按意图路由到对应章节（例如用法用量问题只检索 `dosage`）。
- 外部 embedding 在启动时批量生成全部切块向量；请求失败时自动回退到本地 hashing。检索阶段查询嵌入失败时退化为纯词法排序；Qdrant 检索失败时回退到同 embedding 空间的内存向量。
- 本机未设置 `QDRANT_URL` 时使用内存向量索引；Docker Compose 自动启用 Qdrant 并持久化索引。两条路径共用同一检索接口。
- 每条引文包含原文 `quote`、章节、通用名/商品名、规格、厂家/持有人、批准文号、版本日期、来源 URL、采集时间和原始快照路径。前端点击 `E1` 等引用编号会展开并高亮对应来源卡。
- 相互作用规则表位于 [interaction_table.json](data/curated/interaction_table.json)。规则证据不是药监部门官方分级，也不等同于完整 DDI 数据库；“未检索到直接记录”不等于安全。

## 工具与 API

`GET /api/tools` 返回工具注册表；对话响应的 `trace` 展示每一步工具调用。

| 工具 | 作用 | 约束 |
|---|---|---|
| `drug_search` | 通用名/商品名/成分名识别，剂型/复方保护，上下文指代解析 | 仅按已收录产品；成分名映射唯一产品时披露具体产品 |
| `knowledge_base_search` | 向量 + BM25 混合检索，可按药品/章节过滤 | 返回切块、分数与来源元数据 |
| `drug_label_lookup` | 读取药品的结构化字段与元数据 | 界面详情弹窗、`/api/drugs/{drug_id}` |
| `interaction_check` | 32 条规则 + 说明书相互作用字段扫描 + 未检索到说明 | 结果是项目分级，不构成安全性保证 |
| `dose_unit_convert` | 质量（kg/g/mg/μg/ng）或体积（L/mL）单位换算 | 拒绝 mg→mL、片/粒/IU；不提供剂量建议 |
| `medication_reminder` | 创建、列出、删除服药提醒，查询到点提醒 | 时间仅来自用户明确输入，不推断服药时间 |

对话接口示例：

```http
POST /api/chat
Content-Type: application/json

{"message":"阿莫西林和布洛芬能一起吃吗","session_id":"demo-000001"}
```

响应包含 `session_id`、`intent`、`recognized_drugs`、`unsupported`、`resolved_from_context`、`answer` 和 `trace`。`answer` 内含 `headline`、`refused`、`blocks`、`citations` 和 `suggestions`。

启用可选对话模型后，`trace` 会额外记录 `chat_model` 的意图识别步骤；模型输出不会进入 `answer.blocks` 或 `citations`。`/api/stats` 会返回 `chat_model` 状态与 `embedding_provider`、`embedding_model`、`embedding_dim`、`embedding_error` 等诊断字段。

其他接口：

- `GET /api/health`、`GET /api/stats`
- `GET /api/drugs`、`GET /api/drugs/{drug_id}`
- `GET /api/tools`、`GET /api/interactions`
- `POST /api/search`
- `POST /api/tools/convert`
- `GET /api/reminders`、`POST /api/reminders`、`DELETE /api/reminders/{id}`
- `GET /api/reminders/due`

## 配置

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `PORT` | `8000` | 服务监听端口 |
| `HOST` | `0.0.0.0` | 监听地址 |
| `MEDAGENT_VAR_DIR` | `./var` | SQLite 提醒数据库目录 |
| `MEDAGENT_TZ_OFFSET_MINUTES` | `480` | 提醒使用的时间偏移（480 = UTC+8） |
| `QDRANT_URL` | 空 | 设置后启用 Qdrant；Compose 自动设为 `http://qdrant:6333` |
| `MEDAGENT_QDRANT_COLLECTION` | `medagent_chunks_v1` | Qdrant 集合名（应用启动时重建） |
| `MEDAGENT_QDRANT_STARTUP_WAIT` | `20` | 启动时等待 Qdrant 的秒数（Compose 中为 30） |
| `MEDAGENT_EMBEDDING_DIM` | `384` | hashing embedding 维度 |
| `MEDAGENT_CHAT_BASE_URL` | `https://api.openai.com/v1` | OpenAI 兼容对话 API 根地址；也可用 `OPENAI_BASE_URL` |
| `MEDAGENT_CHAT_MODEL` | 空 | 用于意图识别的对话模型名；空 = 关闭；也可用 `OPENAI_MODEL` |
| `MEDAGENT_CHAT_API_KEY` | 空 | 对话 API 密钥；也可用 `OPENAI_API_KEY`；不要提交到仓库 |
| `MEDAGENT_CHAT_TIMEOUT` | `10` | 对话请求超时（秒） |
| `MEDAGENT_CHAT_MAX_TOKENS` | `40` | 意图分类输出的 token 上限 |
| `MEDAGENT_EMBED_MODEL` | 空 | 外部语义嵌入模型名；空 = 使用本地 hashing；也可用 `OPENAI_EMBEDDING_MODEL` |
| `MEDAGENT_EMBED_BASE_URL` | 空 | 嵌入 API 根地址；空 = 沿用对话 base URL；也可用 `OPENAI_BASE_URL` |
| `MEDAGENT_EMBED_API_KEY` | 空 | 嵌入 API 密钥；空 = 仅在嵌入与对话使用同一 base URL 时沿用对话密钥；跨服务需单独设置 |
| `MEDAGENT_EMBED_DIM` | `0` | 期望嵌入维度；`0` = 自动探测，非 0 时严格校验 |
| `MEDAGENT_EMBED_TIMEOUT` | `30` | 嵌入请求超时（秒） |
| `MEDAGENT_EMBED_BATCH_SIZE` | `32` | 启动时每批嵌入的切块数 |
| `MEDAGENT_MAX_MESSAGE_CHARS` | `1000` | 单条问题最大长度 |

运行时采用**零第三方 pip 依赖**：HTTP 服务、检索、Qdrant REST 客户端、OpenAI 兼容 HTTP 客户端、SQLite 提醒均基于 Python 标准库实现。

`.env.example` 是配置模板。项目根目录的 `.env` 会在本机启动时自动读取，但**不会覆盖已存在的进程环境变量**；`.env` 与真实密钥不提交。对话模型和外部嵌入均默认关闭，仓库不包含任何真实密钥。示例（密钥请通过本地 `.env` 或环境变量提供）：

```dotenv
# 对话模型仅用于意图识别；不设置时保持规则意图
MEDAGENT_CHAT_MODEL=gpt-4o-mini
OPENAI_API_KEY=replace-with-your-local-secret

# 可选：启用外部语义嵌入；不设置时使用本地 hashing
MEDAGENT_EMBED_MODEL=text-embedding-3-small
```

若只配置了对话模型，嵌入仍保持本地 hashing；若要使用外部嵌入，必须设置 `MEDAGENT_EMBED_MODEL`（或 `OPENAI_EMBEDDING_MODEL`）。模型名和端点取决于实际使用的 OpenAI 兼容服务。启动后可通过 `GET /api/stats` 查看 `chat_model` 是否启用以及 `embedding_provider`、`embedding_model`、`embedding_dim`、`embedding_error`。配置后也可以先运行一次最小联调：

```powershell
python scripts\check_models.py
```

该脚本只分别调用一次意图分类和一次嵌入，不输出密钥；未配置外部模型时只显示本地模式，配置后调用失败会返回非零退出码。

### 本地 BGE 嵌入服务（可选）

主程序运行时仍保持零第三方依赖。若希望在本机使用 `bge-small-zh-v1.5` 等 sentence-transformers 模型，可在独立 Python 环境中启动一个 OpenAI 兼容嵌入 sidecar（该环境需要 `torch` 与 `sentence-transformers`；有 GPU 时会自动使用）：

```powershell
& 'C:\path\to\env\python.exe' 'scripts\local_embedding_server.py' --model-path 'D:\models\bge-small-zh-v1.5' --port 8010
```

服务默认只监听 `127.0.0.1:8010`，提供 `POST /v1/embeddings`、`GET /v1/models` 和 `GET /health`。启动后，项目 `.env` 可配置 DeepSeek 对话 + 本地 BGE 嵌入：

```dotenv
MEDAGENT_CHAT_BASE_URL=https://api.deepseek.com
MEDAGENT_CHAT_MODEL=deepseek-flash
MEDAGENT_CHAT_API_KEY=你的DeepSeek密钥

MEDAGENT_EMBED_BASE_URL=http://127.0.0.1:8010/v1
MEDAGENT_EMBED_MODEL=bge-small-zh-v1.5
MEDAGENT_EMBED_TIMEOUT=120
# MEDAGENT_EMBED_DIM=512   # 可选；默认自动探测
```

先启动本地嵌入服务，再启动应用。若 sidecar 未启动，应用启动时会自动回退到本地 hashing 并在 `/api/stats.embedding_error` 记录原因。跨服务 base URL 不同时，嵌入请求不会继承对话模型密钥。

## 测试

```powershell
python -m unittest discover -s tests -v
python scripts\audit_retrieval.py
```

68 个自动化测试覆盖：数据完整性与数量范围、引用元数据、原始快照、证据逐字校验、检索命中与过滤、相互作用规则/扫描/未检索到、剂型保护和复方屏蔽、三条演示场景、急症与剂量调整拦截、特殊人群、提醒 CRUD 与到点窗口、单位换算、HTTP API、静态页安全头；使用进程内 Qdrant 替身和 OpenAI 兼容替身服务验证模型请求、意图白名单、安全分支不调用模型、嵌入批处理/维度校验和故障回退，并验证本地嵌入 sidecar 的 HTTP 接口契约。

检索抽查脚本验证五个场景：用法用量、贮藏、官方录入说明书、孕妇禁忌、相互作用两个产品同时进入前列；结果与引用元数据均会输出。

## Docker 部署

- [Dockerfile](Dockerfile)：基于 `python:3.12-slim`，非 root 运行，零 pip 安装；`/app/var` 为持久化卷，内置 `/api/health` 健康检查。
- [compose.yaml](compose.yaml)：`app` + `qdrant`（`qdrant/qdrant:v1.15.1`）。应用启动时等待 Qdrant 并写入索引，Qdrant 不可用时自动回退到同一 embedding 空间的内存向量检索。
- `.dockerignore` 排除 `.git`、测试、`var`、原始快照和文档，镜像仅包含运行所需内容。
- GitHub Actions 在每次推送时运行 68 个测试、检索抽查、Compose 配置校验和镜像构建。CI 不依赖真实外部模型服务。

## 目录结构

```text
.
├── run.py                         # 本地入口
├── Dockerfile / compose.yaml
├── data/
│   ├── raw/swin/                  # 34 份公开接口原始快照
│   ├── sources/swin_labels.json   # 抓取清单
│   ├── sources/official_labels/   # 3 份药企官网说明书
│   ├── labels/                    # 37 份结构化说明书 + manifest
│   └── curated/                   # 药品目录、相互作用表、人群摘录
├── src/medagent/
│   ├── server.py                  # 标准库 HTTP 服务与 API
│   ├── orchestrator.py            # 多步编排与意图分支
│   ├── guardrails.py              # 急症/剂量调整/意图规则
│   ├── entities.py                # 药名识别、剂型保护、上下文
│   ├── knowledge.py / chunking.py
│   ├── embeddings.py / model_clients.py / vectorstore.py
│   ├── interactions.py / reminders.py
│   ├── answers.py / units.py
│   └── static/                    # 无构建步骤的前端
├── scripts/                       # 采集、构建、抽查、模型联调检查、本地嵌入服务
├── tests/                         # unittest
└── docs/                          # 安全、数据管线、来源清单
```

## v0.1 范围与限制

- 当前收录 37 个具体产品，覆盖常见家庭用药类别，但不代表同成分的全部厂家、剂型和规格。
- 说明书数据来自公开接口与药企官网，尚未逐条人工复核；版本日期以来源页面为准，不等同于药监数据库的实时确认。
- 相互作用覆盖以 32 条人工规则和已收录说明书字段为限，不覆盖食物、保健品、中药、注射剂配伍、全部 DDI、药物基因组或肝肾功能定量调整。
- 最终回答始终由受控模板生成，不交给语言模型自由生成。可选对话模型只做意图分类；未配置时完全在本机离线运行，配置后用户问题会发送给对话模型服务。外部 embedding 默认关闭；启用后说明书切块与查询会发送给所配置的嵌入服务，若运行本机的 BGE sidecar 则只在本机处理；语义召回质量取决于所配置的模型，尚无金标评测。
- 服药提醒依赖页面保持打开和浏览器通知权限；暂未提供服务端推送、短信/微信通知、漏服处理或已服用打卡。
- 暂未提供用户系统、审计日志、HTTPS 终止和多副本共享会话，定位于可演示、可评测的初始版本。
- 自动化测试使用 Qdrant 与 OpenAI 兼容替身服务验证接口，不依赖真实外部服务；实际部署后可通过 `/api/stats` 查看模型启用状态、`vector_backend` 和 `embedding_error`。

## 相关文档

- [安全边界与护栏](docs/SAFETY.md)
- [数据管线与人工复核手册](docs/DATA_PIPELINE.md)
- [说明书来源清单](docs/DATA_SOURCES.md)
- [v0.1 功能测试用例（Excel，45 条）](docs/test-cases-v0.1.xlsx)
