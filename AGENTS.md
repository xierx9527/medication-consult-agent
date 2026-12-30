# 项目接续约定（给后续 AI 助手）

本文件是给后续接手本项目（用药说明书助手）的 AI 助手看的。开始任何工作前，先读本文件、[docs/HANDOFF.md](docs/HANDOFF.md) 和 [README.md](README.md)，再读与任务相关的源码和测试。

## 会话开始清单

1. 运行 `git status --short --branch`、`git log --oneline -5`，确认当前分支、远端同步状态和最近提交。
2. 读 `docs/HANDOFF.md` 的“当前状态 / 未完成 / 下一步”，确认用户本次指定的开发阶段和范围。
3. 运行：
   ```powershell
   python -m unittest discover -s tests -v
   python scripts\audit_retrieval.py
   ```
4. 用 5–10 行向用户复述：当前完成到哪、本次要做什么、验收标准是什么。**先确认阶段，再改代码。**

## 项目铁律

- 这是**高风险医疗场景**：不诊断、不处方、不推荐具体药品、不做剂量加减/停药/换药/补服建议。
- 抗菌药、精神类、心血管类药物相关问题必须保留 `seek_care` 提示；急症/过量/自伤风险必须优先于说明书检索。
- `label_fact` 必须是说明书切块原文或其逐字子串，并带有效 `citation_id`；通用提醒必须用 `general_reminder` 等非事实区块，不能伪装成说明书原文。
- 不把不同厂家、剂型、规格的同成分产品混用；未收录药品/剂型要明说，不猜、不套用。
- 交互表 `evidence[].quote` 必须逐字存在于对应说明书章节；`not_found` 只能说“已检索字段中未检索到直接记录”，不能说“安全”。
- 引入 LLM/外部模型接口时，**不要让模型自由生成绕过护栏或改写证据**；先与用户确认安全架构、提供商、密钥管理和成本边界。
- 数据版本目前来自公开来源页，**尚未逐条人工复核**；不要在文档或回答中宣称已获药监部门确认或可直接临床使用。

## 工程约定

- 运行时零第三方 pip 依赖（Python 标准库）。新增依赖前先征求用户同意，并同步修改 `requirements.txt`、`Dockerfile` 和测试。
- 界面/服务改动后跑 50 个测试 + 检索抽查；数据/规则改动还必须核对 `data/labels/_manifest.json` 或证据校验 warning 为零。
- 每次修改按主题小步提交并推送到 `origin main`。推完确认 GitHub Actions（测试 + compose 校验 + 镜像构建）成功。
- 数据来源、人工摘录和项目规则必须可追溯，继续维护 `docs/DATA_SOURCES.md`、`docs/DATA_PIPELINE.md`、`docs/SAFETY.md`。
- 不要提交真实 API key、Token 或 `.env`；本项目当前**没有接入任何 LLM/外部 embedding 模型**。

## 每轮工作结束时

1. 先运行测试/抽查，确认或明确说明失败项。
2. 更新 `docs/HANDOFF.md`：已完成内容、当前 commit、未完成、下一步、任何新环境坑。
3. 提交并推送；必要时打里程碑 tag（如 `day1-data-rag`）。
4. 用中文向用户简洁汇报：完成了什么、验证了什么、还没做什么。

## 本机环境注意

- 远端：`origin = https://github.com/xierx9527/medication-consult-agent.git`，分支 `main`。
- 本机 Git 走系统代理 `http://127.0.0.1:12000` 且 `http.sslBackend=openssl`（仓库本地配置）。全局 `http.sslVerify=false` 会导致 GCM 警告，**不要擅自修改用户全局安全配置**。
- Git Credential Manager 已登录账号 `xierx9527`；在 DSH 沙箱内 `git push` 可能因凭据助手进程被拦截而失败，此时用宽权限执行 `git push`，不要读取或输出凭据。
- Docker Desktop 当前未启动；真实 Qdrant 容器联调尚未验证。CI 中的 Docker job 只做镜像构建和 compose 配置校验。

