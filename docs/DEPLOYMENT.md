# 部署与运行

## 本机一键启动（评委路径）

在项目根目录执行：

```powershell
python main.py
```

只需要 Python 3.11+，主程序不需要安装第三方 pip 依赖。启动后浏览器会自动打开 <http://127.0.0.1:8000>。

如果项目根 `.env` 配置了 DeepSeek 和本地 BGE sidecar，`main.py` 会在需要时自动启动 BGE 并等待就绪；如果 `.env` 不存在或本地模型不可用，应用仍会使用规则意图和本地 hashing 正常运行。本地 BGE 自动启动需要 `.env` 中的 `LOCAL_BGE_PYTHON` 和 `LOCAL_BGE_MODEL_PATH`（可选配置，见 `.env.example`）。

## Docker Compose 一键部署

前提：已安装 Docker Engine / Docker Desktop（Compose v2），并确保 Docker daemon 已启动。首次构建需要访问 PyPI、PyTorch 和 Hugging Face。

```powershell
copy .env.example .env   # 可选；填写 DeepSeek key 后启用对话模型
docker compose up -d --build
```

打开 <http://127.0.0.1:8000>。Compose 包含：

- `app`：应用本身和静态前端；
- `qdrant`：向量数据库；
- `embedding`：从镜像内的 CPU PyTorch + `sentence-transformers` 运行 `bge-small-zh-v1.5`，应用通过 `http://embedding:8010/v1` 访问。

首次构建会下载 PyTorch CPU 和 BGE 模型，镜像较大、需要几分钟；镜像内固定了模型 revision `7999e1d3359715c523056ef9478215996d62a620`。如果 Hugging Face 访问受限，可在 `.env` 设置 `HF_ENDPOINT=https://hf-mirror.com` 后再构建。

Compose 中的 `embedding` 使用 CPU 运行 BGE；不需要宿主机的 Conda 环境、本地模型目录或 GPU。Compose 会忽略 `.env` 中给本机 Python 使用的 `MEDAGENT_EMBED_BASE_URL`，始终使用内置 BGE 服务。

DeepSeek 对话模型是可选项：`.env` 中设置 `OPENAI_API_KEY`（或 `MEDAGENT_CHAT_API_KEY`）和 `MEDAGENT_CHAT_MODEL=deepseek-flash` 后启用；没有密钥时仍可使用规则意图、检索和安全护栏。启用后它承担意图分类、低风险工具参数建议，以及从已校验说明书中选取受控摘要；参数和摘要都要经过本地校验，失败回退本地路径。DeepSeek 是推理型服务时，需给它足够的 `MEDAGENT_CHAT_MAX_TOKENS`（默认 1024），否则推理 token 可能占满额度导致正文为空；应用会安全回退。DeepSeek 不提供 embedding，脚本不要为它设置嵌入模型。

### 可选的离线别名候选

```powershell
python scripts\suggest_aliases.py --drug-id acarbose-capsules
```

默认输出到 `var/alias-suggestions.json`，标记为未审核草稿，不会修改 `drug_catalog.json`，也不会在运行时生效。候选必须结合说明书名称、厂家、剂型和来源人工核对后，才能加入经校对的别名表。

后续启动不需要重新构建：

```powershell
docker compose up -d
```

查看日志/状态与停止：

```powershell
docker compose ps
docker compose logs -f app embedding
docker compose down          # 停止，保留提醒和 Qdrant 数据
docker compose down -v       # 同时删除 volume 数据
```

GitHub Actions 的 `docker-config` job 会在干净 runner 上运行 `docker compose config --quiet` 和 `docker compose build`，验证应用镜像与本地嵌入镜像都能构建；它不启动容器，也不调用外部模型 API。
