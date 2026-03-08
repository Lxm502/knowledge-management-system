# Knowledge Management System (KMS)

<div align="center">

**基于 RAG 技术的高质量知识管理系统**

Small-to-Big 检索策略 | 混合检索 | 智能重排序 | 中文优化

[![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)](https://github.com/your-username/kms/releases)
[![Python](https://img.shields.io/badge/python-3.11+-green.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-orange.svg)](LICENSE)
[![Changelog](https://img.shields.io/badge/changelog-✓-brightgreen.svg)](CHANGELOG.md)

[English](#english-documentation) | [中文文档](#中文文档)

</div>

---

## 中文文档

### ✨ 核心特性

- 🔍 **Small-to-Big 检索** - 索引小分块，检索时扩展到父分块，提供更完整的上下文
- 🔄 **混合检索** - 结合向量检索（Dense）和 BM25 检索（Sparse），使用 RRF 融合结果
- 🎯 **智能重排序** - 使用 Cross-Encoder 对检索结果进行精细化重排序
- 📄 **多格式支持** - 支持 PDF、EPUB、DOCX、HTML、Markdown、TXT 及多种代码文件
- 🇨🇳 **中文优化** - BM25 分词器针对中文优化，提示词针对中文问答优化
- ⚡ **INT8 量化** - 支持模型 INT8 量化，降低内存占用
- 📊 **实时进度** - 文件导入过程中实时显示处理进度

### 🚀 快速开始

#### 1. 克隆项目

```bash
git clone https://github.com/your-username/kms.git
cd kms
```

#### 2. 创建虚拟环境

```bash
# 使用 conda
conda create -n kms python=3.11
conda activate kms

# 或使用 venv
python -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows
```

#### 3. 安装依赖

```bash
pip install -r requirements.txt
```

#### 4. 配置环境变量

```bash
# 复制示例配置
cp .env.example .env

# 编辑 .env 文件，填入你的 API Key
# DASHSCOPE_API_KEY=your-api-key-here
```

#### 5. 启动服务

```bash
uvicorn kms.api.app:app --host 0.0.0.0 --port 8001
```

或者使用提供的启动脚本：

```powershell
# Windows PowerShell
# 复制示例脚本并运行
copy start_server.ps1.example start_server.ps1
.\start_server.ps1
```

```bash
# Linux/macOS
# 复制示例脚本并运行
cp start_server.sh.example start_server.sh
chmod +x start_server.sh
./start_server.sh
```

访问 http://127.0.0.1:8001 即可使用。
同一个局域网下的其他设备也可通过 http://<服务器IP>:8001 访问。

### 📖 使用说明

#### 上传文档

1. 点击「文件管理」标签页
2. 拖拽或点击上传文件
3. 等待处理完成（支持 PDF、EPUB、DOCX、HTML、MD、TXT 等）

#### 知识检索

1. 点击「知识检索」标签页
2. 输入你的问题
3. 系统会基于知识库内容回答，并注明信息来源

### ⚙️ 配置说明

#### LLM 配置

支持多种 LLM 提供商：

```yaml
# config/local.yaml
llm:
  provider: "openai"  # openai | anthropic | ollama
  model: "qwen3.5-plus"
  base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
  api_key_env: "DASHSCOPE_API_KEY"
```

#### Embedding 配置

```yaml
embedding:
  provider: "huggingface"  # openai | ollama | huggingface
  model: "BAAI/bge-m3"
  dimension: 1024
```

#### Reranker 配置

```yaml
reranker:
  provider: "cross-encoder"  # none | cross-encoder | cohere
  model: "BAAI/bge-reranker-v2-m3"
```

### 🏗️ 项目结构

```
kms/
├── config/
│   └── default.yaml      # 默认配置
├── src/kms/
│   ├── api/              # API 层
│   ├── ingestion/        # 文档处理
│   ├── retrieval/        # 检索层
│   ├── query/            # 查询层
│   ├── models/           # 模型层
│   ├── store/            # 存储层
│   └── static/           # 前端静态文件
├── .env.example          # 环境变量示例
├── requirements.txt      # 依赖列表
└── pyproject.toml        # 项目配置
```

### 🔧 API 接口

| 接口 | 方法 | 描述 |
|------|------|------|
| `/api/ingest` | POST | 上传文件 |
| `/api/query` | POST | 知识检索 |
| `/api/documents` | GET | 文档列表 |
| `/api/documents/{id}` | DELETE | 删除文档 |
| `/api/diagnose` | GET | 系统诊断 |

详细 API 文档：http://127.0.0.1:8001/docs

### ❓ 常见问题

**Q: 首次启动很慢？**

A: 首次启动需要下载 Embedding 和 Reranker 模型（约 2GB），请耐心等待。可以使用国内镜像加速：
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

**Q: 不想下载模型？内存不足？**

A: 可以使用 API 方式调用 Embedding 和 Reranker，无需本地模型：

#### 方案一：使用 OpenAI Embedding API

创建 `config/local.yaml`：
```yaml
embedding:
  provider: "openai"
  model: "text-embedding-3-small"  # 或 text-embedding-3-large
  dimension: 1536  # small=1536, large=3072
  base_url: "https://api.openai.com/v1"
  api_key_env: "OPENAI_API_KEY"

reranker:
  provider: "none"  # 不使用 Reranker，或使用 API
```

设置环境变量：
```bash
export OPENAI_API_KEY=your-openai-api-key
```

#### 方案二：使用阿里云 DashScope Embedding API

```yaml
embedding:
  provider: "openai"  # DashScope 兼容 OpenAI API
  model: "text-embedding-v3"
  dimension: 1024
  base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
  api_key_env: "DASHSCOPE_API_KEY"
```

#### 方案三：使用 Jina AI Embedding API

```yaml
embedding:
  provider: "openai"
  model: "jina-embeddings-v2-base-zh"  # 中文优化
  dimension: 768
  base_url: "https://api.jina.ai/v1"
  api_key_env: "JINA_API_KEY"
```

#### 方案四：使用本地小模型

如果显存有限，可以使用较小的本地模型：

```yaml
embedding:
  provider: "huggingface"
  model: "BAAI/bge-small-zh-v1.5"  # 中文小模型，约 100MB
  dimension: 512

reranker:
  provider: "cross-encoder"
  model: "BAAI/bge-reranker-base"  # 小模型，约 400MB
```

#### 方案五：使用 Cohere Reranker API

```yaml
reranker:
  provider: "cohere"
  model: "rerank-multilingual-v3.0"
  api_key_env: "COHERE_API_KEY"
```

#### 模型对比

| 方案 | Embedding 模型 | 大小 | 内存占用 | 优点 | 缺点 |
|------|---------------|------|---------|------|------|
| 本地大模型 | BGE-M3 | ~2GB | ~2.3GB | 效果最好，免费 | 需要下载，占用内存 |
| 本地小模型 | BGE-small-zh | ~100MB | ~200MB | 轻量快速 | 效果稍差 |
| OpenAI API | text-embedding-3-small | 0 | 0 | 无需本地资源 | 需要付费，需网络 |
| DashScope | text-embedding-v3 | 0 | 0 | 国内访问快 | 需要付费 |
| Jina API | jina-embeddings-v2 | 0 | 0 | 中文优化 | 需要付费 |

**Q: 查询结果不准确？**

A: 访问 `/api/diagnose` 检查数据状态，确认 `parent_id` 格式正确。

**Q: 内存不足？**

A: 启用 INT8 量化可以降低内存占用：
```yaml
embedding:
  use_int8: true
```

**Q: 如何调整日志级别？**

A: 通过环境变量 `LOG_LEVEL` 设置：
```bash
# 只显示警告和错误（默认，推荐生产环境）
export LOG_LEVEL=WARNING

# 显示详细信息（调试用）
export LOG_LEVEL=INFO

# 显示调试信息
export LOG_LEVEL=DEBUG
```

### 📄 许可证

[MIT License](LICENSE)

---

## English Documentation

### ✨ Key Features

- 🔍 **Small-to-Big Retrieval** - Index small chunks, expand to parent chunks during retrieval
- 🔄 **Hybrid Search** - Dense + Sparse (BM25) with RRF fusion
- 🎯 **Smart Reranking** - Cross-Encoder for precise result reranking
- 📄 **Multi-format Support** - PDF, EPUB, DOCX, HTML, Markdown, TXT, and code files
- 🇨🇳 **Chinese Optimized** - BM25 tokenizer optimized for Chinese
- ⚡ **INT8 Quantization** - Reduce memory usage
- 📊 **Real-time Progress** - Live progress during file ingestion

### 🚀 Quick Start

```bash
# Clone the repository
git clone https://github.com/your-username/kms.git
cd kms

# Create virtual environment
conda create -n kms python=3.11
conda activate kms

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API key

# Start the server
uvicorn kms.api.app:app --host 0.0.0.0 --port 8001
```

Visit http://127.0.0.1:8001 to use the application.

### 📄 License

[MIT License](LICENSE)

---

<div align="center">

**⭐ If this project helps you, please give it a star! ⭐**

</div>
