# 项目报告

## 项目介绍

**Knowledge Management System (KMS)** 是一个基于 RAG（Retrieval-Augmented Generation）技术的高质量知识管理系统。该系统采用 **Small-to-Big** 检索策略，结合 **混合检索**（Dense + Sparse）和 **重排序** 技术，实现了精准的知识检索和智能问答功能。

### 核心特性

- **Small-to-Big 检索策略**：索引小分块，检索时扩展到父分块，提供更完整的上下文
- **混合检索**：结合向量检索（Dense）和 BM25 检索（Sparse），使用 RRF（Reciprocal Rank Fusion）融合结果
- **智能重排序**：使用 Cross-Encoder 对检索结果进行精细化重排序
- **多格式支持**：支持 PDF、EPUB、DOCX、HTML、Markdown、TXT 及多种代码文件
- **INT8 量化**：支持模型 INT8 量化，降低内存占用
- **实时进度显示**：文件导入过程中实时显示处理进度
- **中文优化**：BM25 分词器针对中文进行了优化

---

## 项目功能

### 1. 文件管理

| 功能 | 描述 |
|------|------|
| 文件上传 | 支持 PDF、EPUB、DOCX、HTML、MD、TXT 等多种格式 |
| 文件列表 | 查看已导入的文档列表，显示文件名、类型、分块数量 |
| 标签管理 | 为文档添加标签，便于分类管理 |
| 文档删除 | 删除文档及其关联的所有数据 |

### 2. 知识检索

| 功能 | 描述 |
|------|------|
| 智能问答 | 基于知识库内容回答问题，不编造信息 |
| 来源追溯 | 回答中注明信息来源，可追溯原文 |
| 上下文扩展 | 自动扩展检索结果到父分块，提供完整上下文 |

### 3. 任务管理

| 功能 | 描述 |
|------|------|
| 异步处理 | 文件导入采用异步处理，不阻塞用户操作 |
| 进度追踪 | 实时显示文件处理进度（加载、切分、嵌入、索引） |
| 任务取消 | 支持取消正在进行的导入任务 |

---

## 项目架构

### 整体架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                         Frontend (HTML/CSS/JS)                   │
│                    单页面应用，Tailwind CSS 样式                  │
└─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────┐
│                        API Layer (FastAPI)                       │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐           │
│  │ /ingest  │ │ /query   │ │/documents│ │ /diagnose│           │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘           │
└─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Core Pipeline                               │
│  ┌─────────────┐   ┌─────────────┐   ┌─────────────┐           │
│  │   Loader    │ → │   Chunker   │ → │  Pipeline   │           │
│  │ (文件加载)   │   │ (分层切分)   │   │ (处理管道)   │           │
│  └─────────────┘   └─────────────┘   └─────────────┘           │
└─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Retrieval Layer                             │
│  ┌─────────────┐   ┌─────────────┐   ┌─────────────┐           │
│  │HybridSearch │ → │  Reranker   │ → │ParentExpand │           │
│  │ (混合检索)   │   │  (重排序)    │   │ (父块扩展)   │           │
│  └─────────────┘   └─────────────┘   └─────────────┘           │
└─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────┐
│                       Storage Layer                              │
│  ┌─────────────┐   ┌─────────────┐   ┌─────────────┐           │
│  │  ChromaDB   │   │   SQLite    │   │  BM25 Index │           │
│  │ (向量存储)   │   │ (文档存储)   │   │ (稀疏索引)   │           │
│  └─────────────┘   └─────────────┘   └─────────────┘           │
└─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────┐
│                       Model Layer                                │
│  ┌─────────────┐   ┌─────────────┐   ┌─────────────┐           │
│  │     LLM     │   │  Embedding  │   │  Reranker   │           │
│  │ (Qwen3.5)   │   │  (BGE-M3)   │   │(BGE-Reranker)│           │
│  └─────────────┘   └─────────────┘   └─────────────┘           │
└─────────────────────────────────────────────────────────────────┘
```

### 前端架构

```
src/kms/static/
└── index.html          # 单页面应用
    ├── 文件上传模块      # 拖拽上传、进度显示
    ├── 文件管理模块      # 文档列表、标签管理
    ├── 知识检索模块      # 查询输入、结果展示
    └── 任务管理模块      # 任务列表、状态追踪
```

**技术栈**：
- HTML5 + CSS3 + JavaScript
- Tailwind CSS（样式框架）
- Fetch API（HTTP 请求）
- Server-Sent Events（实时进度）

### 后端架构

```
src/kms/
├── api/                    # API 层
│   ├── app.py             # FastAPI 应用入口
│   ├── routes.py          # API 路由定义
│   └── ingest_tasks.py    # 异步任务管理
├── ingestion/              # 文档处理层
│   ├── loader.py          # 文件加载器
│   ├── chunker.py         # 分层切分器
│   ├── metadata.py        # 元数据提取
│   └── pipeline.py        # 处理管道
├── retrieval/              # 检索层
│   ├── hybrid.py          # 混合检索 + RRF
│   └── rerank.py          # 重排序
├── query/                  # 查询层
│   ├── engine.py          # 查询引擎
│   └── prompts.py         # 提示词模板
├── models/                 # 模型层
│   ├── llm.py             # LLM 接口
│   ├── embedding.py       # Embedding 接口
│   └── reranker.py        # Reranker 接口
├── store/                  # 存储层
│   ├── vector_store.py    # ChromaDB 向量存储
│   ├── doc_store.py       # SQLite 文档存储
│   └── bm25_index.py      # BM25 稀疏索引
├── config.py              # 配置管理
└── cli.py                 # 命令行工具
```

### 数据库架构

#### SQLite (doc_store.db)

```sql
-- 文档表
CREATE TABLE documents (
    doc_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    filename TEXT,              -- 原始文件名
    file_type TEXT NOT NULL,
    tags TEXT DEFAULT '[]',     -- JSON 数组
    file_hash TEXT,
    chunk_count INTEGER DEFAULT 0,
    metadata TEXT DEFAULT '{}'
);

-- 父分块表
CREATE TABLE parent_chunks (
    parent_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    text TEXT NOT NULL,
    section_title TEXT,
    metadata TEXT DEFAULT '{}',
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);
```

#### ChromaDB (向量存储)

```
Collection: kms_default
├── ids: chunk_id (小分块 ID)
├── embeddings: 1024 维向量
├── documents: 文本内容
└── metadatas:
    ├── parent_id: 父分块 ID
    ├── doc_id: 文档 ID
    ├── filename: 文件名
    └── ...
```

#### BM25 Index (稀疏索引)

```
bm25_index.pkl
├── chunk_ids: 分块 ID 列表
├── texts: 文本内容列表
└── corpus: 分词后的语料库
```

---

## 项目部署

### 环境要求

| 项目 | 要求 |
|------|------|
| Python | >= 3.11 |
| 操作系统 | Windows / Linux / macOS |
| 内存 | >= 8GB（推荐 16GB） |
| GPU | 可选（支持 CUDA 加速） |

### 依赖安装

```bash
# 创建虚拟环境
conda create -n kms python=3.11
conda activate kms

# 安装依赖
pip install -e .

# 或使用 requirements.txt
pip install -r requirements.txt
```

### 配置文件

创建 `config/local.yaml` 覆盖默认配置：

```yaml
# LLM 配置
llm:
  provider: "openai"
  model: "qwen3.5-plus"
  base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
  api_key_env: "DASHSCOPE_API_KEY"

# Embedding 配置
embedding:
  provider: "huggingface"
  model: "BAAI/bge-m3"
  dimension: 1024

# Reranker 配置
reranker:
  provider: "cross-encoder"
  model: "BAAI/bge-reranker-v2-m3"
```

### 环境变量

```bash
# 设置 API Key
export DASHSCOPE_API_KEY="your-api-key"

# 设置模型缓存路径（可选）
export TRANSFORMERS_CACHE="~/.cache/huggingface"
export HF_HOME="~/.cache/huggingface"
export HF_ENDPOINT="https://hf-mirror.com"
```

### 部署步骤

#### 方式一：直接运行

```bash
# 激活环境
conda activate kms

# 启动服务器
uvicorn kms.api.app:app --host 0.0.0.0 --port 8001
```

#### 方式二：使用启动脚本

```powershell
# Windows PowerShell
.\start_server.ps1
```

#### 方式三：使用 CLI

```bash
# 启动服务器
kms serve

# 重建索引
kms rebuild-index

# 查看状态
kms status
```

### 访问地址

| 服务 | 地址 |
|------|------|
| Web 界面 | http://127.0.0.1:8001 |
| API 文档 | http://127.0.0.1:8001/docs |
| 诊断接口 | http://127.0.0.1:8001/api/diagnose |

---

## API 接口

### 文件上传

```http
POST /api/ingest
Content-Type: multipart/form-data

file: <文件>
tags: ["标签1", "标签2"]
```

### 查询

```http
POST /api/query
Content-Type: application/json

{
  "question": "你的问题"
}
```

### 文档列表

```http
GET /api/documents
```

### 删除文档

```http
DELETE /api/documents/{doc_id}
```

### 诊断

```http
GET /api/diagnose
```

---

## 技术亮点

### 1. Small-to-Big 检索策略

传统 RAG 直接检索文本块，可能导致上下文不完整。本系统采用分层切分：
- **小分块（256 tokens）**：用于向量索引，提高检索精度
- **父分块（1536 tokens）**：用于上下文扩展，提供完整信息

### 2. 混合检索 + RRF 融合

结合两种检索方式的优势：
- **Dense Retrieval**：语义相似度匹配
- **Sparse Retrieval (BM25)**：关键词精确匹配
- **RRF 融合**：合并两种检索结果，提高召回率

### 3. 中文优化

- BM25 分词器针对中文优化，按字符分割
- 支持中英文混合文本
- 提示词针对中文问答优化

### 4. INT8 量化

支持模型 INT8 量化，降低显存占用：
- FP32: ~2.3GB
- INT8: ~0.6GB

---

## 常见问题

### Q: 查询结果不准确？

1. 检查诊断接口 `/api/diagnose`
2. 确认 `parent_id` 格式正确
3. 如有必要，删除旧数据重新导入

### Q: 文件导入卡住？

1. 检查服务器日志
2. 确认模型已正确加载
3. 检查 GPU 内存是否充足

### Q: 如何更换模型？

修改 `config/local.yaml`：
```yaml
embedding:
  provider: "openai"
  model: "text-embedding-3-small"
  base_url: "https://api.openai.com/v1"
  api_key_env: "OPENAI_API_KEY"
```

---

## 项目结构

```
Knowledge Management System（KMS）/
├── config/
│   └── default.yaml          # 默认配置
├── data/                      # 数据目录
│   ├── chroma_db/            # ChromaDB 向量库
│   ├── doc_store.db          # SQLite 文档库
│   ├── bm25_index.pkl        # BM25 索引
│   └── uploads/              # 上传临时目录
├── src/kms/                   # 源代码
│   ├── api/                  # API 层
│   ├── ingestion/            # 文档处理
│   ├── retrieval/            # 检索层
│   ├── query/                # 查询层
│   ├── models/               # 模型层
│   ├── store/                # 存储层
│   └── static/               # 前端静态文件
├── tests/                     # 测试文件
├── pyproject.toml            # 项目配置
├── requirements.txt          # 依赖列表
└── start_server.ps1          # 启动脚本
```

---

## 版本历史

| 版本 | 日期 | 更新内容 |
|------|------|----------|
| 0.1.0 | 2026-03 | 初始版本，支持基本的 RAG 功能 |

---

## 许可证

MIT License
