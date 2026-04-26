# Backend API — TER Synthetic Dataset Generator

REST API that exposes the Hybrid-model generator as an HTTP service.  
Built with **FastAPI** + **Uvicorn**; wraps `generator/generate.py` with zero breaking changes.

---

## Directory Structure

```
backend/
├── main.py                  # FastAPI application & CORS configuration
├── schemas.py               # Pydantic request/response models
├── routers/
│   ├── generate.py          # POST /api/generate, GET /api/configs/examples
│   ├── jobs.py              # GET  /api/jobs, /api/jobs/{id}, /api/jobs/{id}/stream
│   └── files.py             # GET  /api/download/{job_id}/{file_key}
└── services/
    └── job_manager.py       # Background thread pool, in-memory job store
```

Generated datasets land in `datasets/jobs/{job_id}/`.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. (Optional) Set your LLM API key

```bash
# configs/api_keys.yaml
deepseek:
  api_key: "your-key-here"
```

If no key is present, pass `"use_mock_llm": true` in every request to skip LLM calls.

### 3. Launch

```bash
# Run from the project root (Hybrid-model/)
uvicorn backend.main:app --reload --port 8000
```

- Swagger UI: <http://localhost:8000/docs>
- ReDoc:       <http://localhost:8000/redoc>

---

## API Reference

### Health

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/health` | Liveness check — returns `{"status": "ok"}` |

---

### Generation

#### `POST /api/generate`

Submit a dataset generation job.  Returns **202 Accepted** immediately.

**Request body** (`application/json`):

```jsonc
{
  // ── Mode ──────────────────────────────────────────────
  "mode": "fim",                  // "fim" | "huim"

  // ── Structural parameters ─────────────────────────────
  "num_transactions": 1000,       // 100 – 100 000
  "num_items":        200,        // 20  – 5 000
  "avg_length":       8.0,        // 2.0 – 30.0
  "density":          0.04,       // 0.001 – 0.4
  "noise_ratio":      0.15,       // 0.0 – 1.0
  "pattern_overlap":  0.0,        // 0.0 – 1.0

  // ── Ground-truth patterns (FIM) ───────────────────────
  "groundtruth": [
    { "itemset": [3, 17, 42], "target_support": 0.25 },
    { "itemset": [5, 99],     "target_support": 0.10 }
  ],

  // ── LLM settings ──────────────────────────────────────
  "llm": {
    "provider":         "deepseek",     // "openai" | "deepseek" | "gemini"
    "domain":           "grocery_store",
    "generate_names":   true,
    "generate_patterns": false,
    "num_patterns":     5
  },

  // ── Statistical settings ──────────────────────────────
  "statistical": {
    "powerlaw_alpha":       2.0,
    "length_distribution":  "negative_binomial",  // | "geometric" | "uniform"
    "random_seed":          42
  },

  // ── HUIM-only (required when mode = "huim") ───────────
  "huim": {
    "profit_distribution":   "power_law",   // | "uniform"
    "profit_range":          [1, 100],
    "quantity_distribution": "uniform",
    "quantity_range":        [1, 5],
    "min_utility_threshold": 3000,
    "decouple_ratio":        0.30,
    "ground_truth_huis": [
      { "itemset": [3, 17], "target_utility": 5000 }
    ]
  },

  // ── Dev / demo flag ───────────────────────────────────
  "use_mock_llm": false           // true = skip LLM calls entirely
}
```

**Response** `202`:
```json
{ "job_id": "a3f9c1b20d4e" }
```

---

#### `GET /api/configs/examples`

Returns the built-in FIM and HUIM example configs (from `configs/`).  
Useful for pre-filling the frontend form.

**Response** `200`:
```json
{
  "fim":  { "mode": "fim",  "num_transactions": 1000, ... },
  "huim": { "mode": "huim", "num_transactions": 1000, ... }
}
```

---

### Jobs

#### `GET /api/jobs`

List all submitted jobs (most recent first).

**Response** `200`:
```json
[
  { "job_id": "a3f9c1b20d4e", "status": "done",    "progress": 1.0 },
  { "job_id": "bb712c003e1f", "status": "running",  "progress": 0.4 }
]
```

---

#### `GET /api/jobs/{job_id}`

Poll a single job.

| Field | Type | Description |
|-------|------|-------------|
| `job_id` | string | Unique identifier |
| `status` | `pending` \| `running` \| `done` \| `error` | Current state |
| `progress` | float 0–1 | Rough progress fraction |
| `logs` | string[] | Timestamped log lines |
| `result` | object \| null | Populated when `status = "done"` |
| `error` | string \| null | Populated when `status = "error"` |

**`result` object** (when done):
```json
{
  "statistics": {
    "num_transactions": 1000,
    "num_items":        187,
    "avg_length":       8.12,
    "actual_density":   0.0408,
    "target_density":   0.04
  },
  "files": {
    "dataset":     "dataset.dat",
    "groundtruth": "dataset_groundtruth.json",
    "item_names":  "dataset_item_names.json",
    "metadata":    "dataset_metadata.json"
    // HUIM also adds: "profits", "decoupling"
  }
}
```

Use the `files` keys with `/api/download/{job_id}/{file_key}` to fetch each file.

**Example** (curl):
```bash
curl http://localhost:8000/api/jobs/a3f9c1b20d4e
```

---

#### `GET /api/jobs/{job_id}/stream`

**Server-Sent Events** — real-time log stream for the job.  
Each event is a timestamped log line.  The stream closes with a
`[STATUS:done]` or `[STATUS:error]` sentinel when the job finishes.

**JavaScript example**:
```js
const es = new EventSource('/api/jobs/a3f9c1b20d4e/stream');
es.onmessage = (e) => console.log(e.data);
es.onerror   = () => es.close();
```

---

### Files

#### `GET /api/download/{job_id}/{file_key}`

Download one output file.

`file_key` is one of the keys in `result.files`:

| Key | File | Format |
|-----|------|--------|
| `dataset` | `.dat` | SPMF transaction format |
| `groundtruth` | `_groundtruth.json` | Patterns + actual support/utility |
| `item_names` | `_item_names.json` | `{item_id: "name"}` mapping |
| `metadata` | `_metadata.json` | Full config + statistics snapshot |
| `profits` *(HUIM)* | `_profits.txt` | SPMF profit table |
| `decoupling` *(HUIM)* | `_decoupling.json` | Decoupling table |

**Example**:
```bash
# Download the .dat file
curl -O http://localhost:8000/api/download/a3f9c1b20d4e/dataset

# Download ground-truth JSON
curl -O http://localhost:8000/api/download/a3f9c1b20d4e/groundtruth
```

---

## Job Lifecycle

```
POST /api/generate
        │
        ▼  202 Accepted + job_id
  ┌─────────────┐
  │   pending   │  (thread about to start)
  └──────┬──────┘
         │
         ▼
  ┌─────────────┐
  │   running   │  <- poll GET /api/jobs/{id}  or  stream GET /api/jobs/{id}/stream
  └──────┬──────┘
         │
    ┌────┴────┐
    ▼         ▼
  done      error
  result    error
  populated message
```

---

## Design Notes

- **No database** — jobs are stored in an in-memory dict.  Restarting the server clears all job history; output files on disk remain.
- **Thread safety** — all writes to `JobState` go through a `threading.Lock`.
- **Generator unchanged** — `generator/generate.py::generate_dataset()` was only extended with an optional `log_callback` parameter (backwards-compatible); all CLI usage is unaffected.
- **Output isolation** — each job writes to `datasets/jobs/{job_id}/`, preventing collisions between concurrent jobs.

---

---

# 后端 API — TER 合成数据集生成器（中文版）

将 Hybrid-model 生成器封装为 HTTP 服务的 REST API。  
基于 **FastAPI** + **Uvicorn** 构建，对 `generator/generate.py` **零破坏性改动**。

---

## 目录结构

```
backend/
├── main.py                  # FastAPI 应用入口 & CORS 配置
├── schemas.py               # Pydantic 请求/响应模型
├── routers/
│   ├── generate.py          # POST /api/generate, GET /api/configs/examples
│   ├── jobs.py              # GET  /api/jobs, /api/jobs/{id}, /api/jobs/{id}/stream
│   └── files.py             # GET  /api/download/{job_id}/{file_key}
└── services/
    └── job_manager.py       # 后台线程池，内存任务存储
```

生成的数据集保存在 `datasets/jobs/{job_id}/`。

---

## 快速启动

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. （可选）配置 LLM API Key

```yaml
# configs/api_keys.yaml
deepseek:
  api_key: "your-key-here"
```

若没有 API Key，可在请求中传 `"use_mock_llm": true` 跳过所有 LLM 调用。

### 3. 启动服务

```bash
# 在项目根目录（Hybrid-model/）下执行
uvicorn backend.main:app --reload --port 8000
```

- Swagger 交互文档：<http://localhost:8000/docs>
- ReDoc 文档：<http://localhost:8000/redoc>

---

## API 说明

### 健康检查

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/health` | 存活检查，返回 `{"status": "ok"}` |

---

### 生成任务

#### `POST /api/generate`

提交一个数据集生成任务，立即返回 **202 Accepted**。

**请求体** (`application/json`):

```jsonc
{
  // ── 模式 ──────────────────────────────────────────────
  "mode": "fim",                  // "fim"（频繁项集挖掘）| "huim"（高效用项集挖掘）

  // ── 结构参数 ──────────────────────────────────────────
  "num_transactions": 1000,       // 事务数量：100 – 100 000
  "num_items":        200,        // 词表大小：20 – 5 000
  "avg_length":       8.0,        // 平均事务长度：2.0 – 30.0
  "density":          0.04,       // 密度 ρ：0.001 – 0.4
  "noise_ratio":      0.15,       // 无模式事务比例：0.0 – 1.0
  "pattern_overlap":  0.0,        // 模式间共享项比例：0.0 – 1.0

  // ── Ground-truth 模式（FIM 模式）─────────────────────
  "groundtruth": [
    { "itemset": [3, 17, 42], "target_support": 0.25 },
    { "itemset": [5, 99],     "target_support": 0.10 }
  ],

  // ── LLM 设置 ──────────────────────────────────────────
  "llm": {
    "provider":          "deepseek",     // "openai" | "deepseek" | "gemini"
    "domain":            "grocery_store",
    "generate_names":    true,           // 是否让 LLM 生成商品名
    "generate_patterns": false,          // 是否让 LLM 自动生成 ground-truth 模式
    "num_patterns":      5
  },

  // ── 统计设置 ──────────────────────────────────────────
  "statistical": {
    "powerlaw_alpha":      2.0,
    "length_distribution": "negative_binomial",  // | "geometric" | "uniform"
    "random_seed":         42
  },

  // ── HUIM 专属（mode = "huim" 时必填）─────────────────
  "huim": {
    "profit_distribution":   "power_law",   // | "uniform"
    "profit_range":          [1, 100],
    "quantity_distribution": "uniform",
    "quantity_range":        [1, 5],
    "min_utility_threshold": 3000,
    "decouple_ratio":        0.30,
    "ground_truth_huis": [
      { "itemset": [3, 17], "target_utility": 5000 }
    ]
  },

  // ── 开发/演示开关 ─────────────────────────────────────
  "use_mock_llm": false           // true = 跳过所有 LLM 调用（测试用）
}
```

**响应** `202`:
```json
{ "job_id": "a3f9c1b20d4e" }
```

---

#### `GET /api/configs/examples`

返回内置的 FIM 和 HUIM 示例配置（来自 `configs/` 目录），可用于前端表单预填充。

**响应** `200`:
```json
{
  "fim":  { "mode": "fim",  "num_transactions": 1000, ... },
  "huim": { "mode": "huim", "num_transactions": 1000, ... }
}
```

---

### 任务查询

#### `GET /api/jobs`

列出所有已提交的任务（最新在前）。

**响应** `200`:
```json
[
  { "job_id": "a3f9c1b20d4e", "status": "done",    "progress": 1.0 },
  { "job_id": "bb712c003e1f", "status": "running",  "progress": 0.4 }
]
```

---

#### `GET /api/jobs/{job_id}`

轮询单个任务的状态。

| 字段 | 类型 | 说明 |
|------|------|------|
| `job_id` | string | 任务唯一标识符 |
| `status` | `pending` \| `running` \| `done` \| `error` | 当前状态 |
| `progress` | float 0–1 | 进度估计值 |
| `logs` | string[] | 带时间戳的日志行 |
| `result` | object \| null | `status = "done"` 时填充 |
| `error` | string \| null | `status = "error"` 时填充 |

**`result` 对象**（任务完成后）：
```json
{
  "statistics": {
    "num_transactions": 1000,
    "num_items":        187,
    "avg_length":       8.12,
    "actual_density":   0.0408,
    "target_density":   0.04
  },
  "files": {
    "dataset":     "dataset.dat",
    "groundtruth": "dataset_groundtruth.json",
    "item_names":  "dataset_item_names.json",
    "metadata":    "dataset_metadata.json"
    // HUIM 模式还会有：  "profits", "decoupling"
  }
}
```

用 `files` 中的 key 配合 `/api/download/{job_id}/{file_key}` 下载对应文件。

**curl 示例**:
```bash
curl http://localhost:8000/api/jobs/a3f9c1b20d4e
```

---

#### `GET /api/jobs/{job_id}/stream`

**Server-Sent Events**，实时推送任务日志。  
每个事件是一行带时间戳的日志。任务结束时推送 `[STATUS:done]` 或 `[STATUS:error]` 哨兵关闭流。

**前端 JS 示例**：
```js
const es = new EventSource('/api/jobs/a3f9c1b20d4e/stream');
es.onmessage = (e) => console.log(e.data);
es.onerror   = () => es.close();
```

---

### 文件下载

#### `GET /api/download/{job_id}/{file_key}`

下载任务生成的单个输出文件。

`file_key` 取 `result.files` 中的键名：

| Key | 文件 | 格式 |
|-----|------|------|
| `dataset` | `.dat` | SPMF 事务格式 |
| `groundtruth` | `_groundtruth.json` | 模式 + 实际 support/utility |
| `item_names` | `_item_names.json` | `{item_id: "商品名"}` 映射 |
| `metadata` | `_metadata.json` | 完整配置 + 统计快照 |
| `profits` *(HUIM)* | `_profits.txt` | SPMF profit 表 |
| `decoupling` *(HUIM)* | `_decoupling.json` | 解耦表 |

**curl 示例**：
```bash
# 下载 .dat 数据集
curl -O http://localhost:8000/api/download/a3f9c1b20d4e/dataset

# 下载 ground-truth JSON
curl -O http://localhost:8000/api/download/a3f9c1b20d4e/groundtruth
```

---

## 任务生命周期

```
POST /api/generate
        │
        ▼  202 Accepted + job_id
  ┌─────────────┐
  │   pending   │  （线程即将启动）
  └──────┬──────┘
         │
         ▼
  ┌─────────────┐
  │   running   │  ← 轮询 GET /api/jobs/{id}  或  订阅 GET /api/jobs/{id}/stream
  └──────┬──────┘
         │
    ┌────┴────┐
    ▼         ▼
  done      error
  result    error
  已填充     消息
```

---

## 设计说明

- **无数据库** — 任务状态存储在内存字典中，重启服务后历史清空，但磁盘上的输出文件不受影响。
- **线程安全** — 所有对 `JobState` 的写操作均通过 `threading.Lock` 保护。
- **生成器代码零破坏** — `generator/generate.py` 的 `generate_dataset()` 仅新增了可选参数 `log_callback`（向后兼容），所有 CLI 用法完全不受影响。
- **输出隔离** — 每个任务写入独立目录 `datasets/jobs/{job_id}/`，多任务并发时不会冲突。
