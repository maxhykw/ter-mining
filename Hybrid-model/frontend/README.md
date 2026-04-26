# Frontend — TER Synthetic Dataset Generator

React single-page application that provides a graphical interface for the
Hybrid-model dataset generator backend.  
Built with **React 19** + **TypeScript** + **Vite 8** + **Tailwind CSS v4**.

---

## Directory Structure

```
frontend/
├── public/                      # Static assets served as-is
├── src/
│   ├── api/
│   │   └── client.ts            # All HTTP + SSE calls to the backend API
│   ├── components/
│   │   ├── GeneratorForm.tsx    # Main configuration form (FIM / HUIM)
│   │   ├── JobStatus.tsx        # Real-time job progress panel (SSE)
│   │   ├── JobHistory.tsx       # Sidebar list of all submitted jobs
│   │   ├── LogViewer.tsx        # Terminal-style log display
│   │   ├── ResultsPanel.tsx     # Tab container for all result views
│   │   ├── DatasetPreview.tsx   # Paginated transaction table with item names
│   │   ├── ChartsPanel.tsx      # Item frequency + length distribution charts
│   │   ├── GroundTruthTable.tsx # Target vs actual support/utility comparison
│   │   └── ValidationPanel.tsx  # Step 1 structural + Step 2 statistical results
│   ├── types/
│   │   └── api.ts               # TypeScript interfaces mirroring backend schemas
│   ├── App.tsx                  # Root layout (two-column: form | results)
│   ├── index.css                # Tailwind import + global resets
│   └── main.tsx                 # React entry point
├── index.html
├── vite.config.ts               # Vite config: Tailwind plugin + API proxy
├── tsconfig.json
└── package.json
```

---

## Quick Start

### Prerequisites

- Node.js ≥ 18  
- The backend must be running on port 8000 (see `backend/README.md`)

### 1. Install dependencies

```bash
cd frontend
npm install
```

### 2. Start the development server

```bash
npm run dev
```

The app is available at <http://localhost:5173>.

All requests to `/api/*` are transparently proxied to
`http://localhost:8000` via Vite's built-in proxy — **no CORS configuration
needed during development**.

### 3. Production build

```bash
npm run build      # outputs to frontend/dist/
npm run preview    # serve the production build locally
```

---

## UI Overview

The interface is divided into two columns:

```
┌──────────────────────────┬────────────────────────────────────────────────────┐
│   Configuration (left)   │   Job Results (right)                              │
│                          │                                                    │
│  ┌────────────────────┐  │  ┌──────────────────────────────────────────────┐  │
│  │  Mode selector     │  │  │  Status badge + progress bar                 │  │
│  │  FIM  |  HUIM      │  │  │  Terminal log (SSE stream)                   │  │
│  ├────────────────────┤  │  │  ────────────────────────────────────────    │  │
│  │  Dataset params    │  │  │  Tab bar (when done):                        │  │
│  │  Statistical model │  │  │  Overview | Validation | Dataset |           │  │
│  │  LLM settings      │  │  │  Charts   | Ground Truth | Files             │  │
│  │  Ground-truth      │  │  └──────────────────────────────────────────────┘  │
│  │  HUIM params       │  │                                                    │
│  ├────────────────────┤  │                                                    │
│  │  Generate button   │  │                                                    │
│  └────────────────────┘  │                                                    │
│                          │                                                    │
│  ┌────────────────────┐  │                                                    │
│  │  Job History       │  │                                                    │
│  │  (click to switch) │  │                                                    │
│  └────────────────────┘  │                                                    │
└──────────────────────────┴────────────────────────────────────────────────────┘
```

---

## Component Reference

### GeneratorForm (`src/components/GeneratorForm.tsx`)

Handles all user-configurable parameters, organised into collapsible sections:

| Section | Parameters |
|---------|-----------|
| Dataset Parameters | `num_transactions`, `num_items`, `avg_length`, `density`, `noise_ratio`, `pattern_overlap` |
| Statistical Model | `powerlaw_alpha`, `length_distribution`, `random_seed` |
| LLM Settings | `provider`, `domain`, `generate_names`, `generate_patterns`, `num_patterns`, `use_mock_llm` |
| Ground-truth Patterns | Dynamic list of `{itemset, target_support}` entries (FIM only) |
| HUIM Parameters | `profit_distribution`, `profit_range`, `quantity_distribution`, `quantity_range`, `min_utility_threshold`, `decouple_ratio`, ground-truth HUIs |

Switching between **FIM** and **HUIM** resets the form to the respective
default values defined in `src/types/api.ts`.

---

### JobStatus (`src/components/JobStatus.tsx`)

Opened automatically after a job is submitted.  
Opens an `EventSource` to `GET /api/jobs/{job_id}/stream` and appends each
incoming log line to `LogViewer`.  Once the stream sends the `[STATUS:done]`
or `[STATUS:error]` sentinel, it closes the connection and does a final
`GET /api/jobs/{job_id}` to retrieve the complete result.

---

### ResultsPanel (`src/components/ResultsPanel.tsx`)

Tab container displayed when a job reaches `done` status.  
Renders up to six tabs depending on which output files are available:

| Tab | Condition | Content |
|-----|-----------|---------|
| **Overview** | always | Statistics metric cards + validation summary card |
| **Validation** | `validation` file present | Step 1 & Step 2 validation results |
| **Dataset** | always | Paginated transaction table (`DatasetPreview`) |
| **Charts** | always | Frequency + length distribution charts (`ChartsPanel`) |
| **Ground Truth** | `groundtruth` file present | Target vs actual table (`GroundTruthTable`) |
| **Files** | always | Download links for all output files |

The **Validation** tab label carries a green or red dot reflecting the
overall pass/fail status so the user sees the verdict without switching tabs.

---

### DatasetPreview (`src/components/DatasetPreview.tsx`)

Fetches the raw `.dat` dataset file and optionally the `item_names.json`
mapping. Parses the SPMF format (one transaction per line, space-separated
item IDs) and displays a paginated table:

| Column | Content |
|--------|---------|
| # | Transaction index |
| Items | Item badges resolved to human-readable names when available |
| Length | Number of items in the transaction |

Page size is 20 rows; navigation arrows allow browsing the full dataset.

---

### ChartsPanel (`src/components/ChartsPanel.tsx`)

Fetches the dataset and optionally item names; computes distributions
entirely on the client side:

| Chart | Description |
|-------|-------------|
| **Top-25 item frequency** | Bar chart of the 25 most frequent items, coloured with a purple gradient to highlight the power-law dominance |
| **Transaction length distribution** | Histogram of transaction sizes |

Both charts use **Recharts** and are fully responsive.

---

### GroundTruthTable (`src/components/GroundTruthTable.tsx`)

Fetches `groundtruth.json` and optionally `item_names.json`.

- **FIM mode** — table of patterns with `target_support`, `actual_support`,
  and a Δ badge coloured green (≤ 5 pp), amber (≤ 10 pp), or red (> 10 pp).
- **HUIM mode** — table of high-utility itemsets with `target_utility` and
  `actual_utility`.

---

### ValidationPanel (`src/components/ValidationPanel.tsx`)

Fetches `validation.json` (produced automatically by the backend after each
generation) and the raw dataset file.

#### Step 1 — Structural Validation

A four-row table comparing target vs actual values for the four structural
parameters, with error percentages colour-coded against the thresholds
defined in TER_DS §2.3:

| Parameter | Threshold |
|-----------|-----------|
| Transactions \|D\| | < 1 % |
| Items \|I\| | < 5 % |
| Avg length l̄ | < 10 % |
| Density ρ | < 15 % |

Colours: green ≤ half-threshold · amber ≤ threshold · red > threshold.

#### Step 2 — Statistical Validation

Three metric cards:

| Metric | Pass condition |
|--------|---------------|
| Power-law α | α ∈ [1.5, 3.0] |
| KS statistic | informational (goodness-of-fit) |
| Length skewness | skewness ≥ 1.0 |

For HUIM jobs a fourth card shows the **80/20 profit rule** check.

Two interactive charts computed from the dataset:

- **Log-log rank-frequency scatter plot** — rank (x-axis, log scale) vs
  occurrence count (y-axis, log scale).  A straight line confirms power-law
  (Zipf) behaviour; the fitted α is shown as an annotation.
- **Transaction length histogram** — bar chart with a dashed mean reference
  line and skewness value in the subtitle.

---

### LogViewer (`src/components/LogViewer.tsx`)

Displays backend log lines in a dark terminal-style box.  
Auto-scrolls to the latest line as new events arrive over the SSE stream.

---

### JobHistory (`src/components/JobHistory.tsx`)

Polls `GET /api/jobs` once on mount and whenever a new job is submitted
(`refreshTrigger` prop).  Each row shows the job ID, a coloured status dot
(grey / pulsing-indigo / green / red), and a progress percentage.
Clicking a row switches the right panel to that job's `JobStatus`.

---

## Backend Integration for Validation

Validation is triggered automatically by the backend at the end of every
generation run (see `generator/generate.py::_run_validation()`).

The function calls:
1. `Validator.validate_structural()` — computes |D|, |I|, l̄, ρ errors.
2. `Validator.validate_statistical(generate_plots=False)` — fits the
   power-law exponent (MLE + KS test via `scipy`) and computes skewness.

Results are saved as `dataset_validation.json` alongside the other output
files and exposed through the standard `GET /api/download/{job_id}/validation`
endpoint.  If the validator raises an exception (e.g., missing `scipy`),
the generation still completes and the Validation tab is simply hidden.

---

## API Communication (`src/api/client.ts`)

All backend calls go through `src/api/client.ts`.  During development, the
Vite proxy rewrites `/api/*` → `http://localhost:8000/api/*`.

| Function | Method | Endpoint | Description |
|----------|--------|----------|-------------|
| `checkHealth()` | GET | `/api/health` | Liveness check |
| `submitGenerate(body)` | POST | `/api/generate` | Submit a generation job |
| `getExampleConfigs()` | GET | `/api/configs/examples` | Load built-in example configs |
| `listJobs()` | GET | `/api/jobs` | List all jobs |
| `getJobStatus(id)` | GET | `/api/jobs/{id}` | Poll a single job |
| `openJobStream(id)` | SSE | `/api/jobs/{id}/stream` | Real-time log stream |
| `downloadUrl(id, key)` | — | `/api/download/{id}/{key}` | Build a download URL |

### Job polling strategy

The frontend uses a **hybrid approach** rather than pure polling or pure SSE:

1. **SSE stream** — receives log lines in real time with minimal latency.
2. **HTTP poll** — triggered on each SSE message to refresh `progress` and
   other fields that the stream does not carry.
3. **Final HTTP fetch** — performed once after the SSE sentinel closes the
   stream, to obtain the complete `result` object (including `files` keys).

---

## TypeScript Types (`src/types/api.ts`)

All interfaces mirror the Pydantic schemas in `backend/schemas.py` exactly,
so the two stay in sync by convention.

```
GenerateRequest
├── LLMConfig
├── StatisticalConfig
├── GroundTruthPattern[]
├── GroundTruthHUI[]        (HUIM only)
└── HUIMConfig              (HUIM only)

JobStatusResponse
├── JobStatus               ("pending" | "running" | "done" | "error")
└── JobResult
    ├── statistics: Record<string, number | string>
    └── files:      Record<string, string>
        ├── dataset
        ├── groundtruth     (when patterns were defined)
        ├── item_names      (when LLM name generation was enabled)
        ├── metadata
        ├── validation      (always, if scipy is available)
        ├── profits         (HUIM only)
        └── decoupling      (HUIM only)
```

`DEFAULT_FIM_REQUEST` and `DEFAULT_HUIM_REQUEST` are exported constants
used to reset the form when the user switches modes.

---

## Tech Stack

| Library | Version | Role |
|---------|---------|------|
| React | 19 | UI framework |
| TypeScript | 5 | Static typing |
| Vite | 8 | Dev server + bundler |
| Tailwind CSS | 4 | Utility-first styling (via `@tailwindcss/vite` plugin) |
| Recharts | latest | Charts (BarChart, ScatterChart with log scale) |
| Lucide React | latest | Icon set |

No state management library (Redux, Zustand, etc.) is used — all state
lives in `useState` hooks at the component level.

---

## Design Notes

- **No routing** — the app is a single view.  Tab and job switching are
  handled by `useState` in `App.tsx` and `ResultsPanel.tsx` respectively.
- **No bundled HTTP client** — the native `fetch` API is used directly.
  The wrapper in `client.ts` reads the FastAPI `detail` field on non-OK
  responses and re-throws as a standard `Error`.
- **SSE via native `EventSource`** — `openJobStream` constructs and returns
  an `EventSource`; the caller is responsible for closing it on unmount.
- **Client-side data processing** — item frequency, length distribution,
  log-log rank-frequency data, and mean line position are all computed in
  the browser from the raw `.dat` file.  No extra backend endpoints are
  needed, and the browser cache avoids redundant fetches when multiple
  tabs display the same job.
- **Validation charts are frontend-only** — the backend only stores the
  fitted α and skewness scalars in `validation.json`.  The log-log scatter
  and length histogram are drawn by the frontend from the raw dataset,
  keeping the JSON payload small.
- **Proxy in development** — `vite.config.ts` forwards all `/api` requests
  to `http://localhost:8000`.  In production, configure nginx or Caddy to
  do the same.

---

---

# 前端 — TER 合成数据集生成器（中文版）

基于 **React 19 + TypeScript + Vite 8 + Tailwind CSS v4** 构建的单页应用，为 Hybrid-model 后端提供图形化操作界面。

---

## 目录结构

```
frontend/
├── public/                      # 静态资源（直接对外提供）
├── src/
│   ├── api/
│   │   └── client.ts            # 所有 HTTP + SSE 调用封装
│   ├── components/
│   │   ├── GeneratorForm.tsx    # 主配置表单（FIM / HUIM）
│   │   ├── JobStatus.tsx        # 实时任务进度面板（SSE）
│   │   ├── JobHistory.tsx       # 已提交任务侧边栏列表
│   │   ├── LogViewer.tsx        # 终端风格日志展示
│   │   ├── ResultsPanel.tsx     # 标签页容器（所有结果视图的入口）
│   │   ├── DatasetPreview.tsx   # 分页事务表格（含商品名解析）
│   │   ├── ChartsPanel.tsx      # 频率分布 + 长度分布图表
│   │   ├── GroundTruthTable.tsx # 目标 vs 实际 support/utility 对比表
│   │   └── ValidationPanel.tsx  # Step 1 结构验证 + Step 2 统计验证
│   ├── types/
│   │   └── api.ts               # TypeScript 接口（镜像后端 Pydantic 模型）
│   ├── App.tsx                  # 根布局（两栏：配置 | 结果）
│   ├── index.css                # Tailwind 导入 + 全局样式重置
│   └── main.tsx                 # React 入口
├── index.html
├── vite.config.ts               # Vite 配置：Tailwind 插件 + API 代理
├── tsconfig.json
└── package.json
```

---

## 快速启动

### 前提条件

- Node.js ≥ 18  
- 后端服务运行在 8000 端口（参见 `backend/README.md`）

### 1. 安装依赖

```bash
cd frontend
npm install
```

### 2. 启动开发服务器

```bash
npm run dev
```

应用运行于 <http://localhost:5173>。所有 `/api/*` 请求由 Vite 内置代理透明转发至 `http://localhost:8000`，**开发阶段无需额外 CORS 配置**。

### 3. 生产构建

```bash
npm run build      # 输出到 frontend/dist/
npm run preview    # 本地预览生产包
```

---

## 界面说明

```
┌──────────────────────────┬────────────────────────────────────────────────────┐
│     配置区（左栏）        │     任务结果（右栏）                                │
│                          │                                                    │
│  ┌────────────────────┐  │  ┌──────────────────────────────────────────────┐  │
│  │  模式选择器         │  │  │  状态标签 + 进度条                           │  │
│  │  FIM  |  HUIM      │  │  │  终端日志（SSE 流式）                        │  │
│  ├────────────────────┤  │  │  ────────────────────────────────────────    │  │
│  │  数据集参数         │  │  │  完成后显示标签页：                          │  │
│  │  统计模型           │  │  │  概览 | 验证 | 数据集 |                     │  │
│  │  LLM 设置          │  │  │  图表 | Ground Truth | 文件                  │  │
│  │  Ground-truth 模式 │  │  └──────────────────────────────────────────────┘  │
│  │  HUIM 参数         │  │                                                    │
│  ├────────────────────┤  │                                                    │
│  │  生成按钮           │  │                                                    │
│  └────────────────────┘  │                                                    │
│                          │                                                    │
│  ┌────────────────────┐  │                                                    │
│  │  任务历史列表       │  │                                                    │
│  │  （点击切换查看）   │  │                                                    │
│  └────────────────────┘  │                                                    │
└──────────────────────────┴────────────────────────────────────────────────────┘
```

---

## 组件说明

### GeneratorForm（`src/components/GeneratorForm.tsx`）

将所有可配置参数整理为可折叠分区：

| 分区 | 参数 |
|------|------|
| 数据集参数 | `num_transactions`、`num_items`、`avg_length`、`density`、`noise_ratio`、`pattern_overlap` |
| 统计模型 | `powerlaw_alpha`、`length_distribution`、`random_seed` |
| LLM 设置 | `provider`、`domain`、`generate_names`、`generate_patterns`、`num_patterns`、`use_mock_llm` |
| Ground-truth 模式 | 动态列表（FIM 专属），每项为 `{itemset, target_support}` |
| HUIM 参数 | `profit_distribution`、`profit_range`、`quantity_distribution`、`quantity_range`、`min_utility_threshold`、`decouple_ratio`、Ground-truth HUI 列表 |

点击 **FIM / HUIM** 切换时，表单重置为 `src/types/api.ts` 中定义的对应默认值。

---

### JobStatus（`src/components/JobStatus.tsx`）

提交任务后自动打开，建立 SSE 连接实时接收日志。收到完成哨兵后发起最后一次 HTTP 请求获取完整结果，随即渲染 `ResultsPanel`。

---

### ResultsPanel（`src/components/ResultsPanel.tsx`）

任务完成后显示的标签页容器，最多包含六个标签：

| 标签 | 显示条件 | 内容 |
|------|----------|------|
| **概览** | 始终 | 统计指标卡片 + 验证摘要卡（PASS/FAIL） |
| **验证** | 存在 `validation` 文件 | Step 1 & Step 2 验证结果 |
| **数据集** | 始终 | 分页事务表格 |
| **图表** | 始终 | 频率分布 + 长度分布图 |
| **Ground Truth** | 存在 `groundtruth` 文件 | 目标 vs 实际对比表 |
| **文件** | 始终 | 所有输出文件下载链接 |

验证标签页的标题旁带有绿色（通过）或红色（失败）状态圆点，无需切换即可感知结果。

---

### DatasetPreview（`src/components/DatasetPreview.tsx`）

拉取 `.dat` 文件与 `item_names.json`，在浏览器端解析 SPMF 格式（每行一条事务，空格分隔 item ID），以分页表格呈现：

- **#** 列：事务序号  
- **Items** 列：item ID 解析为商品名后以彩色标签显示  
- **Length** 列：事务长度

每页 20 行，支持翻页导航。

---

### ChartsPanel（`src/components/ChartsPanel.tsx`）

在浏览器端从原始数据集计算分布，无需额外 API：

| 图表 | 说明 |
|------|------|
| **Top-25 高频商品** | 条形图，渐变紫色展示幂律主导现象 |
| **事务长度分布** | 直方图，展示长度的整体分布形态 |

---

### GroundTruthTable（`src/components/GroundTruthTable.tsx`）

- **FIM 模式**：展示各模式的目标 support、实际 support 及误差 Δ（绿 ≤5pp / 橙 ≤10pp / 红 >10pp）
- **HUIM 模式**：展示各高效用项集的目标 utility 与实际 utility

---

### ValidationPanel（`src/components/ValidationPanel.tsx`）

拉取后端自动生成的 `validation.json` 与原始数据集，展示两步验证结果：

#### Step 1 — 结构验证

四行表格，对比目标值与实际值，误差百分比按阈值着色：

| 参数 | 阈值 |
|------|------|
| 事务数 \|D\| | < 1% |
| 项目数 \|I\| | < 5% |
| 平均长度 l̄ | < 10% |
| 密度 ρ | < 15% |

#### Step 2 — 统计验证

三张指标卡（HUIM 多一张 80/20 规则卡）+ 两张图表：

- **Log-Log 秩频率散点图**（双对数坐标，ScatterChart）：直线验证幂律/Zipf 行为，标注拟合的 α 值
- **事务长度直方图**（BarChart）：带均值参考线，副标题显示偏度值

---

## 后端验证集成

每次生成结束后，`generator/generate.py` 中的 `_run_validation()` 自动执行：

1. `Validator.validate_structural()` — 计算四项结构误差
2. `Validator.validate_statistical(generate_plots=False)` — 通过 `scipy` MLE 拟合幂律指数并计算偏度

结果保存为 `dataset_validation.json`，通过标准 `GET /api/download/{job_id}/validation` 端点下载。若 `scipy` 不可用或验证抛出异常，生成任务仍正常完成，前端自动隐藏验证标签页。

---

## API 通信（`src/api/client.ts`）

| 函数 | 方法 | 端点 | 说明 |
|------|------|------|------|
| `checkHealth()` | GET | `/api/health` | 存活检查 |
| `submitGenerate(body)` | POST | `/api/generate` | 提交生成任务 |
| `getExampleConfigs()` | GET | `/api/configs/examples` | 获取内置示例配置 |
| `listJobs()` | GET | `/api/jobs` | 列出所有任务 |
| `getJobStatus(id)` | GET | `/api/jobs/{id}` | 轮询单个任务 |
| `openJobStream(id)` | SSE | `/api/jobs/{id}/stream` | 实时日志流 |
| `downloadUrl(id, key)` | — | `/api/download/{id}/{key}` | 构造下载 URL |

---

## TypeScript 类型（`src/types/api.ts`）

```
GenerateRequest
├── LLMConfig
├── StatisticalConfig
├── GroundTruthPattern[]
├── GroundTruthHUI[]        （HUIM 专属）
└── HUIMConfig              （HUIM 专属）

JobStatusResponse
├── JobStatus               （"pending" | "running" | "done" | "error"）
└── JobResult
    ├── statistics: Record<string, number | string>
    └── files:      Record<string, string>
        ├── dataset
        ├── groundtruth     （定义了模式时存在）
        ├── item_names      （启用 LLM 命名时存在）
        ├── metadata
        ├── validation      （scipy 可用时始终存在）
        ├── profits         （HUIM 专属）
        └── decoupling      （HUIM 专属）
```

---

## 技术选型

| 库 | 版本 | 用途 |
|----|------|------|
| React | 19 | UI 框架 |
| TypeScript | 5 | 静态类型检查 |
| Vite | 8 | 开发服务器 + 打包工具 |
| Tailwind CSS | 4 | 原子化 CSS（`@tailwindcss/vite` 插件） |
| Recharts | latest | 图表（BarChart / ScatterChart 双对数坐标） |
| Lucide React | latest | 图标库 |

未引入 Redux、Zustand 等状态管理库，所有状态通过 `useState` 在组件层管理。

---

## 设计说明

- **无路由** — 单视图应用，标签与任务切换均通过 `useState` 实现。
- **无第三方 HTTP 客户端** — 直接使用原生 `fetch`；封装层读取 FastAPI `detail` 字段，以标准 `Error` 抛出。
- **SSE 使用原生 `EventSource`** — `openJobStream` 返回 `EventSource` 实例，由调用方在 `useEffect` 清理函数中负责关闭。
- **客户端数据处理** — 商品频率、长度分布、Log-Log 数据、均值参考线均在浏览器端从原始 `.dat` 文件计算，无需额外 API，且浏览器缓存避免同一任务重复请求。
- **验证图表纯前端绘制** — 后端仅在 `validation.json` 中存储拟合的 α 和偏度标量；Log-Log 散点图与长度直方图由前端从数据集绘制，JSON 保持轻量。
- **开发代理** — `vite.config.ts` 将所有 `/api` 请求转发至 `http://localhost:8000`；生产环境需在 nginx 或 Caddy 中配置相同的反向代理规则。
