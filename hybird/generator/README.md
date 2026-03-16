# Generator 模块实现详解（函数级）

本文件面向开发与学术报告，详细说明 `generator/` 目录下各文件如何协同实现“纯 LLM 合成事务数据生成”。

---

## 1. 模块总览

`generator/` 的职责是：

1. 读取并标准化配置；
2. 构造初始提示与纠偏提示；
3. 通过 LLM 生成候选事务；
4. 对候选事务做解析、修复、真值强化和分布整形；
5. 执行四步验证门控（结构/统计/真值/HUIM）；
6. 迭代直到收敛或达到最大迭代；
7. 序列化为 FIM/HUIM 的 SPMF 文本输出。

核心编排文件：`llm_generator.py`

---

## 2. 文件级说明

### 2.1 `config_loader.py`

#### `load_config(path: str | Path) -> Dict[str, Any]`
- 功能：读取 JSON 配置，标准化后进行 schema 校验。
- 调用链：`main.py`/`validate.py` -> `load_config`。
- 关键点：
  - 先 `normalize_config`，再 `validate_config_schema`。
  - 支持“最小配置接口”自动映射到内部完整结构。

#### `normalize_config(config: Dict[str, Any]) -> Dict[str, Any]`
- 功能：把简化配置转换为项目内部配置格式。
- 支持最小 FIM 字段：
  - `num_transactions`, `num_items`, `avg_length`, `density`
  - `groundtruth: [{itemset, target_support}]`
  - `noise_ratio`, `output_format`
- 支持 HUIM 扩展字段：
  - `profit_distribution`, `profit_range`
  - `quantity_distribution`, `quantity_range`
  - `minutility_threshold`, `decouple_ratio`
  - `ground_truth_huis`
- 输出：补齐 `project/mode/output/structural/ground_truth/generation/pilot/validation/llm`。

#### `validate_config_schema(config, config_path=None) -> None`
- 功能：校验内部完整 schema。
- 检查点：
  - 顶层关键字段必须存在；
  - `structural` 与 `ground_truth` 子字段完整；
  - HUIM 模式下 `huim` 子字段完整。

---

### 2.2 `prompt_builder.py`

#### `_format_patterns(patterns, target_support) -> str`
- 功能：将植入模式与目标支持度格式化为提示词文本。

#### `build_generation_prompt(config) -> str`
- 功能：构造首轮生成提示。
- 包含信息：
  - 应用场景、模式；
  - 结构约束（事务数、项目数、平均长度、密度）；
  - 真值模式与支持度；
  - HUIM 约束（如有）；
  - 严格输出格式（SPMF-only，禁止解释性文本）。

#### `build_correction_prompt(config, previous_prompt, validation_feedback) -> str`
- 功能：构造纠偏提示。
- 特别逻辑：
  - 若 Step2 的 `alpha_pass=False`，追加“头部集中+长尾”指令；
  - 若 `skewness_pass=False`，追加“少量极端长事务”指令；
  - 会附带下一轮采样参数建议（temperature/top_p/seed）。

---

### 2.3 `postprocess.py`

#### `RepairReport`（dataclass）
- 统计修复过程：坏行、重复项、空事务、非法 item 等计数。

#### `parse_spmf_fim_lines(lines) -> List[List[int]]`
- 功能：鲁棒解析事务行。
- 细节：
  - 允许出现 HUIM 行（带 `:`），自动截取左侧 items；
  - 用正则提取数字，过滤脏字符。

#### `serialize_spmf_fim(transactions) -> str`
- 功能：序列化 FIM 格式，每行一个事务。

#### `repair_fim_transactions(transactions, num_items, sort_items=True)`
- 功能：修复候选事务。
- 修复策略：
  - 过滤非法/越界 item；
  - 事务内去重；
  - 删除空事务；
  - 返回修复后事务与 `RepairReport`。

#### `enforce_planted_patterns(transactions, patterns, target_support)`
- 功能：强化植入模式，使模式支持度接近目标。
- 机制：
  - 对每个模式计算目标出现次数；
  - 对缺失事务补齐模式项。

#### `trim_or_pad_transactions(transactions, target_count)`
- 功能：将事务数强制对齐为目标值。
- 机制：
  - 过多则截断；
  - 不足则循环补齐。

#### `shape_distribution_lightweight(...)`
- 功能：轻量分布整形（Step2 失败时触发）。
- 输入开关：
  - `alpha_too_high`
  - `skewness_too_low`
- 核心策略：
  1. **alpha 偏高**：对一部分事务注入头部高频项；
  2. **skewness 偏低**：生成少量极端长事务，增加右偏；
  3. **长度回调**：若平均长度超目标过多，随机轻微减项。

---

### 2.4 `huim_utility_assigner.py`

#### `UtilityAssignmentResult`（dataclass）
- 字段：`profits`, `quantities`, `line_utilities`, `transaction_utilities`。

#### `sample_power_law_profits(num_items, alpha, min_profit, max_profit, seed)`
- 功能：采样幂律利润并缩放到区间 `[min_profit, max_profit]`。

#### `sample_quantities(transactions, distribution, param, seed)`
- 功能：为每个事务项生成数量。
- 支持：
  - `poisson`
  - `uniform`
  - 其他值默认全 1。

#### `assign_utilities(transactions, profits, quantities)`
- 功能：计算项效用与事务总效用。
- 公式：`u(item) = profit(item) * quantity(item)`。

#### `serialize_spmf_huim(transactions, transaction_utilities, item_utilities)`
- 功能：输出 HUIM SPMF 行格式：
  - `i1 i2 ... : TU : u1 u2 ...`

---

### 2.5 `llm_generator.py`（主编排）

此文件包含完整生成算法、API 调用、迭代控制和停止判定。

---

## 3. `llm_generator.py` 函数级解析

### 3.1 进度与结果结构

#### `_is_progress_enabled(config) -> bool`
- 读取 `generation.show_progress`。

#### `_render_progress(prefix, index, total, extra="")`
- 终端进度条渲染（Pilot 与 Generate 两阶段共用）。

#### `GenerationResult`（dataclass）
- 最终返回：`prompt_history`, `mode`, `output_text`, `transactions`, `diagnostics`。

---

### 3.2 LLM 客户端层

#### `RuleBasedMockLLM`
- 离线伪生成器。
- 用泊松长度 + 随机 item 构造事务。

#### `OpenAICompatLLMClient`
- DeepSeek/OpenAI-compatible HTTP 客户端。
- 关键配置：
  - `base_url`, `chat_path`, `model`
  - `timeout_seconds`, `max_retries`, `retry_backoff_seconds`
  - `api_key` 或 `api_key_env`
- `generate(prompt, sampling_params)`
  - 发送 `/chat/completions` 请求；
  - 支持 `temperature/top_p/max_tokens/seed`；
  - 重试后仍失败会抛出异常，不静默降级。

#### `_resolve_llm_client(config, llm_client)`
- 优先使用传入 `llm_client`；
- 否则按配置解析 provider；
- `deepseek/openai_compatible` 使用 `OpenAICompatLLMClient`；
- 其他回退到 `RuleBasedMockLLM`。

#### `_call_llm(llm, prompt, sampling_params)`
- 若对象有 `generate` 方法则调用 `generate`；否则按可调用对象直接调用。

---

### 3.3 参数调度与步骤判定

#### `_iteration_sampling_params(config, iteration, phase="main")`
- 作用：每轮改变采样参数，避免重复同分布输出。
- 策略：
  - `temperature` 轻摆动；
  - `top_p` 轻摆动；
  - `seed` 递增；
  - pilot 阶段加偏移量避免与主循环种子冲突。

#### `_compute_structural_pass(config, rel_err)`
- 输出 Step1 判定（逐指标阈值 + 总 pass）。

#### `_compute_statistical_pass(config, stat)`
- 输出 Step2 判定：
  - alpha 是否在 `support_alpha_range`；
  - skewness 是否高于 `length_skewness_min`。

#### `_compute_groundtruth_pass(config, recall)`
- 输出 Step3 判定：`recall >= groundtruth_recall_min`。

#### `_compute_huim_step4_pass(config, transactions, assigned, profits)`
- 输出 Step4 判定（HUIM）：
  - decoupling ratio 是否接近目标；
  - utility 分布是否有效；
  - profit alpha 是否在范围内。

#### `_evaluate_steps(config, transactions)`
- 集中计算 Step1~Step3 所需指标与判定。

---

### 3.4 Pilot 校准

#### `_pilot_calibrate_thresholds(config, llm, base_prompt)`
- 功能：运行 pilot 多次采样，估计可达统计阈值。
- 输出：`pilot_calibration` 字典。
- 校准方式：
  - alpha 用分位数区间（q20/q80）外扩；
  - skewness 用 q30 作为最低可达阈值。

---

### 3.5 主函数：`generate_transactions(config, llm_client=None)`

完整流程：

1. 解析 LLM 客户端；
2. 构造初始 prompt；
3. 执行 pilot 校准（可关）；
4. 进入主迭代：
   - 调度采样参数；
   - 调用 LLM；
   - 解析 + 修复 + 数量对齐；
   - 真值模式强化；
   - 若 Step2 失败，执行 `shape_distribution_lightweight`；
   - 计算 Step1~Step4（HUIM 才算 Step4）；
   - 若全通过：停止；
   - 若达到上限：停止并标记未收敛；
   - 否则构造纠偏 prompt 进入下一轮。
5. 输出阶段：
   - FIM：`serialize_spmf_fim`
   - HUIM：利润/数量/效用赋值后 `serialize_spmf_huim`
6. 返回 `GenerationResult`。

关键停止条件（当前实现）：
- `all_steps_pass == True` -> 立即停止；
- 否则直到 `iteration == max_correction_iterations`。

非收敛行为：
- 仍输出数据与完整诊断；
- `diagnostics.stop_reason = "max_correction_iterations_reached"`。

---

## 4. 调用关系图（文本版）

```text
main.py
  └─ load_config
      └─ normalize_config + validate_config_schema
  └─ generate_transactions
      ├─ build_generation_prompt
      ├─ _pilot_calibrate_thresholds
      │   ├─ _iteration_sampling_params
      │   ├─ _call_llm
      │   ├─ parse_spmf_fim_lines
      │   ├─ repair_fim_transactions
      │   ├─ trim_or_pad_transactions
      │   ├─ enforce_planted_patterns
      │   └─ statistical_summary
      └─ iterative loop
          ├─ _iteration_sampling_params + _call_llm
          ├─ parse_spmf_fim_lines
          ├─ repair_fim_transactions
          ├─ trim_or_pad_transactions
          ├─ enforce_planted_patterns
          ├─ shape_distribution_lightweight (conditional)
          ├─ _evaluate_steps (step1..3)
          ├─ _compute_huim_step4_pass (HUIM only)
          └─ build_correction_prompt (if not pass)
```

---

## 5. 时间复杂度与性能直觉

设：
- `N` = 事务数，`L` = 平均事务长度，`R` = 主迭代轮数，`P` = pilot 次数。

近似成本：
- 解析/修复/强化：`O(N·L)` 每轮；
- 统计与支持度计算：`O(N·L)` 每轮；
- 总体（不含网络）：`O((P + R) · N · L)`；
- 真实运行主瓶颈通常是 LLM API 网络与推理延迟，而非本地 CPU。

---

## 6. 关键配置与建议

### 收敛与速度
- `pilot.num_runs`：越大阈值校准越稳，但更慢。
- `generation.max_correction_iterations`：越大更可能收敛，但更慢。
- `generation.show_progress`：建议保持 `true`，便于观察请求状态。

### API 稳定性
- `llm.timeout_seconds`：单次请求超时。
- `llm.max_retries`：失败重试次数。
- `llm.retry_backoff_seconds`：重试等待。

### 统计收敛
- `generation.enable_distribution_shaping`：建议开启。
- `generation.distribution_shaping_intensity`：过小矫正弱，过大可能破坏结构。

---

## 7. 常见问题（Generator 视角）

1. **看起来“卡住”**
   - 常见原因：LLM 首次请求未返回；
   - 观察日志：是否有 `[Pilot] requesting run i/n` 或 `[Generate] requesting iteration i/n`。

2. **Step2 长期不过**
   - 提升 `distribution_shaping_intensity`；
   - 增加 `max_correction_iterations`；
   - 保留 pilot 校准，避免阈值过硬。

3. **达到最大迭代仍失败**
   - 预期行为，不是异常；
   - 查看 `generation_diagnostics.step_pass` 与 `stop_reason` 定位失败步骤。

---

## 8. 可直接用于论文的方法摘要（可复制）

> We implement the generator as a constrained iterative LLM pipeline. At each iteration, the model is queried with a structured prompt under scheduled sampling parameters (temperature/top-p/seed). Raw outputs are robustly parsed and repaired, then ground-truth supports are enforced. If statistical constraints fail, a lightweight distribution-shaping post-processing is applied and supports are re-enforced. Generation stops only when all validation steps pass (structural, statistical, ground-truth, and HUIM decoupling in HUIM mode) or when the maximum iteration budget is reached. Pilot runs estimate achievable statistical ranges to calibrate thresholds and improve stability.
