# Phase 2：引擎抽象与 Bagel / vLLM 封装

> 目标：在不破坏使用体验的基础上，引入统一的「推理引擎」抽象，把 vLLM 和 Bagel（`infer.py`）统一成一个接口，方便后续支持多 benchmark、多模型。

---

## 1. 目标与范围

- 在仓库中新建一个简单的引擎模块（例如 `engines.py`），提供统一入口：
  - `run_inference(engine=..., model_config=..., input_jsonl=..., output_jsonl=...)`。
- 将当前 `run_benchmark.py` 中与 vLLM 相关的推理逻辑迁移到 `engines.vllm_engine`。
- 将 `infer.py` 中的 Bagel 推理逻辑包装为 `engines.bagel_engine`：
  - 保持 `infer.py` 原有 CLI 用法可用。
  - 同时支持从 Python 侧直接调用。

---

## 2. 需要修改/新增的文件

- 新增：
  - `engines.py`：定义引擎接口与注册表。

- 修改：
  - `run_benchmark.py`：
    - 将原有 vLLM 推理主循环改为调用 `engines.run_inference(engine="vllm", ...)`。
    - 暂时不引入多 benchmark，仍然只面向当前 Spatial-Consistency 流程。
  - `infer.py`：
    - 抽出一个核心函数，例如 `run_bagel_inference(model_config, input_jsonl, output_jsonl, image_root, ...)`。
    - CLI `main()` 改为解析参数后调用该核心函数。
    - 核心函数由 `engines.bagel_engine` 调用。

---

## 3. 具体执行步骤

### 步骤 1：定义统一引擎接口

1. 新建 `engines.py`，定义统一的调度函数：

   ```python
   from typing import Dict, Any

   def run_inference(
       engine: str,
       *,
       model_config: Dict[str, Any],
       input_jsonl: str,
       output_jsonl: str,
       image_root: str | None = None,
       mode: str = "raw_qa",
       extra_args: Dict[str, Any] | None = None,
   ) -> None:
       ...
   ```

2. 在同一文件中定义一个简单注册表：

   ```python
   ENGINES = {}

   def register_engine(name: str, fn):
       ENGINES[name] = fn
   ```

3. 规划两个具体实现名：
   - `"vllm"`：对应当前 `run_benchmark.py` 的逻辑。
   - `"bagel"`：对应 `infer.py` 的逻辑。

### 步骤 2：封装 vLLM 引擎

1. 从 `run_benchmark.py` 中抽出核心推理逻辑，整理为一个函数：

   ```python
   def vllm_engine(
       model_config,
       input_jsonl,
       output_jsonl,
       image_root,
       mode,
       extra_args=None,
   ): ...
   ```

2. 在 `engines.py` 中实现该函数：
   - 从 `model_config` 读取模型路径、max_tokens、batch_size 等。
   - 使用 Phase 1 中整理过的工具函数（JSONL 读写、答题解析等）。
3. 在 `run_inference` 中根据 `engine=="vllm"` 调用该函数。
4. 回到 `run_benchmark.py`：
   - CLI 解析完成后，不再直接实例化 `LLM` 和跑循环，而是构造 `model_config`、`input_jsonl`、`output_jsonl` 后调用：

     ```python
     from engines import run_inference

     run_inference(
         engine="vllm",
         model_config=model_config,
         input_jsonl=input_file,
         output_jsonl=output_file,
         image_root=image_root,
         mode=args.mode,
         extra_args=...,
     )
     ```

5. 确保：
   - 当前只支持 `engine="vllm"`，不影响已有使用方式。
   - 输出 JSONL 格式与 Phase 1 之前保持一致。

### 步骤 3：封装 Bagel 引擎（基于 infer.py）

1. 打开 `infer.py`，识别其核心流程：
   - 参数解析（`argparse`）。
   - 加载 Bagel 模型。
   - 逐行读取输入 JSONL，处理图片与文本，写输出 JSONL。
2. 在 `infer.py` 中抽出核心函数，例如：

   ```python
   def run_bagel_inference(
       model_path: str,
       input_file: str,
       output_file: str,
       image_base_dir: str | None,
       **kwargs,
   ) -> None:
       ...
   ```

3. 将原 `if __name__ == "__main__":` 中解析完参数后的逻辑改为直接调用 `run_bagel_inference(...)`。
   - 这样既保留原 CLI 用法（用户仍然可以直接 `python infer.py ...`），又为引擎封装提供了可调用入口。
4. 在 `engines.py` 中实现 `bagel_engine`，内部调用 `run_bagel_inference`：

   ```python
   def bagel_engine(model_config, input_jsonl, output_jsonl, image_root, mode, extra_args=None):
       from infer import run_bagel_inference
       run_bagel_inference(
           model_path=model_config["model_path"],
           input_file=input_jsonl,
           output_file=output_jsonl,
           image_base_dir=image_root,
           # 将 extra_args 适配到 infer.py 的参数
       )
   ```

5. 在 `run_inference` 中支持 `engine=="bagel"`：
   - 暂时不在 `run_benchmark.py` 启用，只保证引擎本身可用。

---

## 4. 验证与检查项

在 Phase 2 结束前，至少进行如下验证（理想情况下在一个小任务上实际跑一遍）：

- 使用原有 `run_benchmark.py` CLI（默认 vLLM）跑一个小子任务：
  - 确认输出 JSONL 内容与 Phase 1 保持兼容。
  - 性能没有明显退化（引擎层只是一层函数调用）。
- 对 Bagel：
  - 用原命令行方式运行 `python infer.py ...`，确认行为不变。
  - 额外尝试从 Python 交互（或一个小脚本）中调用 `run_bagel_inference` / `run_inference(engine="bagel", ...)`，确认能正常跑通。

---

## 5. Phase 2 输出物

- 新增模块：
  - `engines.py`，包含：
    - 统一 `run_inference` 接口。
    - `vllm_engine`、`bagel_engine` 实现。
    - 简单的引擎注册表（可选）。
- 重构后的：
  - `run_benchmark.py` 使用 `run_inference(engine="vllm", ...)` 调度。
  - `infer.py` 抽出 `run_bagel_inference` 核心函数，并保持原 CLI 可用。

