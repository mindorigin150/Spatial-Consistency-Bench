# Unified Spatial Evaluation Toolkit - Design Proposal

**Status**: Draft for Discussion
**Last Updated**: 2026-01-01
**Purpose**: Transform this repository into a unified, extensible evaluation toolkit supporting multiple spatial reasoning benchmarks

---

## Executive Summary

This document proposes a design to transform the current Spatial-Consistency-Bench repository into a **unified evaluation toolkit** that supports at least four spatial reasoning benchmarks:

1. **Spatial-Consistency-Bench** (current repo)
2. **MindCube** (spatial mental modeling)
3. **MMSI-Bench** (multi-image spatial intelligence)
4. **CrossPoint** (cross-view point correspondence)

### Key Design Principles

- **Minimal disruption**: Keep existing Spatial-Consistency-Bench workflow intact
- **Adapter pattern**: Wrap external benchmarks rather than rewriting them
- **Unified interface**: Single CLI for all benchmarks with consistent data flow
- **Easy extension**: Clear patterns for adding new benchmarks and models
- **Flexible inference**: Support both Bagel (custom) and standard vLLM backends

---

## 1. Current State Analysis

### 1.1 Existing Benchmarks Overview

| Benchmark | Data Format | Inference | Evaluation | Key Features |
|-----------|-------------|-----------|------------|--------------|
| **Spatial-Consistency** | JSONL | vLLM/Puffin | Choice accuracy | 5 tasks, CO3D dataset |
| **MindCube** | JSONL | Qwen/API | Accuracy + CogMap | 8 task types, cognitive maps |
| **MMSI-Bench** | Parquet/JSONL | VLMEval framework | Multi-choice accuracy | 11 task types, 1000 samples |
| **CrossPoint** | JSONL | Qwen/API | Coordinate + choice | Point correspondence, masks |

### 1.2 Common Patterns

All benchmarks share:
- **Multi-image inputs**: 2-20 images per question
- **Multiple-choice format**: Most tasks use A/B/C/D options
- **JSONL I/O**: Input questions and output predictions in JSONL
- **Answer extraction**: Parse model outputs to extract final answers
- **Accuracy metrics**: Primary metric is correctness percentage

### 1.3 Key Differences

| Aspect | Differences |
|--------|-------------|
| **Evaluation** | MindCube has cognitive map metrics; CrossPoint has coordinate validation |
| **Data schema** | Field names vary (`gt_answer` vs `answer` vs `correct_option`) |
| **Image paths** | Absolute vs relative, different root conventions |
| **Inference engines** | MindCube/MMSI use VLMEval; CrossPoint has custom scripts |

---

## 2. Proposed Architecture

### 2.1 Three-Layer Design

```
┌─────────────────────────────────────────────────────────────┐
│                     CLI Layer (User Interface)               │
│  run_eval.py --benchmark <name> --model <path> --engine ... │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   Orchestration Layer                        │
│  • Task registry (tasks.yaml)                                │
│  • Benchmark adapters (prepare + evaluate)                   │
│  • Inference engines (vllm, bagel, api)                      │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      Core Utilities                          │
│  • JSONL I/O • Answer extraction • Path resolution           │
│  • Metrics computation • Result formatting                   │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 Directory Structure

```
Spatial-Consistency-Bench/
├── core/                          # Core utilities (NEW)
│   ├── __init__.py
│   ├── io.py                      # JSONL load/save, path utils
│   ├── schema.py                  # Internal data schema
│   ├── extraction.py              # Answer extraction logic
│   └── metrics.py                 # Common metric computation
│
├── engines/                       # Inference engines (NEW)
│   ├── __init__.py
│   ├── base.py                    # Engine interface
│   ├── vllm_engine.py             # Standard vLLM (refactored from run_benchmark.py)
│   ├── bagel_engine.py            # Bagel model (wraps infer.py)
│   └── api_engine.py              # API-based models (future)
│
├── benchmarks/                    # Benchmark adapters (NEW)
│   ├── __init__.py
│   ├── base.py                    # Adapter interface
│   ├── spatial_consistency.py     # Current repo tasks
│   ├── mindcube.py                # MindCube adapter
│   ├── mmsi_bench.py              # MMSI-Bench adapter
│   └── crosspoint.py              # CrossPoint adapter
│
├── configs/                       # Configuration files (NEW)
│   ├── tasks.yaml                 # Unified task registry
│   ├── benchmarks/                # Per-benchmark configs
│   │   ├── spatial_consistency.yaml
│   │   ├── mindcube.yaml
│   │   ├── mmsi_bench.yaml
│   │   └── crosspoint.yaml
│   └── models.yaml                # Model presets (optional)
│
├── run_eval.py                    # NEW unified CLI entrypoint
├── report.py                      # Enhanced reporting (MODIFIED)
│
├── infer.py                       # Keep for standalone Bagel usage
├── run_benchmark.py               # Keep for backward compatibility
├── evaluate.py                    # Keep, will be used by adapter
├── utils.py                       # Keep, migrate to core/ gradually
│
├── MindCube/                      # External benchmark (unchanged)
├── MMSI-Bench/                    # External benchmark (unchanged)
├── CrossPoint/                    # External benchmark (unchanged)
│
├── results/                       # Results directory
│   └── <model_name>/
│       ├── <benchmark>__<task>/   # Per-task results
│       │   ├── predictions.jsonl  # Model outputs
│       │   └── metrics.json       # Evaluation metrics
│       └── summary.json           # Aggregated results
│
└── docs/
    ├── development.md             # This file
    ├── benchmarks.md              # Benchmark-specific docs (NEW)
    ├── engines.md                 # Engine usage guide (NEW)
    └── extending.md               # How to add new benchmarks (NEW)
```

---

## 3. Core Components

### 3.1 Internal Data Schema

**Standardized JSONL format** for all benchmarks:

```json
{
  "id": "unique_sample_id",
  "question": "Question text with options...",
  "images": ["path/to/img1.jpg", "path/to/img2.jpg"],
  "gt_answer": "A",
  "metadata": {
    "task_type": "camera_pose",
    "benchmark": "spatial_consistency",
    "difficulty": "hard"
  }
}
```

**After inference**:

```json
{
  "id": "unique_sample_id",
  "question": "...",
  "images": [...],
  "gt_answer": "A",
  "predicted_answer": "A",
  "full_output": "<answer>A</answer>",
  "success": true,
  "error": null,
  "metadata": {...}
}
```

### 3.2 Benchmark Adapter Interface

Each adapter implements:

```python
class BenchmarkAdapter:
    """Base interface for benchmark adapters"""

    def prepare_inputs(self, task_config: dict, output_path: str) -> None:
        """
        Convert benchmark's native format to internal JSONL schema.

        Args:
            task_config: Task configuration from tasks.yaml
            output_path: Where to write standardized JSONL
        """
        pass

    def evaluate_outputs(self,
                        predictions_path: str,
                        task_config: dict,
                        output_dir: str) -> dict:
        """
        Evaluate predictions and compute metrics.

        Args:
            predictions_path: Path to predictions JSONL
            task_config: Task configuration
            output_dir: Where to write metrics

        Returns:
            Dictionary of metrics
        """
        pass

    def get_default_config(self) -> dict:
        """Return default configuration for this benchmark"""
        pass
```

### 3.3 Inference Engine Interface

```python
class InferenceEngine:
    """Base interface for inference engines"""

    def __init__(self, model_path: str, **kwargs):
        """Initialize the engine with model"""
        pass

    def infer_batch(self,
                   input_path: str,
                   output_path: str,
                   image_root: str,
                   **kwargs) -> None:
        """
        Run inference on a JSONL file.

        Args:
            input_path: Input JSONL with questions
            output_path: Output JSONL for predictions
            image_root: Root directory for images
            **kwargs: Engine-specific parameters
        """
        pass
```

---

## 4. Unified Task Configuration

### 4.1 Enhanced tasks.yaml

```yaml
# Global defaults
defaults:
  image_root: /path/to/images
  mode: raw_qa
  batch_size: 64

# Benchmark-specific defaults
benchmark_defaults:
  spatial_consistency:
    engine: vllm
    eval_type: choice

  mindcube:
    engine: vllm
    eval_type: choice_and_cogmap

  mmsi_bench:
    engine: vllm
    eval_type: choice

  crosspoint:
    engine: vllm
    eval_type: coordinate_and_choice

# Task definitions
tasks:
  # Spatial-Consistency-Bench tasks
  - name: camera_pose
    benchmark: spatial_consistency
    test_files:
      - data/stage_2/camera_pose_new/test/test_1.jsonl
      - data/stage_2/camera_pose_new/test/test_2.jsonl
    image_root: /path/to/co3d
    eval_type: choice
    question_field: question
    gt_field: gt_answer

  # MindCube tasks
  - name: mindcube_tinybench
    benchmark: mindcube
    test_files:
      - MindCube/data/prompts/general/MindCube_tinybench_*.jsonl
    image_root: MindCube/data/images
    eval_type: choice_and_cogmap
    subtasks: [translation, rotation, among, around]

  # MMSI-Bench tasks
  - name: mmsi_bench_full
    benchmark: mmsi_bench
    test_files:
      - MMSI-Bench/data/MMSI_Bench.jsonl
    image_root: MMSI-Bench/images
    eval_type: choice
    use_vlmeval: true  # Use VLMEval framework

  # CrossPoint tasks
  - name: crosspoint_bench
    benchmark: crosspoint
    test_files:
      - CrossPoint/data/CrossPoint-Bench.jsonl
    image_root: CrossPoint/data/image
    eval_type: coordinate_and_choice
    coordinate_format: absolute  # or normalized
```

---

## 5. Usage Examples

### 5.1 Running Evaluations

**Spatial-Consistency-Bench (backward compatible)**:
```bash
# Using new CLI
python run_eval.py \
    --benchmark spatial_consistency \
    --model /path/to/qwen-model \
    --engine vllm \
    --tasks configs/tasks.yaml \
    --results-dir results

# Or using old CLI (still works)
python run_benchmark.py \
    --model /path/to/qwen-model \
    --tasks tasks.yaml \
    --results-dir results
```

**MindCube**:
```bash
python run_eval.py \
    --benchmark mindcube \
    --task mindcube_tinybench \
    --model /path/to/model \
    --engine vllm \
    --results-dir results
```

**MMSI-Bench**:
```bash
python run_eval.py \
    --benchmark mmsi_bench \
    --model /path/to/model \
    --engine vllm \
    --results-dir results
```

**CrossPoint**:
```bash
python run_eval.py \
    --benchmark crosspoint \
    --model /path/to/model \
    --engine vllm \
    --results-dir results
```

**Bagel model (custom inference)**:
```bash
python run_eval.py \
    --benchmark spatial_consistency \
    --model /path/to/bagel-model \
    --engine bagel \
    --enable-cot \
    --results-dir results
```

**Run all benchmarks**:
```bash
python run_eval.py \
    --benchmark all \
    --model /path/to/model \
    --engine vllm \
    --results-dir results
```

### 5.2 Generating Reports

```bash
# Per-benchmark report
python report.py \
    --results-dir results/qwen-7b \
    --benchmark spatial_consistency

# Aggregate report across all benchmarks
python report.py \
    --results-dir results/qwen-7b \
    --aggregate

# Compare multiple models
python report.py \
    --results-dirs results/qwen-7b results/qwen-14b results/bagel \
    --compare
```

---

## 6. Implementation Roadmap

### Phase 1: Foundation (Week 1-2)
**Goal**: Set up core infrastructure without breaking existing code

- [ ] Create `core/` module with utilities
  - [ ] `io.py`: JSONL load/save, path resolution
  - [ ] `schema.py`: Internal data schema validation
  - [ ] `extraction.py`: Unified answer extraction
  - [ ] `metrics.py`: Common metrics (accuracy, etc.)
- [ ] Create `engines/` module structure
  - [ ] `base.py`: Engine interface
  - [ ] `vllm_engine.py`: Refactor from `run_benchmark.py`
- [ ] Create `benchmarks/` module structure
  - [ ] `base.py`: Adapter interface
  - [ ] `spatial_consistency.py`: Wrap existing logic
- [ ] **Validation**: Ensure Spatial-Consistency-Bench still works

### Phase 2: Bagel Engine (Week 2-3)
**Goal**: Support Bagel model inference

- [ ] Implement `engines/bagel_engine.py`
  - [ ] Wrap `infer.py` functionality
  - [ ] Ensure output matches internal schema
- [ ] Test Bagel engine on Spatial-Consistency tasks
- [ ] Document Bagel-specific parameters

### Phase 3: MindCube Integration (Week 3-4)
**Goal**: Add MindCube benchmark support

- [ ] Implement `benchmarks/mindcube.py`
  - [ ] `prepare_inputs()`: Convert MindCube JSONL to internal format
  - [ ] `evaluate_outputs()`: Compute accuracy + CogMap metrics
- [ ] Add MindCube tasks to `configs/tasks.yaml`
- [ ] Test end-to-end: inference → evaluation → reporting
- [ ] Validate against MindCube's official evaluation

### Phase 4: MMSI-Bench Integration (Week 4-5)
**Goal**: Add MMSI-Bench support

- [ ] Implement `benchmarks/mmsi_bench.py`
  - [ ] Handle VLMEval framework integration
  - [ ] Support circular testing protocol
- [ ] Add MMSI tasks to config
- [ ] Test and validate metrics

### Phase 5: CrossPoint Integration (Week 5-6)
**Goal**: Add CrossPoint benchmark support

- [ ] Implement `benchmarks/crosspoint.py`
  - [ ] Handle coordinate extraction and validation
  - [ ] Support mask-based evaluation
- [ ] Add CrossPoint tasks to config
- [ ] Test coordinate and choice evaluations

### Phase 6: Unified CLI (Week 6-7)
**Goal**: Create unified entrypoint

- [ ] Implement `run_eval.py`
  - [ ] Task selection and filtering
  - [ ] Benchmark adapter routing
  - [ ] Engine selection
  - [ ] Progress tracking and logging
- [ ] Enhance `report.py`
  - [ ] Multi-benchmark aggregation
  - [ ] Comparison across models
  - [ ] Export to CSV/JSON/Markdown

### Phase 7: Documentation & Polish (Week 7-8)
**Goal**: Complete documentation and examples

- [ ] Write `docs/benchmarks.md`: Per-benchmark guides
- [ ] Write `docs/engines.md`: Engine usage and configuration
- [ ] Write `docs/extending.md`: How to add new benchmarks
- [ ] Create example configs for common scenarios
- [ ] Add integration tests
- [ ] Update README with new usage

---

## 7. Design Decisions for Discussion

### 7.1 Results Directory Layout

**Option A: Flat with naming convention** (Proposed)
```
results/qwen-7b/
├── spatial_consistency__camera_pose/
│   ├── predictions.jsonl
│   └── metrics.json
├── mindcube__tinybench/
│   ├── predictions.jsonl
│   └── metrics.json
└── summary.json
```

**Option B: Nested by benchmark**
```
results/qwen-7b/
├── spatial_consistency/
│   └── camera_pose/
│       ├── predictions.jsonl
│       └── metrics.json
├── mindcube/
│   └── tinybench/
│       ├── predictions.jsonl
│       └── metrics.json
└── summary.json
```

**Recommendation**: Option A for backward compatibility and simpler paths.

### 7.2 Engine Selection

**Option A: Explicit engine flag** (Proposed)
```bash
--engine vllm  # User always specifies
```

**Option B: Auto-detect from model**
```bash
# Detect Bagel vs standard model automatically
```

**Recommendation**: Option A for clarity and control.

### 7.3 Benchmark Integration Depth

**Option A: Minimal wrapper** (Proposed)
- Standardize I/O format
- Compute basic metrics (accuracy)
- Call external evaluation for advanced metrics

**Option B: Full reimplementation**
- Reimplement all evaluation logic
- No dependency on external code

**Recommendation**: Option A to avoid duplication and maintenance burden.

### 7.4 Configuration Management

**Option A: Single tasks.yaml** (Proposed)
```yaml
# All benchmarks in one file
tasks:
  - name: camera_pose
    benchmark: spatial_consistency
  - name: mindcube_tinybench
    benchmark: mindcube
```

**Option B: Separate config files**
```
configs/
├── spatial_consistency.yaml
├── mindcube.yaml
├── mmsi_bench.yaml
└── crosspoint.yaml
```

**Recommendation**: Option A with includes for large configs.

### 7.5 Backward Compatibility

**Option A: Keep old scripts** (Proposed)
- `run_benchmark.py` still works for Spatial-Consistency
- `infer.py` still works for Bagel standalone
- New `run_eval.py` for unified interface

**Option B: Deprecate old scripts**
- Only `run_eval.py` going forward
- Old scripts print deprecation warning

**Recommendation**: Option A for gradual migration.

---

## 8. Extension Guidelines

### 8.1 Adding a New Benchmark

1. **Create adapter**: `benchmarks/new_benchmark.py`
   ```python
   from benchmarks.base import BenchmarkAdapter

   class NewBenchmarkAdapter(BenchmarkAdapter):
       def prepare_inputs(self, task_config, output_path):
           # Convert to internal format
           pass

       def evaluate_outputs(self, predictions_path, task_config, output_dir):
           # Compute metrics
           pass
   ```

2. **Register adapter**: `benchmarks/__init__.py`
   ```python
   ADAPTERS = {
       'new_benchmark': NewBenchmarkAdapter(),
   }
   ```

3. **Add tasks**: `configs/tasks.yaml`
   ```yaml
   - name: new_benchmark_task
     benchmark: new_benchmark
     test_files: [...]
   ```

### 8.2 Adding a New Inference Engine

1. **Create engine**: `engines/new_engine.py`
   ```python
   from engines.base import InferenceEngine

   class NewEngine(InferenceEngine):
       def infer_batch(self, input_path, output_path, image_root, **kwargs):
           # Run inference
           pass
   ```

2. **Register engine**: `engines/__init__.py`
   ```python
   ENGINES = {
       'new_engine': NewEngine,
   }
   ```

3. **Use**: `--engine new_engine`

---

## 9. Testing Strategy

### 9.1 Unit Tests
- Core utilities (I/O, extraction, metrics)
- Adapter prepare/evaluate functions
- Engine inference logic

### 9.2 Integration Tests
- End-to-end: config → inference → evaluation → report
- Per benchmark validation
- Cross-engine compatibility

### 9.3 Validation Tests
- Compare against official benchmark results
- Ensure backward compatibility
- Performance benchmarks

---

## 10. Open Questions

Please provide feedback on:

1. **Directory structure**: Do you prefer the proposed layout or have suggestions?

2. **Results organization**: Option A (flat) vs Option B (nested)?

3. **Integration depth**: Should we aim for full metric parity with official benchmarks or focus on core metrics?

4. **CLI design**: Is `run_eval.py` as the main entrypoint acceptable, or prefer extending `run_benchmark.py`?

5. **Configuration**: Single `tasks.yaml` vs separate files per benchmark?

6. **Priority**: Which benchmark should we integrate first after Spatial-Consistency? (Recommendation: MindCube as it's most similar)

7. **Timeline**: Is the 8-week phased approach realistic for your timeline?

8. **Bagel integration**: Should Bagel engine support CoT image generation for all benchmarks or only Spatial-Consistency?

---

## 11. Next Steps

Once we agree on the design:

1. **Review and finalize** this document
2. **Create detailed task breakdown** for Phase 1
3. **Set up development branch** for incremental changes
4. **Implement Phase 1** (core utilities) without breaking existing code
5. **Iterate** based on feedback

---

## Appendix: Benchmark Comparison Matrix

| Feature | Spatial-Consistency | MindCube | MMSI-Bench | CrossPoint |
|---------|---------------------|----------|------------|------------|
| **Tasks** | 5 | 8 types | 11 types | 2 types |
| **Samples** | ~1000s | ~1000 | 1000 | ~1000 |
| **Images/Q** | 2-4 | 2-4 | 2+ | 2 |
| **Format** | JSONL | JSONL | Parquet/JSONL | JSONL |
| **Eval Type** | Choice | Choice + CogMap | Choice | Coord + Choice |
| **Metrics** | Accuracy | Acc + Graph | Accuracy | IoU + Accuracy |
| **Framework** | Custom | Custom | VLMEval | Custom |
| **Complexity** | Low | Medium | Medium | High |

---

**Document Version**: 1.0
**Authors**: Claude Code
**Status**: Ready for Review
