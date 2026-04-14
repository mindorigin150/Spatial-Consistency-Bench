#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Batch inference script for Bagel-Zebra-CoT model
Processes JSONL input files with multiple images per question
Supports full Chain-of-Thought reasoning with interleaved text and image generation
"""

import os
import sys
import json
import argparse
import atexit
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any, Optional
from tqdm import tqdm
import re

from PIL import Image
import torch
from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, init_empty_weights

from spatial_eval_toolkit.utils import (
    guess_letter_from_pred,
    parse_options_from_question,
    load_image_safe,
)


# 共享 I/O 线程池，供 load_images 的并发读取和 process_sample_cot 的异步 save 共用。
# 懒初始化避免仅 import infer.py（如 CLI 解析）时也启动线程。
_IO_EXECUTOR: Optional[ThreadPoolExecutor] = None


def _get_io_executor() -> ThreadPoolExecutor:
    global _IO_EXECUTOR
    if _IO_EXECUTOR is None:
        _IO_EXECUTOR = ThreadPoolExecutor(max_workers=8, thread_name_prefix="bagel-io")
        atexit.register(_shutdown_io_executor)
    return _IO_EXECUTOR


def _shutdown_io_executor() -> None:
    """显式收尾：worker 正常退出或被信号中断时，等待所有 pending save 落盘。"""
    global _IO_EXECUTOR
    if _IO_EXECUTOR is not None:
        _IO_EXECUTOR.shutdown(wait=True)
        _IO_EXECUTOR = None


# -----------------------------------------------------------------------------
# Bagel-Zebra-CoT 子模块路径注入
# -----------------------------------------------------------------------------
#
# 原始脚本位于 Bagel 官方仓库根目录，可以直接使用形如
# `from data.transforms import ImageTransform` 的相对导入。
# 现在我们将脚本放在当前评测工具仓库根目录，通过 git submodule
# 引入官方仓库 `Bagel-Zebra-CoT/`。这里在运行时把该子模块根目录
# 加入到 sys.path 中，使得后续 `data.*` / `modeling.*` / `inferencer`
# 等导入仍然指向官方实现。
#
# 这样做的好处是：
# - 不需要复制 Bagel 的源码，只依赖 submodule；
# - 当子模块更新时，这里无需改动即可复用最新实现。
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
BAGEL_ROOT = os.path.join(PROJECT_ROOT, "Bagel-Zebra-CoT")
if os.path.isdir(BAGEL_ROOT) and BAGEL_ROOT not in sys.path:
    sys.path.insert(0, BAGEL_ROOT)


from data.transforms import ImageTransform
from data.data_utils import add_special_tokens
from modeling.bagel import (
    BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
)
from modeling.qwen2 import Qwen2Tokenizer
from modeling.autoencoder import load_ae
from inferencer import InterleaveInferencer


# --- 硬编码 fallback system prompts（当 YAML 未配置时使用） ---
_DEFAULT_SYSTEM_PROMPTS = {
    "qa": (
        "You are a visual question answering assistant. "
        "Answer the question directly in the format '<answer>Final Answer: <answer here></answer>'."
    ),
    "text_cot": (
        "You are an AI reasoning assistant capable of step-by-step text chain of thought. "
        "Wrap your reasoning with <think></think> tokens. "
        "Provide your final answer in the format '<answer>Final Answer: <answer here></answer>'."
    ),
    "interleaved_cot": (
        "You are an AI reasoning assistant capable of step-by-step interleaved text and visual chain of thought. "
        "Wrap your reasoning with <think></think> tokens. "
        "Provide your final answer in the format '<answer>Final Answer: <answer here></answer>'."
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(description='Batch inference for Bagel-Zebra-CoT')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to the model checkpoint directory')
    parser.add_argument('--base_model_path', type=str, default=None,
                        help='Path to base model for loading config files (llm_config.json, vit_config.json, ae.safetensors). '
                             'If not specified, will try to load from model_path. '
                             'Use this when model_path only contains checkpoint weights (model.safetensors) without config files.')
    parser.add_argument('--num_gpus', type=int, default=None,
                        help='Number of GPUs to use (default: use all available)')
    parser.add_argument('--input_file', type=str, required=True,
                        help='Path to input JSONL file')
    parser.add_argument('--image_base_dir', type=str, default='.',
                        help='Base directory for image paths')
    parser.add_argument('--output_file', type=str, required=True,
                        help='Path to output JSONL file')
    parser.add_argument('--output_dir', type=str, default='inference_outputs',
                        help='Directory to save generated images and metadata')

    # Inference mode
    parser.add_argument('--mode', type=str, default='qa',
                        choices=['qa', 'interleaved_cot', 'text_cot'],
                        help='Inference mode: qa (direct QA), interleaved_cot (CoT with image generation), text_cot (pure text CoT)')

    # Logging
    parser.add_argument('--quiet', action='store_true',
                        help='Do not print per-sample details, only summary')

    # Optional metadata for downstream evaluation (e.g., CrossPoint)
    parser.add_argument('--benchmark', type=str, default=None,
                        help='Benchmark name (e.g., crosspoint), used for prompt tailoring')
    parser.add_argument('--coord_format', type=str, default=None,
                        help='Coordinate format for model outputs (absolute, relative_1000, relative_1)')

    # CoT artifact saving control
    parser.add_argument(
        '--save_cot_artifacts',
        action='store_true',
        help='Save CoT intermediate images and metadata (only effective when --mode=interleaved_cot is set).',
    )

    # Resume support
    parser.add_argument('--resume_from', type=int, default=None,
                        help='Resume from this sample index (skip already processed samples)')

    # Model config YAML (new)
    parser.add_argument('--model_config', type=str, default=None,
                        help='Path to model config YAML (default: config/model/bagel.yaml)')

    return parser.parse_args()


def setup_model(args, arch_config: Optional[Dict[str, Any]] = None):
    """Initialize and load the model.

    Args:
        args: Namespace with model_path, base_model_path, num_gpus, checkpoint_file, max_mem_per_gpu.
        arch_config: Optional architecture config dict from YAML (architecture section).
                     When provided, overrides hardcoded architecture constants.
    """
    if arch_config is None:
        arch_config = {}

    llm_arch = arch_config.get("llm", {})
    vit_arch = arch_config.get("vit", {})
    conn_arch = arch_config.get("connector", {})
    lat_arch = arch_config.get("latent", {})

    checkpoint_dir = args.model_path

    # Determine where to load configs from
    # If base_model_path is specified, use it for configs; otherwise use model_path
    if args.base_model_path is not None:
        config_dir = args.base_model_path
        print(f"Loading configs from: {config_dir}")
    else:
        config_dir = checkpoint_dir

    # Determine checkpoint file path
    # Try model.safetensors first (training checkpoint), then fall back to specified checkpoint_file
    if os.path.exists(os.path.join(checkpoint_dir, "model.safetensors")):
        checkpoint_file = "model.safetensors"
    else:
        checkpoint_file = args.checkpoint_file

    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)

    print(f"Loading model checkpoint from: {checkpoint_dir}")
    print(f"Checkpoint file: {checkpoint_file}")

    # Show GPU info
    num_gpus = args.num_gpus if args.num_gpus is not None else torch.cuda.device_count()
    print(f"Using {num_gpus} GPU(s) out of {torch.cuda.device_count()} available")
    print("GPU memory per device:")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name}, {props.total_memory / 1e9:.1f} GB")

    # Load configs from config_dir
    llm_config = Qwen2Config.from_json_file(os.path.join(config_dir, "llm_config.json"))
    llm_config.qk_norm = llm_arch.get("qk_norm", True)
    llm_config.tie_word_embeddings = llm_arch.get("tie_word_embeddings", False)
    llm_config.layer_module = llm_arch.get("layer_module", "Qwen2MoTDecoderLayer")

    vit_config = SiglipVisionConfig.from_json_file(os.path.join(config_dir, "vit_config.json"))
    vit_config.rope = vit_arch.get("rope", False)
    vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1

    vae_model, vae_config = load_ae(local_path=os.path.join(config_dir, "ae.safetensors"))

    config = BagelConfig(
        visual_gen=arch_config.get("visual_gen", True),
        visual_und=arch_config.get("visual_und", True),
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        vit_max_num_patch_per_side=vit_arch.get("vit_max_num_patch_per_side", 70),
        connector_act=conn_arch.get("act", "gelu_pytorch_tanh"),
        latent_patch_size=lat_arch.get("patch_size", 2),
        max_latent_size=lat_arch.get("max_size", 64),
    )

    # Create model with empty weights
    print("Initializing model...")
    with init_empty_weights():
        language_model = Qwen2ForCausalLM(llm_config)
        vit_model = SiglipVisionModel(vit_config)
        model = Bagel(language_model, vit_model, config)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

    # Load tokenizer from config_dir
    tokenizer = Qwen2Tokenizer.from_pretrained(config_dir)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    # Image transforms (from YAML or defaults)
    vae_tf = arch_config.get("vae_transform", [1024, 512, 16])
    vit_tf = arch_config.get("vit_transform", [980, 512, 14])
    vae_transform = ImageTransform(*vae_tf)
    vit_transform = ImageTransform(*vit_tf)

    # Device mapping
    print("Setting up device mapping...")
    device_map = infer_auto_device_map(
        model,
        max_memory={i: args.max_mem_per_gpu for i in range(num_gpus)},
        no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
        dtype=torch.bfloat16,
    )

    # Handle same-device modules (from YAML or defaults)
    same_device_modules = arch_config.get("same_device_modules", [
        'language_model.model.embed_tokens',
        'time_embedder',
        'latent_pos_embed',
        'vae2llm',
        'llm2vae',
        'connector',
        'vit_pos_embed',
    ])

    if num_gpus == 1:
        first_device = device_map.get(same_device_modules[0], "cuda:0")
        for k in same_device_modules:
            if k in device_map:
                device_map[k] = first_device
            else:
                device_map[k] = "cuda:0"
    else:
        first_device = device_map.get(same_device_modules[0])
        if first_device is not None:
            for k in same_device_modules:
                if k in device_map:
                    device_map[k] = first_device

    # ---- Merge LoRA weights if the checkpoint uses LoRA-decomposed format ----
    # Some finetuned checkpoints store ViT q_proj / v_proj as:
    #   {prefix}.original.weight, {prefix}.lora_a.weight, {prefix}.lora_b.weight
    # instead of the standard {prefix}.weight expected by the model definition.
    # Detect this and merge in-memory before dispatching (no temp file needed).
    from safetensors import safe_open
    _needs_merge = False
    with safe_open(checkpoint_path, framework="pt") as _f:
        _ckpt_keys = set(_f.keys())
        _needs_merge = any(k.endswith(".lora_a.weight") for k in _ckpt_keys)

    if _needs_merge:
        print("Detected LoRA-decomposed weights in checkpoint, merging in-memory...")
        _merged_state = {}
        with safe_open(checkpoint_path, framework="pt") as _f:
            for k in _f.keys():
                _merged_state[k] = _f.get_tensor(k)

        # Collect prefixes that have LoRA decomposition
        _lora_prefixes = set()
        for k in list(_merged_state.keys()):
            if k.endswith(".lora_a.weight"):
                _lora_prefixes.add(k[: -len(".lora_a.weight")])

        for prefix in _lora_prefixes:
            orig_w = _merged_state.pop(f"{prefix}.original.weight")
            lora_a = _merged_state.pop(f"{prefix}.lora_a.weight")
            lora_b = _merged_state.pop(f"{prefix}.lora_b.weight")
            merged_w = orig_w + lora_b @ lora_a
            _merged_state[f"{prefix}.weight"] = merged_w

            orig_b_key = f"{prefix}.original.bias"
            if orig_b_key in _merged_state:
                _merged_state[f"{prefix}.bias"] = _merged_state.pop(orig_b_key)

        print(f"Merged {len(_lora_prefixes)} LoRA prefixes, loading from state_dict...")

        # Load merged weights directly from memory using accelerate's
        # set_module_tensor_to_device, bypassing the need for a temp file.
        from accelerate.utils import set_module_tensor_to_device
        from accelerate import dispatch_model

        # First, load the merged state_dict into the meta model
        _model_keys = set(n for n, _ in model.named_parameters())
        _model_keys |= set(n for n, _ in model.named_buffers())
        _missing = []
        _unexpected = []
        for k in _merged_state:
            if k not in _model_keys:
                _unexpected.append(k)
        for k in _model_keys:
            if k not in _merged_state:
                _missing.append(k)

        if _unexpected:
            print(f"Some weights of the checkpoint were not used when initializing Bagel: "
                  f"{set(_unexpected)}. This may or may not be an issue.")

        # Materialize all parameters onto the target devices according to device_map
        for name, param in list(model.named_parameters()):
            if name in _merged_state:
                # Determine target device from device_map
                _target_device = "cpu"
                for _map_key in sorted(device_map.keys(), key=len, reverse=True):
                    if name == _map_key or name.startswith(_map_key + "."):
                        _target_device = device_map[_map_key]
                        break
                set_module_tensor_to_device(
                    model, name, _target_device,
                    value=_merged_state[name].to(torch.bfloat16),
                    tied_params_map={},
                )
        for name, buf in list(model.named_buffers()):
            if name in _merged_state:
                _target_device = "cpu"
                for _map_key in sorted(device_map.keys(), key=len, reverse=True):
                    if name == _map_key or name.startswith(_map_key + "."):
                        _target_device = device_map[_map_key]
                        break
                set_module_tensor_to_device(
                    model, name, _target_device,
                    value=_merged_state[name].to(torch.bfloat16),
                    tied_params_map={},
                )
        del _merged_state

        # Dispatch the model (attach hooks for multi-GPU)
        model = dispatch_model(model, device_map=device_map, force_hooks=True)
    else:
        print("Loading checkpoint...")
        model = load_checkpoint_and_dispatch(
            model,
            checkpoint=checkpoint_path,
            device_map=device_map,
            offload_buffers=False,
            dtype=torch.bfloat16,
            force_hooks=True,
        )

    model = model.eval()
    print(f"Model loaded! dtype: {next(model.parameters()).dtype}")

    # Show memory usage
    print("GPU memory usage after loading:")
    for i in range(num_gpus):
        if torch.cuda.memory_allocated(i) > 0:
            allocated = torch.cuda.memory_allocated(i) / 1e9
            cached = torch.cuda.memory_reserved(i) / 1e9
            print(f"  GPU {i}: {allocated:.1f}GB allocated, {cached:.1f}GB cached")

    return model, vae_model, tokenizer, vae_transform, vit_transform, new_token_ids


def load_images(image_paths: List[str], image_base_dir: str) -> Optional[List[Image.Image]]:
    """Load multiple images concurrently while preserving order; None on any failure."""
    if not image_paths:
        return []

    full_paths = [os.path.join(image_base_dir, p) for p in image_paths]

    if len(full_paths) == 1:
        img = load_image_safe(full_paths[0])
        return None if img is None else [img]

    images = list(_get_io_executor().map(load_image_safe, full_paths))
    return None if any(img is None for img in images) else images

def load_question(sample: Dict[str, Any], question_field: str | None = None) -> str:
    """
    Extract quesitons from sample
    Supporting formats:

    1. Question
    2. question
    3. input_prompt

    If *question_field* is provided and present in *sample*, it takes priority.
    """
    if question_field and question_field in sample:
        return sample[question_field]

    questions_to_get = ['question', 'Question', 'input_prompt']
    question = ''
    for key in questions_to_get:
        if key in sample:
            question = sample[key]
            break
    if question == None:
        print(f"[WARNING] Fail to load questions!")

    return question

def load_gt_answer(sample: Dict[str, Any]) -> str:
    """
    Extract ground truth answer from sample
    Supporting formats:

    1. gt_answer
    2. Final Answer
    """
    gt_answer_to_get = ['gt_answer', 'Final Answer']
    gt_answer = ''
    for key in gt_answer_to_get:
        if key in sample:
            gt_answer = sample[key]
            break
    if gt_answer == None:
        print(f"[WARNING] Fail to load ground truth answer!")
    return gt_answer


def get_sample_image_paths(sample: Dict[str, Any]) -> List[str]:
    """Resolve image paths for a sample.

    Fixed Logic:
    1) Parse `question` to find specific image keys (e.g., [image_A]).
       This ensures we ONLY load images that are part of the prompt,
       excluding 'reasoning_image' which are for training only.
    2) If no keys found in text, fallback to `images` field (legacy support),
       but explicitly filter out 'reasoning' keys.
    """

    # 获取问题文本
    # 假设 load_question 是你自定义的函数，如果没有，使用 sample.get("question", ...)
    # question = load_question(sample)
    question = sample.get("question", sample.get("input_prompt", "")) or ""
    # --- 策略 1: 基于文本解析 (Inference 时的正确做法) ---
    # 提取 <image_start>[key]<image_end> 中的 key
    pattern = r'<image_start>\[([^\]]+)\]<image_end>'
    image_keys_in_text = re.findall(pattern, question)
    # 如果在文本中找到了引用，就只加载这些引用的图片
    if image_keys_in_text:
        image_paths: List[str] = []

        # 图片路径可能直接在 sample 根目录，也可能在 sample['images'] 字典里
        images_source = sample.get("images", sample)

        for key in image_keys_in_text:
            # 尝试从 images 字典中获取
            if isinstance(images_source, dict) and key in images_source:
                image_paths.append(images_source[key])
            # 尝试从 sample 根目录获取 (兼容某些扁平结构)
            elif key in sample:
                image_paths.append(sample[key])
            else:
                print(f"Warning: Image key '{key}' found in question text but missing in data dictionary for id: {sample.get('id')}")

        return image_paths
    # --- 策略 2: 兜底策略 (Fallback) ---
    # 如果文本里没有标签 (可能是旧数据)，则加载 images 字段
    explicit_images = sample.get("images")
    if explicit_images:
        if isinstance(explicit_images, dict):
            # Dict format: {"image_1": "path...", "reasoning_image": "path..."}
            # 关键修复：在这里过滤掉 key 中包含 "reasoning" 的图片
            return [
                path for key, path in explicit_images.items()
                if "reasoning" not in key
            ]
        else:
            # List format: ["path1", "path2"] - 列表形式无法通过 key 过滤，只能全部返回
            return list(explicit_images)
    return []


def extract_answer(text: str) -> str:
    """Extract answer from model output"""
    # Try to extract from <answer> tags first
    answer_match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL | re.IGNORECASE)
    if answer_match:
        extracted = answer_match.group(1).strip()
        # Remove "Final Answer:" prefix if present
        final_answer_match = re.search(r'Final Answer:\s*(.*)', extracted, re.IGNORECASE | re.DOTALL)
        if final_answer_match:
            return final_answer_match.group(1).strip()
        return extracted

    # Try to extract from "Final Answer:" pattern
    final_answer_match = re.search(r'Final Answer:\s*(.*?)(?:\n|$)', text, re.IGNORECASE)
    if final_answer_match:
        return final_answer_match.group(1).strip()

    # If no pattern found, return the last non-empty line
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    if lines:
        last_line = lines[-1]
        # Try to remove "Final Answer:" from last line as well
        final_answer_match = re.search(r'Final Answer:\s*(.*)', last_line, re.IGNORECASE)
        if final_answer_match:
            return final_answer_match.group(1).strip()
        return last_line

    return text.strip()


def process_sample_simple(
    sample: Dict[str, Any],
    inferencer: InterleaveInferencer,
    image_base_dir: str,
    inference_hyper: Dict[str, Any],
    system_prompt: str,
    image_first: bool = False,
    question_field: str | None = None,
) -> Dict[str, Any]:
    """Process a single sample without CoT (understanding only)"""

    sample_id = sample.get('id', sample.get('idx', 'unknown'))
    # question = sample.get('question', sample.get('input_prompt', ''))
    question = load_question(sample, question_field=question_field)

    image_paths = get_sample_image_paths(sample)
    # gt_answer = sample.get('gt_answer', '')
    gt_answer = load_gt_answer(sample)

    result = {
        'id': sample_id,
        'question': question,
        # 保留原始样本的元信息，便于下游 benchmark adapter 与官方 metric 使用
        'type': sample.get('type'),
        'level': sample.get('level'),
        'images': list(image_paths),
        'gt_answer': gt_answer,
        'success': False,
        'error': None,
        'answer': None,
        'full_output': None,
        'reasoning_steps': []
    }

    try:
        # Load images
        images = None
        if image_paths:
            images = load_images(image_paths, image_base_dir)
            if images is None:
                result['error'] = 'Failed to load one or more images'
                return result

        # Prepare input
        if images:
            current_input = images + [question] if image_first else [question] + images
        else:
            current_input = [question]

        # Run inference (understanding mode only)
        output = inferencer.interleave_inference(
            current_input,
            understanding_output=True,
            system_prompt=system_prompt,
            **inference_hyper
        )

        # Extract text from output
        full_output = output[0]

        # Try to extract the actual response
        if '<|im_start|>' in full_output and '<|im_end|>' in full_output:
            extracted_text = full_output.split('<|im_end|>')[0].split('<|im_start|>')[-1].strip()
        else:
            extracted_text = full_output

        # Extract answer
        predicted_answer = extract_answer(extracted_text)

        result['success'] = True
        result['answer'] = predicted_answer
        result['full_output'] = extracted_text

    except Exception as e:
        result['error'] = str(e)
        print(f"Error processing sample {sample_id}: {e}")

    return result


def process_sample_cot(
    sample: Dict[str, Any],
    inferencer: InterleaveInferencer,
    image_base_dir: str,
    output_dir: str,
    inference_hyper: Dict[str, Any],
    system_prompt: str,
    max_iterations: int = 10,
    save_artifacts: bool = False,
    question_field: str | None = None,
) -> Dict[str, Any]:
    """Process a single sample with full CoT reasoning and image generation"""

    sample_id = sample.get('id', sample.get('idx', 'unknown'))
    # question = sample.get('question', sample.get('input_prompt', ''))
    question = load_question(sample, question_field=question_field)

    image_paths = get_sample_image_paths(sample)
    # gt_answer = sample.get('gt_answer', '')
    gt_answer = load_gt_answer(sample)

    result = {
        'id': sample_id,
        'question': question,
        # 同样保留原始样本的任务/层级/图片信息
        'type': sample.get('type'),
        'level': sample.get('level'),
        'images': list(image_paths),
        'gt_answer': gt_answer,
        'success': False,
        'error': None,
        'answer': None,
        'full_output': None,
        'reasoning_steps': [],
        'generated_images': [],
        'input_images': []
    }

    # Create sample-specific output folder only when saving artifacts
    sample_output_dir = None
    images_folder = None
    if save_artifacts:
        sample_output_dir = os.path.join(output_dir, f"sample_{sample_id}")
        images_folder = os.path.join(sample_output_dir, "images")
        os.makedirs(images_folder, exist_ok=True)

    save_futures: List = []

    try:
        # Load and save input images
        images = None
        if image_paths:
            images = load_images(image_paths, image_base_dir)
            if images is None:
                result['error'] = 'Failed to load one or more images'
                return result

            # Save input images if requested
            if save_artifacts and images_folder is not None:
                for i, img in enumerate(images):
                    input_img_path = os.path.join(images_folder, f"input_image_{i+1}.png")
                    save_futures.append(_get_io_executor().submit(img.save, input_img_path))
                    result['input_images'].append(f"images/input_image_{i+1}.png")

        # Prepare initial input
        if images:
            current_input = [question] + images
        else:
            current_input = [question]

        # CoT reasoning loop
        reasoning_text = []
        reasoning_images = []
        iteration = 0

        while iteration < max_iterations:
            # Step 1: Get understanding output (text reasoning)
            output = inferencer.interleave_inference(
                current_input,
                understanding_output=True,
                system_prompt=system_prompt,
                **inference_hyper
            )

            full_output = output[0]

            # Extract text
            if '<|im_start|>' in full_output and '<|im_end|>' in full_output:
                extracted_text = full_output.split('<|im_end|>')[0].split('<|im_start|>')[-1].strip()
            else:
                extracted_text = full_output

            # Check for stopping conditions
            has_final_answer = 'Final Answer:' in extracted_text or '<answer>' in extracted_text

            # Add reasoning text
            reasoning_text.append(extracted_text)

            # Add to result
            step_data = {
                'step': iteration + 1,
                'text': extracted_text,
                'image': None
            }

            # If we have a final answer, stop
            if has_final_answer:
                current_input = current_input + [extracted_text]
                result['reasoning_steps'].append(step_data)
                break

            # Step 2: Generate image based on current reasoning
            current_input_with_reasoning = current_input + [extracted_text]

            try:
                output = inferencer.interleave_inference(
                    current_input_with_reasoning,
                    understanding_output=False,  # Generate image
                    system_prompt=system_prompt,
                    **inference_hyper
                )

                image_output = output[0]

                # Save generated image only when requested
                if save_artifacts and images_folder is not None:
                    image_filename = f'reasoning_image_{iteration + 1}.png'
                    image_path = os.path.join(images_folder, image_filename)
                    save_futures.append(_get_io_executor().submit(image_output.save, image_path))

                    relative_image_path = f"images/{image_filename}"
                    reasoning_images.append(image_output)
                    result['generated_images'].append(relative_image_path)

                    step_data['image'] = relative_image_path

                # Update input for next iteration
                current_input = current_input_with_reasoning + [image_output]

            except Exception as e:
                # If image generation fails, continue with text only
                print(f"Warning: Image generation failed at iteration {iteration + 1}: {e}")
                current_input = current_input_with_reasoning

            result['reasoning_steps'].append(step_data)
            iteration += 1

        # Extract final answer from the last reasoning step
        if reasoning_text:
            final_text = reasoning_text[-1]
            predicted_answer = extract_answer(final_text)
            result['answer'] = predicted_answer
            result['full_output'] = '\n\n'.join(reasoning_text)
        metadata_path = None
        if save_artifacts and sample_output_dir is not None:
            # metadata 引用 save_futures 写出的文件，必须先 join 再写 JSON
            for fut in save_futures:
                try:
                    fut.result()
                except Exception as e:
                    print(f"Warning: async image.save failed for sample {sample_id}: {e}")

            # Save metadata JSON alongside images
            metadata = {
                'id': sample_id,
                'question': question,
                'gt_answer': gt_answer,
                'answer': result['answer'],
                'input_images': result['input_images'],
                'reasoning_steps': result['reasoning_steps'],
                'total_steps': len(result['reasoning_steps']),
                'total_generated_images': len(result['generated_images'])
            }

            metadata_path = os.path.join(sample_output_dir, "metadata.json")
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)

        result['success'] = True
        if metadata_path is not None:
            result['metadata_path'] = metadata_path

    except Exception as e:
        result['error'] = str(e)
        print(f"Error processing sample {sample_id}: {e}")
        import traceback
        traceback.print_exc()

    return result


def run_bagel_inference(
    model_path: str,
    input_file: str,
    output_file: str,
    image_base_dir: str = ".",
    output_dir: str = "inference_outputs",
    # 所有超参保留函数签名（便于独立调用），但默认值与 YAML 一致
    num_gpus: int | None = None,
    checkpoint_file: str = "model_bf16.safetensors",
    max_mem_per_gpu: str = "80GiB",
    seed: int = 42,
    mode: str = "qa",
    max_cot_iterations: int = 10,
    save_cot_artifacts: bool = False,
    do_sample: bool = True,
    text_temperature: float = 0.3,
    cfg_text_scale: float = 4.0,
    cfg_img_scale: float = 2.0,
    num_timesteps: int = 50,
    timestep_shift: float = 3.0,
    cfg_renorm_min: float = 0.0,
    cfg_renorm_type: str = "text_channel",
    benchmark: str | None = None,
    coord_format: str | None = None,
    resume_from: int | None = None,
    verbose: bool = True,
    base_model_path: str | None = None,
    max_think_token_n: int = 1000,
    model_yaml_config: dict | None = None,    # ← 新增：完整 YAML 配置
    question_field: str | None = None,
) -> None:
    """供外部（如 engines.py）调用的 Bagel 批量推理入口。"""
    args = argparse.Namespace(
        model_path=model_path,
        base_model_path=base_model_path,
        num_gpus=num_gpus,
        input_file=input_file,
        image_base_dir=image_base_dir,
        output_file=output_file,
        output_dir=output_dir,
        checkpoint_file=checkpoint_file,
        max_mem_per_gpu=max_mem_per_gpu,
        seed=seed,
        mode=mode,
        max_cot_iterations=max_cot_iterations,
        save_cot_artifacts=save_cot_artifacts,
        do_sample=do_sample,
        text_temperature=text_temperature,
        cfg_text_scale=cfg_text_scale,
        cfg_img_scale=cfg_img_scale,
        num_timesteps=num_timesteps,
        timestep_shift=timestep_shift,
        cfg_renorm_min=cfg_renorm_min,
        cfg_renorm_type=cfg_renorm_type,
        benchmark=benchmark,
        coord_format=coord_format,
        resume_from=resume_from,
        verbose=verbose,
        quiet=not verbose,
        max_think_token_n=max_think_token_n,
        model_yaml_config=model_yaml_config,
        question_field=question_field,
    )
    _run_bagel_with_args(args)


def _augment_crosspoint_question(
    question: str,
    sample: Dict[str, Any],
    benchmark: str | None,
    coord_format: str | None,
) -> str:
    """Append CrossPoint-specific coordinate output instructions to the question.

    Mirrors the official logic:
      question = question + ' Output the point coordinates in JSON format.'
    and adds a brief coordinate-format hint for clarity.
    """
    if benchmark != "crosspoint":
        return question

    item_type = sample.get("type", "")
    if item_type not in ["Fine-grained Grounding", "Correspondence-Pointing"]:
        return question

    suffix = " Output the point coordinates in JSON format."
    fmt = (coord_format or "").strip() or "absolute"
    if fmt == "relative_1000":
        suffix += " Use coordinates normalized to the range [0, 1000] (x, y)."
    elif fmt == "relative_1":
        suffix += " Use coordinates normalized to the range [0, 1] (x, y)."
    else:
        suffix += " Use absolute pixel coordinates (x, y) on the image."
    return question + suffix


def _bagel_setup_inference_context(args):
    """加载模型 + 初始化 inferencer / inference_hyper / system_prompt。

    抽出来是为了让单 worker 路径（_run_bagel_with_args）和多 worker 动态调度
    路径（run_bagel_worker_loop）共用同一套初始化逻辑。
    """
    yaml_cfg = getattr(args, "model_yaml_config", None) or {}
    arch_cfg = yaml_cfg.get("architecture", {})
    inf_cfg = yaml_cfg.get("inference", {})
    prompts_cfg = yaml_cfg.get("system_prompts", {})

    import random
    import numpy as np

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    # benchmark=True：让 VAE / SigLIP ViT 的 conv 走 cuDNN autotune；推理场景下可接受 ulp 级非决定性
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    mode = getattr(args, "mode", "qa")

    if mode == "interleaved_cot" and getattr(args, "save_cot_artifacts", False):
        os.makedirs(args.output_dir, exist_ok=True)

    model, vae_model, tokenizer, vae_transform, vit_transform, new_token_ids = setup_model(args, arch_config=arch_cfg)

    inferencer = InterleaveInferencer(
        model=model,
        vae_model=vae_model,
        tokenizer=tokenizer,
        vae_transform=vae_transform,
        vit_transform=vit_transform,
        new_token_ids=new_token_ids,
    )

    inference_hyper = dict(
        do_sample=args.do_sample,
        text_temperature=args.text_temperature,
        cfg_text_scale=args.cfg_text_scale,
        cfg_img_scale=args.cfg_img_scale,
        cfg_interval=inf_cfg.get("cfg_interval", [0.0, 1.0]),
        timestep_shift=args.timestep_shift,
        num_timesteps=args.num_timesteps,
        cfg_renorm_min=args.cfg_renorm_min,
        cfg_renorm_type=args.cfg_renorm_type,
        max_think_token_n=args.max_think_token_n,
    )

    system_prompt = prompts_cfg.get(mode, _DEFAULT_SYSTEM_PROMPTS.get(mode, _DEFAULT_SYSTEM_PROMPTS["qa"]))

    return {
        "mode": mode,
        "inferencer": inferencer,
        "inference_hyper": inference_hyper,
        "system_prompt": system_prompt,
        "inf_cfg": inf_cfg,
        "question_field": getattr(args, "question_field", None),
    }


def _bagel_process_and_build_output(sample, ctx, args):
    """对单个样本做（可能的）CrossPoint question 改写 → 推理 → 组装 output_result。

    返回 (output_result, result_dict)：
    - output_result: 要写入 JSONL 的最终记录
    - result_dict: process_sample_* 的完整返回（含 success/answer/gt_answer 等，供调用方做统计）
    """
    mode = ctx["mode"]
    inferencer = ctx["inferencer"]
    inference_hyper = ctx["inference_hyper"]
    system_prompt = ctx["system_prompt"]
    inf_cfg = ctx["inf_cfg"]
    question_field = ctx["question_field"]

    benchmark = getattr(args, "benchmark", None)
    coord_format = getattr(args, "coord_format", None)
    if benchmark == "crosspoint":
        orig_q = sample.get("question", sample.get("input_prompt", ""))
        sample = dict(sample)
        sample["question"] = _augment_crosspoint_question(
            orig_q, sample, benchmark, coord_format
        )

    if mode == "interleaved_cot":
        result = process_sample_cot(
            sample=sample,
            inferencer=inferencer,
            image_base_dir=args.image_base_dir,
            output_dir=args.output_dir,
            inference_hyper=inference_hyper,
            system_prompt=system_prompt,
            max_iterations=args.max_cot_iterations,
            save_artifacts=getattr(args, "save_cot_artifacts", False),
            question_field=question_field,
        )
    else:
        result = process_sample_simple(
            sample=sample,
            inferencer=inferencer,
            image_base_dir=args.image_base_dir,
            inference_hyper=inference_hyper,
            system_prompt=system_prompt,
            image_first=inf_cfg.get("image_first", False),
            question_field=question_field,
        )

    # 以输入 sample 为基底，透传所有原始字段（mmbench_index / circular_group /
    # l2_category / source 等 benchmark 专属字段），再用推理结果覆盖需要更新的键。
    # 若只保留固定字段白名单，下游 adapter 的分组键会丢失导致评分全零。
    output_result = dict(sample)
    output_result.update({
        'id': result.get('id', sample.get('id')),
        'question': result.get('question', sample.get('question')),
        'gt_answer': result.get('gt_answer', sample.get('gt_answer')),
        'images': result.get('images', sample.get('images')),
        'type': result.get('type', sample.get('type')),
        'level': result.get('level', sample.get('level')),
        'success': result['success'],
        'error': result['error'],
        'answer': result['answer'],
        'full_output': result['full_output'],
        'num_reasoning_steps': len(result.get('reasoning_steps', [])),
        'num_generated_images': len(result.get('generated_images', [])),
        'metadata_path': result.get('metadata_path', None),
    })
    return output_result, result


def run_bagel_worker_loop(args, task_queue, result_queue) -> None:
    """多 worker 动态调度模式的子进程主循环。

    一次性 setup 模型，然后循环从 task_queue 取 (idx, sample)，
    调推理 + 组装 output_result，push 到 result_queue。

    - 以 None 作为 sentinel 结束循环
    - 捕获异常并以 (idx, None, repr(exc)) 形式回传，交主进程决定是否继续
    """
    ctx = _bagel_setup_inference_context(args)
    try:
        while True:
            item = task_queue.get()
            if item is None:
                break
            idx, sample = item
            try:
                output_result, _ = _bagel_process_and_build_output(sample, ctx, args)
                result_queue.put((idx, output_result, None))
            except Exception as exc:  # noqa: BLE001
                import traceback
                tb = traceback.format_exc()
                result_queue.put((idx, None, f"{repr(exc)}\n{tb}"))
    finally:
        # SIGTERM 时 atexit 不保证执行，这里兜底等待所有 pending image.save 落盘
        _shutdown_io_executor()


def _run_bagel_with_args(args) -> None:
    verbose = getattr(args, "verbose", not getattr(args, "quiet", False))

    ctx = _bagel_setup_inference_context(args)
    mode = ctx["mode"]

    # Load input data
    print(f"Loading input data from: {args.input_file}")
    with open(args.input_file, 'r', encoding='utf-8') as f:
        samples = [json.loads(line) for line in f]

    total_samples = len(samples)
    resume_from = getattr(args, "resume_from", None) or 0
    if resume_from < 0:
        resume_from = 0
    if resume_from > total_samples:
        resume_from = total_samples

    print(f"Loaded {total_samples} samples")
    if resume_from > 0:
        print(f"Resuming from sample index {resume_from} (already processed: {resume_from}/{total_samples})")
    print(f"Inference mode: {mode}")

    # Process samples
    success_count = 0
    correct_count = 0
    evaluated_count = 0

    # Create output directory for output file
    output_dir = os.path.dirname(args.output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # 显式提示当前运行将写入的 JSONL 路径，便于在外部监控
    print(f"Writing incremental results to: {args.output_file}")

    # Open output file for writing incrementally（支持断点续写）
    file_mode = 'a' if resume_from > 0 and os.path.exists(args.output_file) else 'w'
    remaining_samples = samples[resume_from:]
    total_remaining = len(remaining_samples)
    with open(args.output_file, file_mode, encoding='utf-8') as f_out:
        for local_idx, sample in enumerate(
            tqdm(remaining_samples, desc="Processing samples", total=total_remaining)
        ):
            i = resume_from + local_idx
            if verbose:
                print(f"\n{'='*80}")
                print(f"Processing sample {i+1}/{len(samples)}: {sample.get('id', 'unknown')}")
                print(f"Question: {sample.get('question', '')[:100]}...")

            output_result, result = _bagel_process_and_build_output(sample, ctx, args)

            if result['success']:
                success_count += 1

                gt = result.get('gt_answer')
                pred = result.get('answer')
                has_gt = gt not in (None, "")
                is_correct = False

                if has_gt and pred not in (None, ""):
                    evaluated_count += 1
                    gt_normalized = extract_answer(str(gt)) if "<answer>" in str(gt) else str(gt).strip()
                    question_text = result.get('question', '')
                    options_map = parse_options_from_question(question_text)
                    pred_letter = guess_letter_from_pred(str(pred).strip(), options_map)
                    gt_letter = guess_letter_from_pred(gt_normalized, options_map)
                    if pred_letter and gt_letter:
                        if pred_letter == gt_letter:
                            is_correct = True
                            correct_count += 1
                    elif str(pred).strip() == gt_normalized:
                        is_correct = True
                        correct_count += 1

                if verbose:
                    status = "✓ Inference OK"
                    if has_gt:
                        status += " | Correct" if is_correct else " | Wrong"
                    print(f"{status} - Predicted: {pred}")
                    print(f"  Ground truth: {gt}")
                    if mode == "interleaved_cot":
                        print(f"  Generated {len(result.get('generated_images', []))} images")
                        print(f"  Reasoning steps: {len(result.get('reasoning_steps', []))}")
            else:
                if verbose:
                    print(f"✗ Failed - Error: {result['error']}")

            f_out.write(json.dumps(output_result, ensure_ascii=False) + '\n')
            f_out.flush()

    # Print summary
    print(f"\n{'='*80}")
    print(f"Processing complete!")
    print(f"Total samples: {len(samples)}")
    print(f"Successful inference: {success_count}")
    print(f"Failed inference: {len(samples) - success_count}")
    print(f"Inference success rate: {success_count / len(samples) * 100:.2f}%")
    if evaluated_count > 0:
        accuracy = correct_count / evaluated_count * 100
        print(f"Evaluated samples (with gt_answer): {evaluated_count}")
        print(f"Correct answers: {correct_count}")
        print(f"Accuracy: {accuracy:.2f}%")
    print(f"Results saved to: {args.output_file}")
    if mode == "interleaved_cot" and getattr(args, "save_cot_artifacts", False):
        print(f"Generated images and metadata saved to: {args.output_dir}")


def main():
    """命令行入口。

    为了与评测框架的调用方式保持一致，这里也统一走
    ``run_bagel_inference`` 这一对外接口，而不是直接
    调用内部的 ``_run_bagel_with_args``。这样：

    - CLI 与评测工具使用同一套参数拼装与运行逻辑；
    - Bagel 模型加载 / 推理细节与上层 eval 规范（JSONL
      字段、benchmark 名称等）的边界更清晰。
    """
    args = parse_args()

    # 独立运行时也加载配置
    yaml_cfg = {}
    try:
        from spatial_eval_toolkit.config import load_model_config
        yaml_cfg = load_model_config("bagel", args.model_config)
    except ImportError:
        pass

    run_bagel_inference(
        model_path=args.model_path,
        base_model_path=getattr(args, "base_model_path", None),
        num_gpus=getattr(args, "num_gpus", None),
        input_file=args.input_file,
        image_base_dir=args.image_base_dir,
        output_file=args.output_file,
        output_dir=args.output_dir,
        mode=args.mode,
        benchmark=getattr(args, "benchmark", None),
        coord_format=getattr(args, "coord_format", None),
        resume_from=getattr(args, "resume_from", None),
        verbose=not getattr(args, "quiet", False),
        save_cot_artifacts=getattr(args, "save_cot_artifacts", False),
        model_yaml_config=yaml_cfg,
    )


if __name__ == "__main__":
    main()
