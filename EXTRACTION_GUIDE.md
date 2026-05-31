# UniDriveVLA — Component Extraction Guide

This guide maps which files/classes to pull from UniDriveVLA when you want
to add perception capabilities to your custom VLA.

## Components Worth Extracting

### 1. Mixture-of-Transformers (MoT) Expert Layers
**What**: Separate Q/K/V projections per expert (understanding, perception, action)
with masked joint attention to avoid representation interference.

**Files**:
- `nuScenes/projects/mmdet3d_plugin/unidrivevla/dense_heads/unidrivevla_vlm_qwenvl3.py`
  - Class: `Qwen3VLWithExpertModel`
  - Key method: `flex_attention_forward_optimized()` — implements masked joint attention
- `nuScenes/projects/mmdet3d_plugin/unidrivevla/dense_heads/flex_attention_opt.py`
  - `build_blockmask_unidrive()` — builds the attention mask for expert coordination

**How to use**: If you observe that adding spatial tokens degrades your VLM's
reasoning, extract the expert-specific Q/K/V layers and masked attention.

### 2. Sparse Perception Decoder
**What**: Query-based 3D detection, mapping, ego estimation, and motion prediction
from 2D VLM features. No dense BEV needed.

**Files**:
- `nuScenes/projects/mmdet3d_plugin/unidrivevla/dense_heads/unified_perception_decoder.py`
  - Class: `UnifiedPerceptionDecoder`
  - Handles: detection queries, map queries, ego queries, motion queries
  - Uses deformable attention + temporal cross-attention
- `nuScenes/projects/mmdet3d_plugin/models/detection3d/` — 3D detection blocks
- `nuScenes/projects/mmdet3d_plugin/models/map/` — online mapping blocks

**How to use**: Add a lightweight perception branch that takes VLM features
and produces detection/map outputs as auxiliary supervision.

### 3. Flow-Matching Action Expert
**What**: Continuous trajectory generation conditioned on LLM hidden states
via flow matching (noise → trajectory denoising).

**Files**:
- `nuScenes/projects/mmdet3d_plugin/unidrivevla/dense_heads/qwenvl3_vla_planning_head.py`
  - Class: `QwenVL3APlanningHead`
  - Action encoding/decoding with flow matching
  - Time embedding with beta-distribution sampling

**How to use**: Already simplified and included in your `my_vla/model/action_head.py`
as `FlowMatchingActionHead`.

### 4. Three-Stage Training Strategy
**What**: Progressive training that preserves VLM reasoning while adding
perception and planning.

**Files**:
- `pretrain_script/unidrivevla_nusc_2b_stage1.sh` — Stage 0 (VLM pretraining)
- `nuScenes/projects/configs/UniDriveVLA/unidrivevla_stage1_*` — Stage 1 configs
- `nuScenes/projects/configs/UniDriveVLA/unidrivevla_stage2_*` — Stage 2 configs

**Key insight**: In Stage 1, use LoRA on LLM + 0.5x LR multiplier for backbone.
In Stage 2, freeze VLM and only train experts. This prevents catastrophic
forgetting. Already integrated into your training config.

### 5. Occupancy Prediction (Auxiliary)
**What**: Latent occupancy prediction via VAE for dense spatial understanding.

**Files**:
- `nuScenes/projects/mmdet3d_plugin/unidrivevla/dense_heads/modules.py`
  - Class: `OccLatentDecoder` — OccWorld-style VAE
  - Class: `DenseDepthNet` — depth estimation from image features

**How to use**: Add as auxiliary loss to improve spatial understanding without
needing explicit 3D supervision.

### 6. System Prompts & Constants
**Files**:
- `nuScenes/projects/mmdet3d_plugin/unidrivevla/dense_heads/constants.py`
  - `NUSCENES_SYSTEM_PROMPT` — driving system prompt
  - `NUSCENES_VIEW_TOKENS` — special tokens for each camera view
  - `_NAV_CMD_FIXED` — navigation command mappings

## Qwen3-VL vs Qwen2.5-VL

UniDriveVLA uses Qwen3-VL (newer, SigLIP-2 vision encoder).
Your skeleton currently uses Qwen2.5-VL-3B for simplicity.

To upgrade:
1. Change `pretrained_model_path` to `Qwen/Qwen3-VL-2B-Instruct`
2. Update `backbone_type` (you'll need to add Qwen3-VL support to backbone.py)
3. The Qwen3-VL custom code is in `qwenvl3/transformers_replace/`
