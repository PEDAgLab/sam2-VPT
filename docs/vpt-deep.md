📝 Implementing Deep Visual Prompt Tuning on SAM2
This document outlines the step-by-step process for integrating a deep Visual Prompt Tuning (VPT) module into the SAM2 model. The goal is to adapt the powerful SAM2 model to domain-specific tasks, such as agricultural imaging, by training a small number of prompt parameters while keeping the main backbone frozen. This approach allows for efficient and modular adaptation.

🧠 Conceptual Overview

Visual Prompt Tuning, as detailed in the paper "Visual Prompt Tuning" (Jia et al., 2022), introduces a small set of trainable parameters (prompts) into the input space of a frozen pretrained model. For our implementation, we will use deep VPT, where prompts are inserted at multiple layers of the transformer-based image encoder. This allows the model to learn task-specific modifications to intermediate representations without altering the base model's weights.

Key Requirements:

Frozen Backbone: All weights of the original SAM2 model, particularly the Hiera image encoder, must remain frozen during training.

Trainable Prompts: A new set of learnable prompt embeddings will be introduced into the image encoder.

Separate Weights: The trained VPT weights must be saved in a separate file from the main SAM2 checkpoint. This allows for easy swapping and disabling of the VPT module.

# 1) Where the prompts go

- **Target module:** the **image encoder** (ViT-like / Hiera in SAM2) that turns a 1024×1024 image into a 64×64×256 embedding grid (i.e., 4096 patch tokens with hidden size 256).
- **VPT-deep rule:** at the **input of every transformer block** `l = 1…L`, concatenate `p` **learnable prompt tokens** (shape `[B, p, d]`) to the sequence **before** the block’s self-attention/MLP.
- **Keep everything else frozen:** freeze all backbone weights; train only prompt parameters (and optionally a tiny head—see §6).

# 2) Token shapes and flow (SAM2 image path)

Let:

- `m = 64 × 64 = 4096` patch tokens
- `d = 256` hidden size
- optional `[CLS]` or other global tokens used by the backbone = `c` (for SAM2, `c=0`; CLS is not used)

**Per block ****\`\`****:**

1. You have current sequence `X_l ∈ ℝ^{B × (m + c) × d}`.
2. You create **per-layer prompts** `P_l ∈ ℝ^{1 × p × d}` (broadcast to batch).
3. Build input to the block:\
   `Z_l = concat(P_l (p tokens), X_l)  →  ℝ^{B × (p + m + c) × d}`.
4. Run the standard transformer block on `Z_l` to get `Z'_l`.
5. **Drop prompts** (keep `[CLS]` if present) to recover the patch stream:\
   `X_{l+1} = take_patches_and_cls(Z'_l)  →  ℝ^{B × (c + m) × d}`.

**Final output to SAM2’s mask decoder:** **only the patch tokens**—i.e., **do not pass the prompt tokens forward**. Reshape patches → `64×64×256` for the pixel/mask path, exactly as before.

# 3) Attention masks & positional encodings

- **Attention:** In SAM2’s Hiera (windowed attention), treat prompts as **global tokens** that attend to all windows and are attended by all tokens. Prepend prompts and let them bypass window partitioning.
- **Positional encodings:** Keep the **existing 2D pos-enc** on patch tokens untouched. Prompts don’t have a spatial position; give them **their own learned ****\`\`**** positional embeddings** per layer. Do **not** add 2D pos-enc to prompts.

# 4) Parameterization choices

- **Deep vs shallow:** Use **deep** prompts: a distinct `P_l` per block. Sharing across layers is possible but usually weaker.
- **How many tokens (**\`\`**):** start with **8 or 16**; ablate {4, 8, 16, 32}. Larger `p` increases attention cost linearly.
- **Init:** small Gaussian (e.g., `𝒩(0, 1e-3)`), or Xavier uniform. Keep layernorm/biases frozen.

# 5) Training loop (frozen backbone)

- **Freeze**: image encoder (all blocks), image patch embed, pos-encs, mask decoder, and prompt encoder initially.
- **Trainable**: `P_1…P_L` (and optionally §6 small adapters).
- **Supervision**: whatever you already use downstream (e.g., mask losses in SAM2’s decoder, detection/seg losses for your task). Backprop will flow through the frozen encoder but only update prompts.
- **Optim:** AdamW, lr `1e-3` for prompts, `wd=0.0–1e-4`, cosine decay, 20–100 epochs depending on data size.
- **Batching**: prompts are tiny; memory overhead comes from longer sequences in attention: `(m+c+p)` vs `(m+c)`.

# 6) Optional: tiny “exit adapter” for stability (PEFT+)

Some SAM2 builds expose a **pixel decoder or projection head** after the ViT. If you see mild underfitting with prompts alone, allow a **single linear layer** `W ∈ ℝ^{d×d}` after the backbone (applied to patch tokens only). This adds \~65k params at `d=256` and often boosts adaptation, still very lightweight.

# 7) Pseudocode (drop-in wrapper around a Hiera block)

```python
class DeepPromptedBlock(nn.Module):
    def __init__(self, base_block, d, p):
        super().__init__()
        self.base = base_block           # the frozen SAM2 block
        self.prompts = nn.Parameter(torch.randn(1, p, d) * 1e-3)
        self.prompt_pos = nn.Parameter(torch.zeros(1, p, d))  # optional

        # freeze base
        for p_ in self.base.parameters():
            p_.requires_grad = False

    def forward(self, x_seq):
        # x_seq: [B, m, d] patch tokens
        B = x_seq.size(0)
        P = (self.prompts + self.prompt_pos).expand(B, -1, -1)  # [B, p, d]

        z_in = torch.cat([P, x_seq], dim=1)                     # [B, p+m, d]

        z_out = self.base(z_in)

        # drop prompts after the block
        x_out = z_out[:, P.size(1):, :]                         # [B, m, d]
        return x_out
```

Wrap **every** backbone block with this adapter; keep downstream unchanged. At the end, **reshape only the patch tokens** to `64×64×256` for the mask path.

# 8) Multi-scale / pixel-decoder considerations

If your SAM2 variant builds a **feature pyramid** from the final patch grid:

- You’re fine—prompts **do not** change spatial resolution; the pixel decoder sees the same `64×64×256` tensor.
- If the encoder outputs **multiple resolutions** (e.g., through downsampling stages), apply VPT to **each transformer stage** that has self-attention; still discard prompts before handing features to the next stage’s spatial ops.

# 9) Video / memory (SAM2-video)

- Prompts are **per-frame adapters**; they are applied in the **image encoder forward** for each frame.
- They are **not stored in the memory bank**. SAM2’s memory FIFO still contains only spatial memories (mask-fused features) and object pointers (decoder mask tokens).
- CLS is not used in SAM2; no need to handle it for video.
- Windowed attention in Hiera remains unchanged; prompts act as global tokens visible to all windows.

# 10) What changes computationally

- **Sequence length per block** increases by `+p`. FLOPs grow mostly in attention:\
  `O((m+p)^2 · d)` vs `O(m^2 · d)`. With `m=4096` and `p=16`, the relative increase is small (\~0.8% in the quadratic term).
- **Activation memory** grows slightly from the extra tokens. It’s usually negligible vs the 4096 patch tokens.

# 11) Practical tips & pitfalls

- **Learning rate**: prompts like higher LR than typical backbone finetunes.
- **Normalization**: if your backbone uses **pre-LN**, you’re fine. If **post-LN**, consider a small LN on prompts before concat.
- **Windowed attention**: ensure prompts are not silently dropped by window partitioning. Treat them as global tokens appended outside the grid.
- **Ablations**: (i) shallow vs deep; (ii) `p`; (iii) with/without tiny exit adapter; (iv) training mask decoder head as well (often not necessary).

---

# 12) Repo integration sketch (Meta SAM2)

Add wrapper class `DeepPromptedBlock` to `sam2/modeling/modules/deep_prompt_wrap.py`. Then, add a utility to replace encoder blocks in `deep_prompt_utils.py`:

```python
def wrap_encoder_with_deep_prompts(encoder: nn.Module, d: int, p: int):
    for stage in encoder.stages:
        for i in range(len(stage.blocks)):
            stage.blocks[i] = DeepPromptedBlock(stage.blocks[i], d, p)
```

Finally, in `build_sam2_model` after constructing the encoder:

```python
if cfg.VPT:
    wrap_encoder_with_deep_prompts(model.image_encoder, d=256, p=16)
```

This ensures SAM2’s Hiera encoder is patched with VPT-deep while preserving all video/memory functionality. Prompts act as adapters inside the encoder but do not alter outputs expected by the mask decoder or memory bank.



# 13) Implementation plan for `hieradet.py` (SAM2 Hiera) — Deep Visual Prompt Tuning (VPT‑deep)

This section specifies **what to change, why, and how to test it** so a coding agent can implement and verify VPT‑deep on SAM2’s Hiera backbone. The design preserves **shape compatibility** with the existing SAM2 decoder & video memory code, **keeps the SAM2 backbone weights frozen**, and stores **prompt weights in a separate checkpoint file** so they can be swapped per task.

## Goals & Rationale

- **Modularity:** Add a tiny set of **learnable prompt tokens per transformer block** (VPT‑deep) that modulate features without altering tensor shapes expected downstream (e.g., `B×256×64×64`).
- **Zero disruption:** Do **not** change spatial geometry or windowing; do **not** store prompts in video memory; maintain compatibility with all SAM2 heads.
- **Swap-in adaptation:** Save prompt parameters to a **separate weights file** (`.vpt.pt`) so tasks can enable/disable or swap prompt banks without touching the frozen Hiera checkpoint.
- **Frozen backbone:** **All** original SAM2/Hiera weights remain **frozen at all times**.

## High‑level design

1. **KV‑only prompt augmentation inside attention**: Keep **queries (Q)** tied to the `H×W` grid; **only augment keys/values (K/V)** with `p` non-spatial prompt tokens. This preserves output length (one output per pixel) and leaves window partition/unpartition intact.
2. **Per‑block prompts (VPT‑deep):** Each `MultiScaleBlock` `i` gets its own parameter `P_i ∈ ℝ^{1×p×d_i}`, where `d_i = block.dim_out`.
3. **Default OFF:** VPT is disabled by default (no behavior change). Enabling VPT creates trainable prompt parameters and freezes all else.
4. **Separate checkpoint:** Expose `save_vpt_weights(path)` / `load_vpt_weights(path)` on the encoder to persist only prompt params + minimal metadata.

---

## File‑level changes (all in `hieradet.py`)

### A) `MultiScaleAttention` — enable K/V prompts

**Why:** We need a place to mix prompts with **K/V** while leaving **Q** length and 2D geometry untouched.

**What to change:**

- Split the existing `qkv` projection into `and` for image tokens, and add a lightweight \`\` to map prompt tokens (which already live in `dim_out` space) to K/V.
- Update `forward` to accept optional `kv_prompts` of shape `[B, p, dim_out]`. Concatenate projected prompt K/V to image K/V along the sequence length (L) dimension. Continue with SDPA as usual.

**Implementation sketch:**

```python
class MultiScaleAttention(nn.Module):
    def __init__(self, dim, dim_out, num_heads, q_pool: nn.Module = None):
        super().__init__()
        self.dim, self.dim_out, self.num_heads = dim, dim_out, num_heads
        self.q_pool = q_pool
        self.q  = nn.Linear(dim, dim_out)
        self.kv = nn.Linear(dim, dim_out * 2)
        self.kv_prompts = nn.Linear(dim_out, dim_out * 2, bias=False)
        self.proj = nn.Linear(dim_out, dim_out)

    def forward(self, x: torch.Tensor, kv_prompts: torch.Tensor = None) -> torch.Tensor:
        B, H, W, _ = x.shape
        q = self.q(x).reshape(B, H * W, self.num_heads, -1)
        if self.q_pool:
            q2d = q.reshape(B, H, W, self.num_heads, -1)
            q2d = do_pool(q2d, self.q_pool)  # keeps (B,H',W',heads,C)
            H, W = q2d.shape[1:3]
            q = q2d.reshape(B, H * W, self.num_heads, -1)

        kv = self.kv(x).reshape(B, H * W, 2, self.num_heads, -1)
        k, v = torch.unbind(kv, dim=2)  # [B, HW, heads, C]

        if kv_prompts is not None and kv_prompts.numel() > 0:
            kvp = self.kv_prompts(kv_prompts).reshape(B, -1, 2, self.num_heads, -1)
            kp, vp = torch.unbind(kvp, dim=2)  # [B, p, heads, C]
            k = torch.cat([k, kp], dim=1)
            v = torch.cat([v, vp], dim=1)

        x = F.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2), v.transpose(1,2))
        x = x.transpose(1,2).reshape(B, H, W, -1)
        return self.proj(x)
```

### B) `MultiScaleBlock.forward` — thread per‑block prompts through attention

**Why:** We must pass the correct prompt bank into attention **after** window partitioning, and tile it across the window mini‑batches. We still return the standard `(B,H,W,C)` tensor.

**What to change:**

- Add optional arg `vpt_prompts: torch.Tensor = None` with shape `[1, p, dim_out]`.
- After `window_partition`, expand to `[B*n_windows, p, dim_out]` and pass as `kv_prompts`.
- No change to residual, MLP, window unpartition, or Q pooling logic.

**Implementation sketch:**

```python
class MultiScaleBlock(nn.Module):
    # ... (ctor unchanged)
    def forward(self, x: torch.Tensor, vpt_prompts: torch.Tensor = None) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        if self.dim != self.dim_out:
            shortcut = do_pool(self.proj(x), self.pool)

        window_size = self.window_size
        if window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, window_size)  # [B*nw, ws, ws, C]

        kv_prompts = None
        if vpt_prompts is not None and vpt_prompts.numel() > 0:
            kv_prompts = vpt_prompts.expand(x.shape[0], -1, -1)  # tile across windows

        x = self.attn(x, kv_prompts=kv_prompts)

        if self.q_stride:
            window_size = self.window_size // self.q_stride[0]
            H, W = shortcut.shape[1:3]
            pad_h = (window_size - H % window_size) % window_size
            pad_w = (window_size - W % window_size) % window_size
            pad_hw = (H + pad_h, W + pad_w)

        if self.window_size > 0:
            x = window_unpartition(x, window_size, pad_hw, (H, W))

        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x
```

### C) `Hiera` — manage VPT state, keep base frozen, separate weights

**Why:** Centralize VPT control, keep Hiera frozen, and expose save/load for prompts.

**What to change:**

- **State:** Add `self.vpt_num_tokens`, `self.vpt_prompts: nn.ParameterList`, and methods to `enable_vpt(p)`, `disable_vpt()`, `vpt_parameters()`.
- **Freeze:** In `enable_vpt`, set `requires_grad=False` on **all** non‑VPT params.
- **I/O:** Implement `save_vpt_weights(path)` / `load_vpt_weights(path)` to persist only prompt parameters + metadata (e.g., list of `dim_out` per block, `p`, git commit, SAM2 version).
- **Forward:** Pass per‑block prompt to each block: `x = blk(x, vpt_prompts=self.vpt_prompts[i] if enabled else None)`.

**Implementation sketch:**

```python
class Hiera(nn.Module):
    def __init__(...):
        super().__init__()
        # ... existing init ...
        self.vpt_num_tokens = 0
        self.vpt_prompts = nn.ParameterList()

    # --- VPT controls ---
    def enable_vpt(self, p: int = 16):
        assert p > 0
        self.vpt_num_tokens = int(p)
        self.vpt_prompts = nn.ParameterList()
        for blk in self.blocks:
            d = blk.dim_out
            P = nn.Parameter(torch.randn(1, p, d) * 1e-3)
            self.vpt_prompts.append(P)
        # freeze ALL non‑VPT params
        for n, param in self.named_parameters():
            if not n.startswith("vpt_prompts."):
                param.requires_grad = False

    def disable_vpt(self):
        self.vpt_num_tokens = 0
        self.vpt_prompts = nn.ParameterList()

    def vpt_enabled(self) -> bool:
        return self.vpt_num_tokens > 0 and len(self.vpt_prompts) == len(self.blocks)

    def vpt_parameters(self):
        for n, p in self.named_parameters():
            if n.startswith("vpt_prompts.") and p.requires_grad:
                yield p

    def save_vpt_weights(self, path: str, extra_meta: dict = None):
        meta = {
            "p": self.vpt_num_tokens,
            "dims": [blk.dim_out for blk in self.blocks],
            **(extra_meta or {}),
        }
        torch.save({"meta": meta, "state_dict": self.vpt_prompts.state_dict()}, path)

    def load_vpt_weights(self, path: str, strict: bool = True):
        sd = torch.load(path, map_location="cpu")
        meta, vpt_sd = sd.get("meta", {}), sd["state_dict"]
        assert meta.get("p", 0) > 0
        # reconstruct to correct shapes
        self.enable_vpt(meta["p"])  # creates ParameterList with right dims
        self.vpt_prompts.load_state_dict(vpt_sd, strict=strict)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.patch_embed(x)
        x = x + self._get_pos_embed(x.shape[1:3])
        outputs = []
        for i, blk in enumerate(self.blocks):
            P = self.vpt_prompts[i] if self.vpt_enabled() else None
            x = blk(x, vpt_prompts=P)
            if (i == self.stage_ends[-1]) or (i in self.stage_ends and self.return_interm_layers):
                outputs.append(x.permute(0, 3, 1, 2))
        return outputs
```

> **Important:** The **SAM2 backbone weights remain completely frozen at all times**. Only `vpt_prompts.*` participate in optimization.

---

## Config & builder plumbing

- Add config options (names are suggestions):
  - `VPT.ENABLED: bool` (default `false`)
  - `VPT.NUM_TOKENS: int` (default `16`)
  - `VPT.WEIGHTS: str | null` (path to `.vpt.pt`; optional)
- In the model factory (where `Hiera` is constructed):
  1. Build Hiera normally (load **base Hiera checkpoint** here, as usual).
  2. If `VPT.ENABLED`, call `encoder.enable_vpt(VPT.NUM_TOKENS)`.
  3. If `VPT.WEIGHTS` is set and file exists, call `encoder.load_vpt_weights(path)`.
  4. Expose `encoder.save_vpt_weights(out_path)` to checkpoints.
- **Optimizer construction:** use only `model.image_encoder.vpt_parameters()` to build the optimizer param list; **do not** include any other parameters unless explicitly allowed.

Example:

```python
params = list(model.image_encoder.vpt_parameters())
opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
```

---

## Tests & acceptance criteria

### 1) Shape & API invariance (unit test)

- Input: `x ~ N(0,1)` with shape `[1,3,1024,1024]`.
- With VPT disabled and enabled (`p=16`), ensure **encoder returns the same set of tensors & shapes** (e.g., last stage `B×256×64×64`).
- Assert no change to dict keys/order if your encoder returns a list or dict of features.

### 2) Gradient routing (unit test)

- After `enable_vpt`, verify `sum(p.numel() for p in model.parameters() if p.requires_grad)` equals the total in `vpt_prompts` only.
- Backprop a dummy loss; assert **non‑zero grads** on `vpt_prompts.*` and **zero** on all others.

### 3) Save/Load round‑trip (unit test)

- Train for a few steps, call `save_vpt_weights("/tmp/taskA.vpt.pt")`.
- Create a fresh encoder, `enable_vpt(p)`; load the saved file. Compare `state_dict()` tensors for equality.

### 4) Toggling behavior (integration)

- With identical seeds and VPT disabled, baseline outputs are deterministic. Enabling VPT with **zeroed** prompts should approximate baseline (minor floating differences OK if LayerNorms are present). With random prompts, outputs should change measurably.

### 5) Windowing & stage transitions

- Use inputs whose `H,W` are not multiples of window sizes. Ensure `window_partition/unpartition` works with prompts and stage Q pooling—no shape/assert errors.

### 6) Video path compatibility

- Run a short video sequence through the full SAM2 pipeline (memory on). Confirm **no prompts are written to memory**, and memory bank sizes, object pointers, and output shapes are unchanged. mAP/IoU should compute without code changes.

### 7) Performance overhead

- Measure latency / tokens for `p∈{0,8,16,32}` at `1024×1024`. Overhead should scale \~linearly with `p` and stay modest (attention dominates with `m=4096`).

**Acceptance criteria:** All tests above pass; no regressions when `VPT.ENABLED=false`.

---

## Training recipe (prompts‑only)

- **Freeze** everything except `vpt_prompts.*` (enforced by `enable_vpt`).
- **Optimizer:** `AdamW(lr=1e-3, wd=1e-4)`; prompts often benefit from higher LR than typical finetunes.
- **Schedule:** cosine decay or step; 20–100 epochs depending on data size.
- **Losses:** unchanged (e.g., standard SAM2 heads). Backprop flows through encoder but only prompt params update.
- **Mixed precision / DDP:** Supported; ensure VPT params are on the right device/dtype before optimizer init.

---

## Separate weights file policy

- **Base Hiera checkpoint:** remains the canonical, **frozen** encoder file (e.g., `hiera_base.pt`).
- **Prompt weights per task:** save as `*.vpt.pt` (e.g., `grapeseg_taskA.vpt.pt`). Contents: `{"meta": {"p": int, "dims": List[int], "task": str, ...}, "state_dict": vpt_prompts.state_dict() }`.
- **Swap‑in workflow:**
  1. Load base Hiera as usual.
  2. `enable_vpt(p)`.
  3. `load_vpt_weights(task_specific_file)`.
  4. To disable: `disable_vpt()` (no code path changes needed).

---

## Pitfalls & guardrails

- **Dim mismatch:** Each prompt bank must match **block.dim\_out**. Always rebuild prompts in `enable_vpt(p)` so shapes match this checkpoint.
- **Window strictness:** Some window ops assume fixed token counts; our KV‑only approach avoids changing `HW`, so these asserts should not trigger.
- **Device/Dtype:** Move prompts to the same device/dtype as the encoder before forward/optimizer init.
- **Serialization:** When changing numbers of blocks or dims (e.g., different Hiera variant), re‑run `enable_vpt(p)` before loading older `.vpt.pt` (and permit non‑strict load with a warning).
- **Memory safety:** Do **not** push prompts into video memory; they are per‑frame adapters only.

---

## Minimal usage example

```python
enc = Hiera(...)
enc.load_state_dict(torch.load("hiera_base.pt"))  # frozen base
enc.enable_vpt(p=16)
# Optionally load task prompts
if os.path.exists("taskA.vpt.pt"):
    enc.load_vpt_weights("taskA.vpt.pt")

optimizer = torch.optim.AdamW(enc.vpt_parameters(), lr=1e-3, weight_decay=1e-4)

# training loop unchanged; only prompts update
for images, targets in loader:
    feats = enc(images)
    loss = head_loss(feats, targets)
    optimizer.zero_grad(); loss.backward(); optimizer.step()

enc.save_vpt_weights("taskA.vpt.pt", extra_meta={"task":"grape_berries"})
```

This plan keeps the **SAM2 backbone frozen**, adds **per‑block prompt adapters** that preserve all shapes and video behavior, and cleanly separates **prompt weights** for easy task‑specific swapping and enable/disable at runtime.

---

# 14) Implementation Plan for Wrapper-Based VPT on SAM2 Hiera Backbone

## 1. File Structure & Organization
- **Primary Implementation**: Create `sam2/modeling/backbones/hiera_vpt.py` - VPT-enhanced version of Hiera
- **Wrapper Classes**: Create `sam2/modeling/backbones/vpt_wrappers.py` for attention and block wrappers
- **Utility Module**: Create `sam2/modeling/backbones/vpt_utils.py` for prompt management helpers
- **Tests**: Add `tests/test_hiera_vpt.py`

## 2. Core Implementation Strategy

### A. Thin Wrapper Architecture
- **MultiScaleAttentionVPTWrapper**: Thin wrapper around frozen `MultiScaleAttention`
- **MultiScaleBlockVPTWrapper**: Wrapper around complete transformer block
- **HieraVPT**: Main class that manages wrapper instantiation and VPT state
- **Modularity**: Original SAM2 backbone remains completely untouched and frozen

### B. KV-Only Prompt Injection
- **Intercept forward calls**: Wrapper intercepts input, injects KV prompts, calls original attention
- **Preserve Q geometry**: Queries remain tied to H×W grid, only K/V are augmented
- **Separate prompt storage**: Each wrapper stores its own prompt embeddings (`nn.ParameterList`)

### C. Wrapper Structure
```python
class MultiScaleAttentionVPTWrapper(nn.Module):
    def __init__(self, base_attention, num_prompts):
        # Hold reference to frozen original attention
        # Store prompt embeddings
        # Freeze base attention parameters
    
    def forward(self, x):
        # Extract Q from image tokens
        # Concatenate prompt K/V with image K/V
        # Call original attention with augmented K/V
        # Return original attention output
```

### D. Block-Level Wrapping
```python
class MultiScaleBlockVPTWrapper(nn.Module):
    def __init__(self, base_block, num_prompts):
        # Replace block.attn with MultiScaleAttentionVPTWrapper
        # Keep all other components (MLP, norms, etc.) unchanged
        # Freeze all base block parameters
```

## 3. Key Design Decisions

### A. Wrapper-Based Approach
- **Rationale**: Keep SAM2 backbone completely clean and swappable
- **Implementation**: Thin wrappers that intercept and augment, then delegate to original
- **Benefits**: Strict modularity, easy enable/disable, separate VPT weights

### B. KV-Only Augmentation
- **Preserve Q geometry**: Queries always come from H×W grid
- **Augment K/V only**: Concatenate prompt K/V with image K/V
- **Maintain compatibility**: No changes to window operations or spatial relationships

### C. Per-block Prompts (VPT-deep)
- **Each wrapper has its own prompts**: Independent prompt banks per transformer block
- **No parameter sharing**: Allows for layer-specific adaptations
- **Default prompt count**: Start with 16 tokens, configurable

### D. Separate Weight Management
- **Base checkpoint**: Remains frozen and unchanged
- **VPT weights**: Stored in separate `.vpt.pt` files with metadata
- **Task-specific adaptation**: Easy swapping between different prompt banks

## 4. Implementation Steps

### Phase 1 – Wrapper Classes
1. Create `MultiScaleAttentionVPTWrapper` with KV prompt injection
2. Create `MultiScaleBlockVPTWrapper` that wraps complete blocks
3. Implement prompt storage and management in wrappers

### Phase 2 – HieraVPT Integration
1. Create `HieraVPT` class that instantiates wrapper blocks
2. Add VPT state management (`enable_vpt()`, `disable_vpt()`, `vpt_parameters()`)
3. Implement save/load utilities for VPT weights

### Phase 3 – Utilities and Testing
1. Add prompt initialization and management helpers
2. Comprehensive testing: shape invariance, gradient isolation, save/load
3. Integration testing with SAM2 pipeline

## 5. Configuration & Integration

### A. Configuration Options
```python
VPT_CONFIG = {
    'ENABLED': False,           # Default: VPT disabled
    'NUM_TOKENS': 16,          # Number of prompt tokens per block
    'WEIGHTS': None,           # Path to VPT weights file
    'INIT_SCALE': 1e-3,        # Initialization scale for prompts
}
```

### B. Model Builder Integration
- In model builder: after constructing Hiera, call `enable_vpt(p)` if enabled
- Load VPT weights if a path is set: `load_vpt_weights(path)`
- Optimizer: use only `encoder.vpt_parameters()`

## 6. Testing Strategy

### A. Unit Tests
- **Shapes**: Outputs identical when VPT disabled
- **Gradients**: Only VPT params require grads, base backbone frozen
- **Round-trip**: Save then load weights reproduces params
- **Toggle**: Enable/disable without breaking encoder

### B. Integration Tests
- **Video**: Prompts not stored in memory bank
- **SAM2 compatibility**: Test with full SAM2 pipeline
- **Performance**: Measure overhead with different prompt counts
- **Modularity**: Verify base backbone remains completely unchanged

## 7. Benefits
- **Strict modularity**: SAM2 backbone never changes, VPT layered on top
- **Easy swapping**: VPT weights in separate files, easy to swap per task
- **Clean architecture**: Wrapper pattern ensures clear separation of concerns
- **Frozen backbone**: Ensures stable, reusable base encoder
- **Efficient training**: Only ~65K parameters per task (vs full fine-tuning)
- **Backward compatibility**: Original Hiera behavior preserved when VPT disabled

## 8. Pitfalls to Avoid
- **Ensure prompt banks match `block.dim_out`** at construction
- **Always rebuild prompt params in `enable_vpt(p)`** so shapes match
- **Keep prompt weights in a separate `.vpt.pt` file**
- **Verify base backbone parameters remain frozen** during training
- **Handle window partitioning correctly** in KV augmentation
- **Maintain Q geometry**: Ensure queries always come from image grid

---

**This plan focuses on the wrapper-based approach that keeps the SAM2 backbone completely untouched while adding VPT functionality through thin wrapper classes.**

