# AmpereXceed (`sm_80` + `sm_86`) Hardware Profiles

**AmpereXceed** targets **NVIDIA Ampere GA100 (`sm_80`)** — **NVIDIA A100 (40/80 GB PCIe & SXM4 NVLink)** and **Fully-Unlocked NVIDIA CMP 170HX (64/80 GB HBM2e, 70/108/120–128 SMs)** — plus **Consumer/Workstation Ampere (`sm_86`, RTX 30-Series / A40 / A6000)** on **Linux & Windows `x86_64`** with **CUDA 12.9 or CUDA 13.x**, running **`qwen4exp`-family MoE models** (**Qwen3.8-Flash-Next 125.7B** and **Qwen4-35B-A3B**) with first-class **FITQ-128** quantization and **Native MTP / DFlash2 / DMTP** speculative decoding.

> **Verification Status (`v0.3.0`)**: Physical `sm_80` (`1×` & `2× A100-SXM4-80GB NVLink 3.0`, CUDA 13.0), **2× RTX 3080 Ti (Pure-PCIe Auto-TP + DFlash2)**, and physical `sm_86` (`RTX 3060 12GB` Windows WDDM + 64 GB RAM, CUDA 13.5) sweeps are complete on the standardized [`sparkDash (EN)` + `sparkDash-KO`](../../benchmarks/prompts/README.md) suites (`Best-of-3 excl. warmup`, `invariance_mismatches = 0`, `gpu-kcheck 0 failure(s)`, `CTest 13/13 PASS`).

---

## Target Hardware Baseline Matrix

| SKU / Mode | Arch | SMs | VRAM | HBM / GDDR BW | Interconnect | TDP | Primary Hero Recipe (`FITQ-128` + Spec) |
|---|---|---:|---|---:|---|---:|---|
| **A100-40GB PCIe / SXM4** | `sm_80` | 108 | `40 GB` HBM2 | `1,555 GB/s` | Gen4 x16 / NVLink 3.0 | 250 / 400 W | `Qwen4-35B FITQ-5.1bpw` (`36.6 GB` total) + `DFlash2` / `DMTP` |
| **A100-80GB PCIe / SXM4** | `sm_80` | 108 | `80 GB` HBM2e | `1,935 / 2,039 GB/s` | Gen4 x16 / NVLink 3.0 | 300 / 400 W | `Flash-Next FITQ-4.2bpw` (1×) / `5.1bpw` (2× NVLink) + `B=16` `DFlash2`/`DMTP` |
| **CMP 170HX (SW Unlock 64GB)** | `sm_80` | 70 | `64 GB` HBM2e | `~1,493 GB/s` | Gen1/Gen3 x4 (No NVLink) | 250 W | `Flash-Next FITQ-3.4bpw` (`55.0 GB`) + `DMTP` (`1+0` Co-Located) |
| **CMP 170HX (VFI Full Unlock 64/80GB + PCIe Mod)** | `sm_80` | 108–128 | `64 / 80 GB` | `~1,493 / ~1,900 GB/s` | Cap-Mod Gen4 x16 (No NVLink) | 250 W | `Flash-Next FITQ-3.4..4.5bpw` + `DFlash2` / `DMTP` |
| **Consumer Offload: RTX 3060 12GB** | `sm_86` | 28 | `12 GB` GDDR6 | `360 GB/s` | PCIe Gen3/4 x16 | 170 W | `Qwen4-35B FITQ-4.2bpw` (`VR` offload + AVX2 CPU lane + `DFlash2` / `@embedded MTP`) |
| **Multi-GPU PCIe: 2× 12 GB (`RTX 3060 / 3080 Ti`)** | `sm_86` | 28 / 80 × 2 | `24 GB` agg. | `360 / 912 GB/s × 2` | Pure-PCIe (No NVLink) | 170–350 W × 2 | **`Qwen4-35B FITQ-3.4bpw`** *(Linux: `4.2bpw` tight)* + **Auto-TP (`TP-2`)** + **`qwen4-dflash2-b16`** |
| **Multi-GPU PCIe: 2× 24 GB (`RTX 3090 / A5000`)** | `sm_86` | 82 / 64 × 2 | `48 GB` agg. | `936 / 768 GB/s × 2` | Pure-PCIe / NVLink | 230–350 W × 2 | **`Qwen4-35B FITQ-5.1bpw` / `Q8_0`** + **Auto-TP (`TP-2`)** + **`qwen4-dflash2-b16` / `dmtp-b16`** |
| **Multi-GPU PCIe: 4× 24 GB / 2× 48 GB (`A6000 / A40`)** | `sm_86` | 84 × 2–4 | `96 GB` agg. | `696–768 GB/s × K` | Pure-PCIe / NVLink | 300 W × K | **`Flash-Next FITQ-4.2bpw` / `5.1bpw`** + **Auto-TP (`TP-4` / `TP-2`)** + **`flash-dflash2` / `dmtp-b16`** |

---

## Multi-GPU Optimal Recipes: Pure-PCIe Auto-TP + `DFlash2` / `DMTP`

### Why `TP+EP` + `DFlash2` Dramatically Outperforms `PP` on 2+ PCIe GPUs
1. **Tap-Layer Requirement**: `DFlash2` and `DMTP` require hidden-state taps from 5 layers (`L20/24/28/32/36` on Qwen4-35B; `L5/15/25/35/45` on Flash-Next) on a single rank.
   - Under **`PP` (Pipeline Parallel)** or **`Hybrid`**, layers are partitioned across cards, so `VX_DFLASH2_MODEL` cannot attach and falls back to the 1-layer Native MTP drafter (`@embedded` / `mtp.vxd`).
   - Under **`TP+EP`** (both NVLink and **Pure-PCIe Host-L3 AllReduce**), all ranks execute every layer together, keeping all 5 taps accessible on rank 0 and unlocking **`B=16` `DFlash2`/`DMTP`** automatically (`+47–80%` over `PP` + `@embedded MTP`, up to `2×+` on structured/code).
2. **Automatic Planner Promotion (`--stages auto`)**: When `VX_DFLASH2_MODEL` is set, the planner (`split_plan.cpp`) applies a `0.70×` effective latency preference to full-VRAM `TP+EP` over `PP`, automatically selecting Pure-PCIe `TP+EP` whenever every rank fits `100%` of its routed expert slice in VRAM (PLE remains in host RAM).
3. **Quantization Sizing Rule for `TP+EP` Full Residency**:
   - Because `TP+EP` requires `expert_vram == expert_total` on every rank, choose a FITQ tier whose core size + KV cache + drafter fits inside aggregate usable VRAM (note Windows WDDM reserves `~13.5%` per card via `VX_WDDM_CAP_FRAC=0.865`, leaving `~10.4 GB` usable per 12 GB card = `~20.8 GB` on `2× 12 GB`; Linux yields `~22.5 GB` usable on `2× 12 GB`):
     - **`2× 12 GB` (Windows WDDM / Linux)**: `qwen4-3.4bpw` (`17.16 GB` core) + `qwen4-dflash2-b16` (`~0.8 GB` saved by auto-skipping `@embedded` MTP) fits `100%` All-VRAM `TP-2` with comfortable KV cache. Add `VX_DFLASH2_Q4=2` to reclaim additional drafter VRAM for longer context or tight `4.2bpw` (`20.52 GB` core) on Linux.
     - **`2× 16 GB` / `2× 24 GB`**: `qwen4-4.5bpw` (`21.86 GB`) / `qwen4-5.1bpw` (`24.54 GB`) / `qwen4-q8` (`38.1 GB` on 48 GB) fit `100%` All-VRAM `TP-2` with either `qwen4-dflash2-b16` (`T=0.0`/C8) or `qwen4-dmtp-b16` (`T=0.7`/prose).
     - **`4× 16 GB` / `4× 24 GB` / `2× 48 GB`**: `flash-3.4bpw` (`55.0 GB` on 64 GB) or `flash-4.2bpw` (`67.6 GB` on 80–96 GB) fit All-VRAM `TP+EP` + `flash-dflash2` / `flash-dmtp-b16`.
4. **Optional Tuning Knobs for Multi-GPU PCIe**:
   - **Verify split before serving**: `VX_DFLASH2_MODEL=<dir> vx split <model.gguf> --stages auto` prints the exact chosen topology (`tp_ep` vs `pp`) and per-card VRAM breakdown (`vx plan <model.gguf> --notice` for the 3-tier memory ledger).
   - **Dedicated Aux GPU (`N+1` rigs)**: If you have an extra card beyond your `TP` pool (e.g., `2× 24 GB` + `1× 8–12 GB`), pin DFlash2/DMTP to it with `VX_DFLASH2_DEVICE=<aux_idx>` to eliminate co-location overhead.
   - **Narrow PCIe Risers (`x1`/`x4`)**: When `>= 2` wide (`x8`/`x16`) GPUs are present alongside a narrow riser card, `--stages auto` automatically excludes the bottleneck riser from `TP+EP`.
   - **PCIe AllReduce Wire Precision**: `VX_TP_HOST_FP16=0` (lossless FP32 default) is recommended; `VX_TP_HOST_FP16=2` (FP16 D2H / FP32 H2D) or `=1` (full FP16 wire) can be tested on PCIe Gen3 rigs for extra headroom.

---

## Verified Physical Measurements (`sparkDash EN + KO`, Best-of-3, `invariance=0`)

### 1. `1×` & `2× NVIDIA A100-SXM4-80GB` (`sm_80`, NVLink 3.0 `600 GB/s`, CUDA 13.0)
- **`Qwen4-35B-A3B` (`4.2bpw` / `5.1bpw`, `f16 KV`, All-HBM incl. `11.5 GB` PLE)**:
  - **Single-Request (`C1`, `B=16 + R=12`)**:
    - `2× NVLink`: EN Struct **`799.8`** (strict `--no-relax`, 4.2bpw) / KO Struct **`796.0`** (5.1bpw, strict `795.1`), EN Code **`788.2`** (5.1bpw), KO Code **`764.9`** (strict), EN Prose **`375.3`** (`T=0.7` `DMTP` **`370.8`**), KO Prose **`337.2`** (`T=0.7` `260.8`), Free JSON **`520.0 / 576.0`**, Grammar JSON **`379.2 / 356.1 tok/s`**.
    - `1× A100 80GB`: EN Struct **`697.1`** (strict 4.2) / `653.6` (strict 5.1), EN Code **`710.2`**, KO Struct **`667.1`**, EN/KO Prose **`312.2 / 282.4`**, Free JSON **`451.9 / 478.0`**, Grammar JSON **`347.7 / 335.3 tok/s`**.
  - **Multi-Request (`C8`, Batched `DFlash2`)**: `2× NVLink` **`1,314 / 1,275 tok/s`** overlap (`1,194 / 1,156` steady, `149.2 tok/s/user`); `1× A100` **`946.9 / 913.2 tok/s`**.
  - **Pure Prefill (`vx-prefill`, `f16 KV`, `22/22` `0 fail`)**:
    - `2× NVLink`: `4K` **`18,237 / 17,667`**, `16K` **`18,952 / 18,512`** (`pf_far`; std `16,470 / 15,833`), `32K` **`18,809 / 18,429 tok/s`** (`pf_far`; std `15,893 / 14,981`).
    - `1× A100`: `4K` **`13,247 / 12,776`**, `16K` **`14,028 / 13,897`**, `32K` **`14,176 / 13,999 tok/s`** (`pf_far`).
- **`Qwen3.8-Flash-Next 125.7B` (`4.2bpw` KL `0.0074` / `5.1bpw` KL `0.0029`, `126/126` JSON `invariance=0`)**:
  - **Single-Request (`C1`, `B=16 + R=12`)**:
    - `2× NVLink`: KO Struct **`552.5 / 547.0`**, EN Struct **`522.1 / 530.1`**, EN Code **`504.2 / 522.1`**, KO Code **`474.9 / 521.5`**, EN Prose **`297.5 / 266.5`**, KO Prose **`232.0 / 223.5`**, EN Free JSON (`DMTP`) **`449.4 / 437.2`**, KO Grammar JSON **`368.4 / 330.0 tok/s`**.
    - `1× A100 80GB`: KO Struct **`453.7 / 378.2`**, EN Struct **`429.1 / 352.7`**, EN Code **`417.7 / 362.8`**, EN/KO Prose **`233.4 / 186.0 tok/s`** (4.2bpw).
  - **Multi-Request (`C8`, Batched `DFlash2`)**: `2× NVLink` **`819.6 / 782.8 tok/s`** (`740.5 / 705.4` steady); `1× A100` **`531.0 tok/s`** (4.2bpw).
  - **Pure Prefill (`vx-prefill`, `f16 KV`)**: `2× NVLink` `4K` **`10,421 / 10,015`**, `16K` **`11,888 / 11,510`** (`pf_far`; std `9,749 / 9,353`), `32K` **`11,811 / 11,432 tok/s`** (`pf_far`; std `9,407 / 9,008`).

### 2. `1× NVIDIA RTX 3060 12GB` (`sm_86`, Windows WDDM, PCIe 3.0 x16 + Threadripper 2970WX 64 GB RAM, CUDA 13.5)
- **Correctness Gates**: `vx.exe gpu-kcheck --synthetic` **`0 failure(s)`**, host `CTest` **`13/13 PASS`** (incl. `FITQ-CPU` AVX2 parity `rel < 3e-6` & `T=1 vs T=3` bit-invariance `inv=0` for all 6 `FITQ` types), `EXIT_CODE=0` across all Windows runs.
- **`Qwen4-35B-A3B` `FITQ-4.2bpw` (`32.03 GB` model, `f16 KV`, 100% OOB default)**:
  - **`DFlash2` (`q4_dflash2_b16`, auto `chain7c0.4`, `R=8`)**: EN/KO Struct **`252.2 / 242.8`** (strict `245.6 / 241.0`), Code **`171.5 / 165.6`** (strict `131.4 / 164.8`), Prose **`90.9 / 89.5`** (strict `83.9 / 76.8`), Free JSON **`126.4 / 149.4`**, Guided JSON **`131.1 / 115.7 tok/s`**, `T=0.7` Struct **`208.5 / 208.5 tok/s`**.
  - **`@embedded MTP` (no external drafter)**: EN/KO Struct **`143.5 / 146.5`** (strict `148.0 / 144.9`), Code **`113.5 / 126.5`**, Prose **`102.4 / 100.5 tok/s`** (strict `95.3 / 92.0`), Multi-Request `C2` **`219.1`** Struct / **`164.3 tok/s`** Code.
  - **Pure Prefill (`vx-prefill`, `f16 KV`)**: `4K` **`1,520.1 tok/s`** (`2.71 s`), `16K` **`1,469.8 tok/s`** (`pf_hi`, `11.16 s`) → **`1,639.5 tok/s`** (`pf_hi,pf_far`, `10.01 s`, `H2D 13.11 GB/s`, `GPU waited 0.000 s`, `0 fail`).
- **Additional Verified Tiers (`@embedded MTP` OOB)**: `FITQ-2.2bpw` (`188.1 / 187.1` Struct, `159.1 / 167.3` Code, `100.8 / 106.1` Prose, `TTFT 170 ms`) and `FITQ-5.1bpw` (`138.4 / 137.1` Struct, `98.0 / 102.3` Code, `85.5 / 74.4` Prose).
