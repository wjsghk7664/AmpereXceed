# Companion Models, Drafters & 3-Tier Memory Regimes

CUDAXceed natively runs **`qwen4exp`-family MoE GGUF v2/v3** models (other GGUF architectures are rejected with an explicit error) across all 38 supported weight formats (`1.5–16 bpw`), including calibration-free GGUF-native **FITQ-128** (`FITQ_T2..T5`), custom non-linear **NL3 / NL4**, and standard `llama.cpp` GGUF formats (`IQ3_*`, `IQ4_XS`/`IQ4_NL`, `Q4_K..Q8_0`, `BF16`/`F16`):

- **Qwen3.8-Flash-Next (120B MoE)**: `48` layers, `H = 2560`, `512` routed / `10` active + `1` shared expert, `d.ff = 640`, `248,320` vocab, external `mtp.vxd` (`1.89 GB`) and optional `DFlash2` / `DMTP` drafters (`1.20 GB`).
- **Qwen4-35B-A3B (35B MoE)**: `40` layers, `H = 2048`, `256` routed / `8` active + `1` shared expert, `d.ff = 512`, `248,320` vocab, `@embedded` or external `mtp.vxd` / `.gguf` drafter, optional `DMTP-v3` (`L20/24/28/32/36` `attn_mix` taps, `770 MB`), and prompt-aware `--lang-guard off|auto|force`.

---

## 1. Qwen3.8-Flash-Next Catalog (`Hugging Face: karwin7664`)

### A. Calibration-Free GGUF-Native FITQ-128 Ladder (`2.2 → 5.1 bpw`, Zero Imatrix)
All 7 tiers retain dense projections (`2.8B`) in `Q8_0` and routers in `BF16`, encode MoE routed experts in `FITQ_T2..FITQ_T5` (`58..63`), bundle universal `mtp.vxd` (`1.89 GB`), and pair with the shared `28.80 GB` RAM-resident `IQ4_NL` PLE shard.

| Hugging Face Repository (`karwin7664`) | Core Size (`bpw`) | MoE Recipe (`SQNR`) | `KL_mean` vs `Q8_0` (`95%` Cluster CI) | Recommended VRAM Tier |
|---|---:|---|---:|---|
| [VX-P6-Uncensored-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.2bpw) | `37.43 GB` (`2.38`) | `FITQ_T2` (`10.48 dB`) | `0.06735` `[0.0505, 0.0881]` | `48 GB` (or `40 GB` tight / offload) |
| [VX-P6-Uncensored-FITQ-2.8bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.8bpw) | `47.50 GB` (`3.02`) | `FITQ_T2P5 / T3` (`13.1/15.9 dB`) | `0.03017` `[0.0239, 0.0370]` | `64 GB` (`1× 64 GB`, `4× 16 GB`, `2× 32 GB`) |
| **[VX-P6-Uncensored-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw)** | `55.04 GB` (`3.50`) | `FITQ_T3 / T3P5` (`15.9/19.2 dB`) | **`0.01506` `[0.0112, 0.0196]`** | **`64 GB` Quality Flagship (`1× 64 GB CMP 170HX` / `4× 16 GB`)** |
| [VX-P6-Uncensored-FITQ-3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.7bpw) | `60.08 GB` (`3.82`) | `FITQ_T3P5` (`19.18 dB`) | `0.00962` `[0.0074, 0.0121]` | `64–80 GB` |
| [VX-P6-Uncensored-FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.2bpw) | `67.63 GB` (`4.30`) | `FITQ_T4` (`22.24 dB`) | `0.00742` `[0.0054, 0.0097]` | `80 GB` (`1× A100-80GB` / `80 GB CMP 170HX`) |
| [VX-P6-Uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.5bpw) | `72.66 GB` (`4.62`) | `FITQ_T4 / T5` (`22.2/28.0 dB`) | `0.00558` `[0.0040, 0.0073]` | `80–96 GB` (`1× A100-80GB`) |
| [VX-P6-Uncensored-FITQ-5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-5.1bpw) | `82.73 GB` (`5.26`) | `FITQ_T5` (`27.95 dB`) | `0.00290` `[0.0021, 0.0038]` | `96–128 GB` (`2× 64 GB` / `6× 16 GB`) |

### B. Standard & Non-Linear (`NL3` / `NL4`) Catalog
- `NL3-XXS` (`46.5 GB`), `NL3-CNY256` (`55.5 GB`), `T4-IQ4XS-IQ4NL` (`70.6 GB`), `NL4` (`71.3 GB`), `T5-Q5K-Q51` (`90.8 GB`), `T6-Q6K-Q80` (`114.2 GB`), `Q8_0` (`133.7 GB`), and full `BF16`/`F16` (`251.5 GB`).

---

## 2. Qwen4-35B-A3B FITQ-128 Ladder (`2.2 → 5.1 bpw`) & Drafters

| Tier Name | Core Size (`+ 11.52 GB` RAM PLE) | MoE Recipe | `KL_mean` vs `KO-Q8_0` (`95%` Cluster CI) | Recommended VRAM Tier |
|---|---:|---|---:|---|
| **`FITQ-2.2bpw`** | `12.46 GB` | `FITQ_T2` | `0.51530` `[0.4609, 0.5677]` | `1× 16 GB` All-VRAM (or `12 GB` `VR` offload) |
| **`FITQ-2.8bpw`** | `15.15 GB` | `FITQ_T2P5 / T3` | `0.28141` `[0.2438, 0.3269]` | `1× 24–32 GB` / `2× 16 GB` |
| **`FITQ-3.4bpw`** | `17.16 GB` | `FITQ_T3 / T3P5` | `0.17944` `[0.1566, 0.2062]` | `1× 24–32 GB` / `1× 40 GB` |
| **`FITQ-3.7bpw`** | `18.50 GB` | `FITQ_T3P5` | `0.12514` `[0.1105, 0.1400]` | `1× 24–40 GB` |
| **`FITQ-4.2bpw`** | `20.52 GB` | `FITQ_T4` | `0.08303` `[0.0680, 0.0997]` | `1× 32–40 GB` |
| **`FITQ-4.5bpw`** | `21.86 GB` | `FITQ_T4 / T5` | **`0.07574` `[0.0626, 0.0899]`** | **`1× 32–40 GB` / `4× 16 GB` Flagship** |
| **`FITQ-5.1bpw`** | `24.54 GB` | `FITQ_T5` | `0.04593` `[0.0365, 0.0568]` | `1× 40 GB` (`A100-40GB`) / `1× 64–80 GB` |

- Community third-party `Qwen4-35B-A3B` GGUFs (e.g., `IQ4_XS`..`Q8_0` + `mtp-Qwen4-35B-A3B-Q8_0.gguf`) and `@embedded` MTP drafters are supported natively.
- Drafter lookup order: `--drafter <file.vxd|file.gguf|@embedded>` → `VX_DRAFTER` → `@embedded` → adjacent `mtp.vxd` / `qwen38fn_mtp.vxd`.

---

## 3. 3-Tier Memory Regimes & Bundled Assets
- **`V` (All-VRAM)**: Aggregate VRAM fits all routed experts + dense layers + KV cache (`0` misses).
- **`VR` (VRAM + Pinned Host RAM)**: GPU(s) paired with pinned NUMA host RAM.
- **`VRS` (VRAM + RAM + NVMe/SATA SSD)**: Low-RAM setups streaming cold experts from SSD.
- **Bundled Assets**: `assets/qwen38fn_popularity.txt`, `assets/qwen4_popularity.txt`, `assets/qwen38fn_vocab64k_ids.txt`, `assets/qwen38fn_enko_vocab128k_ids.txt`, `assets/qwen4_ko_vocab64k_ids.txt`, and `assets/qwen4_enko_vocab128k_ids.txt` are installed under `share/cudaxceed/assets/` (or `share/<brand>/assets/` for forks).
