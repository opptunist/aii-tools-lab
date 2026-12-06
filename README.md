# aii-tools-lab

**Two-Stage Tool Router, Isolated Single-Tool Slot Cards, and Span-Grounding Verification for Sub-1B Local Models (`32.5% -> 100.0%` on CPU).**

By [Aswin V (@opptunist)](https://github.com/opptunist) · Apache-2.0 License · Zero required dependencies (`dependencies = []`)

---

## Why This Exists

Monolithic prompts that stuff `7` tool schemas and `20+` cross-tool examples into a single context degrade small local models (`32.5%` single-shot on `Qwen2.5-0.5B` with `24` schema/execution errors). Even with valid JSON schemas, small models hallucinate few-shot dates, invent moduli, compute wrong deltas, or misroute homonyms (`"9 stone 5 pounds"` -> `finance`).

`aii-tools-lab` demonstrates three reproducible fixes across `v3 -> v10` on **Kaggle CPU** (`4` threads, no GPU):

1. **Decouple Stage-1 routing from Stage-2 slot filling:** Route to one tool first (`1`-line descriptions, no inline routing shots that bleed tokens), then fill an isolated single-tool card.
2. **Design LLM-ergonomic tool contracts:** Explicit `old_value`/`new_value` on `percent_change`, `op="as_double"` separate from `sum_repeat(count)`, and clear unit-constant exclusions.
3. **Verify argument provenance (`grounding_check`):** Reject ungrounded numbers, hallucinated ISO dates, missing moduli, and non-math words in `calc` before execution, driving deterministic `WRONG_TOOL` re-routing and blind repair.

---

## Measured Kaggle CPU Ablation (`v3 -> v10`)

| Version | Model & Architecture | `40`-Item Single | Final (`40` Items) | Unseen Holdout | Final Errors |
|---|---|---:|---:|---:|---:|
| `v3` | `Qwen2.5-0.5B` monolithic + oracle retry | `32.5%` (`13/40`) | `35.0%` (`14/40`) | — | `24` |
| `v4` | `Qwen2.5-0.5B` typed monolithic + JSON mode + blind repair | `32.5%` (`13/40`) | `42.5%` (`17/40`) | `50.0%` (`8/16`) | `9` |
| `v5` | `Qwen2.5-0.5B` 2-stage router + isolated card | `60.0%` (`24/40`) | `65.0%` (`26/40`) | `62.5%` (`10/16`) | `6` |
| `v6` | `Qwen3.5-0.8B-Q5_K_M` 2-stage router + isolated card | `82.5%` (`33/40`) | `85.0%` (`34/40`) | `87.5%` (`14/16`) | `0` |
| `v7` | `Qwen3.5-0.8B` + inline router shots *(negative ablation)* | `80.0%` (`32/40`) | `80.0%` (`32/40`) | `70.8%` (`17/24`) | `2` |
| `v8` | `Qwen3.5-0.8B` + clean router + span gate | `97.5%` (`39/40`) | `97.5%` (`39/40`) | `91.7%` (`22/24`) | `2` |
| `v9` | `Qwen3.5-0.8B` + `as_double` + `finance` gate | `100.0%` (`40/40`) | `100.0%` (`40/40`) | `95.8%` (`23/24`) | `1` |
| **`v10`** | **`Qwen3.5-0.8B-Q5_K_M` + full gate (incl. `calc` gate)** | **`100.0%` (`40/40`)** | **`100.0%` (`40/40`)** | **`100.0%` (`24/24`)** | **`0`** |

- **`v10` wall-clock:** `0.89s` model load, `738.6s` across `64` items on Kaggle CPU (`mean_attempts = 1.00` on `v3`, `1.08` on holdout).
- Full measured summary JSON: [`reports/v3_to_v10_summary.json`](reports/v3_to_v10_summary.json).

---

## Run Locally

```bash
# Offline unit, grounding-gate, and 3-attempt blind-repair tests (no model download needed)
python -m unittest discover -s tests -v

# Full Kaggle/CPU GGUF reproduction (optional llama-cpp-python + huggingface_hub)
pip install -e ".[local-llm]"
python run_kaggle_v10.py
```
