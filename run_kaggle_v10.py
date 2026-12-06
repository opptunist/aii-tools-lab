"""Reproduce the v10 Kaggle CPU run on unsloth/Qwen3.5-0.8B-GGUF (Q5_K_M)."""

import json
import os
import time

from aii_tools_lab.harness import build_holdout_items, build_v3_items, run_eval

MODEL_REPO = "unsloth/Qwen3.5-0.8B-GGUF"
MODEL_FILE = "Qwen3.5-0.8B-Q5_K_M.gguf"


def main():
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama

    gguf = hf_hub_download(MODEL_REPO, MODEL_FILE)
    t0 = time.time()
    llm = Llama(model_path=gguf, n_ctx=4096, n_threads=4, verbose=False, n_gpu_layers=0, seed=13)
    load_sec = round(time.time() - t0, 2)

    items_v3, H = build_v3_items()
    items_ho = build_holdout_items(H)

    t_eval = time.time()
    sum_v3, rows_v3 = run_eval(llm, items_v3, "v3_items", seed_offset=0)
    sum_ho, rows_ho = run_eval(llm, items_ho, "holdout24", seed_offset=500)

    out = {
        "model": {"repo": MODEL_REPO, "file": MODEL_FILE},
        "load_sec": load_sec,
        "elapsed_sec": round(time.time() - t_eval, 1),
        "summary_v3_items": sum_v3,
        "summary_holdout": sum_ho,
        "raw_v3_items": rows_v3,
        "raw_holdout": rows_ho,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools10_report.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(json.dumps({"v3": sum_v3, "holdout": sum_ho}, indent=2))


if __name__ == "__main__":
    main()
