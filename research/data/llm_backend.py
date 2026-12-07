"""Local LLM chat backends for data generation / paraphrasing (CPU).

* ``gguf:<repo>/<file>``  -> llama.cpp (llama-cpp-python), quantised GGUF weights
* ``<hf repo id>``        -> transformers (bf16 on CPU)
"""
from __future__ import annotations

import os
from typing import Sequence


class ChatLLM:
    def __init__(self, spec: str, n_ctx: int = 2048, seed: int = 0):
        self.spec = spec
        self.kind = "gguf" if spec.startswith("gguf:") else "hf"
        threads = int(os.environ.get("AITD_THREADS", "8"))
        if self.kind == "gguf":
            from huggingface_hub import hf_hub_download
            from llama_cpp import Llama

            repo, fname = spec[5:].rsplit("/", 1)
            path = hf_hub_download(repo, fname)
            self.llm = Llama(model_path=path, n_ctx=n_ctx, n_threads=threads, seed=seed, verbose=False)
            self.name = fname.replace(".gguf", "")
        else:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            torch.set_num_threads(threads)
            self.tok = AutoTokenizer.from_pretrained(spec)
            self.tok.padding_side = "left"
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(spec, torch_dtype=torch.bfloat16).eval()
            self.name = spec.split("/")[-1]

    def chat(self, batch: Sequence[list[dict]], temperature: float, max_new: int) -> list[str]:
        if self.kind == "gguf":
            outs = []
            for msgs in batch:
                r = self.llm.create_chat_completion(messages=msgs, temperature=temperature, top_p=0.95,
                                                    max_tokens=max_new, repeat_penalty=1.05)
                outs.append(r["choices"][0]["message"]["content"])
            return outs
        import torch

        prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch]
        enc = self.tok(prompts, return_tensors="pt", padding=True)
        with torch.no_grad():
            gen = self.model.generate(**enc, do_sample=True, temperature=temperature, top_p=0.95, max_new_tokens=max_new,
                                      repetition_penalty=1.05, pad_token_id=self.tok.pad_token_id)
        return self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
