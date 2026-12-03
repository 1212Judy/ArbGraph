from __future__ import annotations

import os

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


class VLLMAdapter:
    def __init__(self, model_name_or_path: str, gpu_memory_utilization=0.72, max_model_len=16384):
        try:
            from transformers import AutoTokenizer
            from vllm import LLM
        except ImportError as exc:
            raise ImportError("Install vllm to use the vLLM backend.") from exc
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
        self.model = LLM(model=model_name_or_path, gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len)

    def _format(self, prompt: str) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def _stop_token_ids(self):
        values = [self.tokenizer.eos_token_id]
        eot_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if eot_id is not None and eot_id != self.tokenizer.unk_token_id:
            values.append(eot_id)
        return list(dict.fromkeys(value for value in values if value is not None))

    def generate(self, prompt: str, max_new_tokens=400, temperature=0.0) -> str:
        return self.generate_batch([prompt], max_new_tokens, temperature)[0]

    def generate_batch(self, prompts, max_new_tokens=400, temperature=0.0):
        from vllm import SamplingParams

        params = SamplingParams(max_tokens=max_new_tokens, temperature=temperature, stop_token_ids=self._stop_token_ids())
        outputs = self.model.generate([self._format(prompt) for prompt in prompts], params, use_tqdm=False)
        return [output.outputs[0].text for output in outputs]
