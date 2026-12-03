from __future__ import annotations

from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class HFAdapter:
    def __init__(self, model_name_or_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype="auto",
            device_map="auto",
        ).eval()

    @staticmethod
    def _conversation(prompt: str):
        return [{"role": "user", "content": prompt}]

    def _tokenize(self, prompts: List[str], padding: bool = False):
        """Apply the checkpoint's chat template exactly once."""
        if getattr(self.tokenizer, "chat_template", None):
            conversations = [self._conversation(prompt) for prompt in prompts]
            value = conversations if len(conversations) > 1 else conversations[0]
            return self.tokenizer.apply_chat_template(
                value,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                padding=padding,
            )
        value = prompts if len(prompts) > 1 else prompts[0]
        return self.tokenizer(value, return_tensors="pt", padding=padding)

    def _stop_token_ids(self):
        values = []
        configured = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(configured, (list, tuple, set)):
            values.extend(configured)
        else:
            values.append(configured)
        values.append(self.tokenizer.eos_token_id)
        eot_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if eot_id is not None and eot_id != self.tokenizer.unk_token_id:
            values.append(eot_id)
        unique = []
        for value in values:
            if value is not None and int(value) not in unique:
                unique.append(int(value))
        return unique or self.tokenizer.eos_token_id

    def _options(self, max_new_tokens: int, temperature: float):
        options = {
            "max_new_tokens": max_new_tokens,
            "use_cache": True,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self._stop_token_ids(),
            "do_sample": temperature > 0,
        }
        if temperature > 0:
            options["temperature"] = temperature
        return options

    def generate(self, prompt: str, max_new_tokens: int = 400, temperature: float = 0.0) -> str:
        inputs = self._tokenize([prompt]).to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **self._options(max_new_tokens, temperature))
        generated = outputs[0, inputs["input_ids"].shape[-1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True)

    def generate_batch(self, prompts: List[str], max_new_tokens: int = 400, temperature: float = 0.0) -> List[str]:
        if not prompts:
            return []
        old_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        try:
            inputs = self._tokenize(prompts, padding=True).to(self.model.device)
        finally:
            self.tokenizer.padding_side = old_padding_side
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **self._options(max_new_tokens, temperature))
        generated = outputs[:, inputs["input_ids"].shape[-1] :]
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)
