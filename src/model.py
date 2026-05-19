import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig


class MedicalQAPipeline:
    def __init__(self, variation: str, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        """Initializes Medical QA Pipelines"""
        self.variation = variation.upper()
        self.device = device
        self.model, self.tokenizer = self._load_model_variation()

    def _load_model_variation(self):
        """Loads the specific model and tokenizer for V1, V2, V3, or V4."""
        base_model_name = "gpt2"

        if self.variation == "V1":
            print(f"Loading V1: {base_model_name}")
            config = AutoConfig.from_pretrained(base_model_name)
            tokenizer = AutoTokenizer.from_pretrained(base_model_name)
            model = AutoModelForCausalLM.from_config(config)
        elif self.variation == "V2":
            print(f"Loading V2: {base_model_name}")
            tokenizer = AutoTokenizer.from_pretrained(base_model_name)
            model = AutoModelForCausalLM.from_pretrained(base_model_name)

        elif self.variation == "V3":
            v3_model_name = "microsoft/BioGPT"
            print(f"Loading V3: {v3_model_name}")
            try:
                tokenizer = AutoTokenizer.from_pretrained(v3_model_name, use_fast=False)
                model = AutoModelForCausalLM.from_pretrained(v3_model_name)
            except OSError:
                print("V3 model not found")
                return None, None

        elif self.variation == "V4":
            domain_model_name = "microsoft/biogpt"
            print(f"Loading V4: {domain_model_name}")
            tokenizer = AutoTokenizer.from_pretrained(domain_model_name)
            model = AutoModelForCausalLM.from_pretrained(domain_model_name)

        else:
            raise ValueError("Variation must be V1, V2, V3, or V4")

        if model:
            model.to(self.device)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
                model.config.pad_token_id = model.config.eos_token_id

        return model, tokenizer

    def generate_answer(self, prompt: str, max_new_tokens: int = 80) -> str:
        if not self.model:
            return "Model not loaded."

        max_input = 512 if "biogpt" in self.variation.lower() else 512

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input,
        ).to(self.device)

        try:
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        except IndexError:
            return "Generation failed: input too long."

        new_tokens = outputs[0][inputs.input_ids.shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

if __name__ == "__main__":
    for v in ["V1", "V2", "V3", "V4"]:
        p = MedicalQAPipeline(v)
        print(p.generate_answer("Question: What is a myocardial infarction? Answer:"))