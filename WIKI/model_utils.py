"""
Unified model wrappers for non-SentenceTransformer embedding models.

Provides GritLMWrapper and PromptrieverWrapper with a SentenceTransformer-compatible
interface (.encode(), .similarity()) so they integrate seamlessly into the benchmark pipeline.

Requirements:
  - GritLM-7B:      pip install transformers  (no gritlm package needed)
  - Promptriever:   pip install peft transformers
"""

import os
import torch
import numpy as np
from tqdm import tqdm


class GritLMWrapper:
    """
    Wrapper for GritLM-7B implemented directly with transformers (no gritlm package).

    Loads the model as a standard MistralModel and achieves bidirectional attention
    via a 4D attention mask, avoiding all compatibility issues between the gritlm
    package's custom model code and transformers v5.x.

    - Bidirectional attention via 4D non-causal mask
    - Mean pooling (instruction tokens excluded)
    - L2-normalized embeddings
    """

    QUERY_INSTRUCTION = (
        "<|user|>\n"
        "Given a web search query, retrieve relevant passages that answer the query.\n"
        "<|embed|>\n"
    )

    def __init__(self, model_name_or_path, **kwargs):
        from transformers import AutoTokenizer, AutoModel

        self.model = AutoModel.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=False,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            padding_side="right",
            trust_remote_code=False,
        )
        if not self.tokenizer.pad_token and self.tokenizer.eos_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

        self._inst_token_len = None

    def _get_instruction_token_length(self, instruction):
        if instruction and self._inst_token_len is None:
            self._inst_token_len = len(
                self.tokenizer(instruction, add_special_tokens=False)["input_ids"]
            )
        return self._inst_token_len if instruction else 0

    @staticmethod
    def _build_bidirectional_mask(attention_mask_2d, dtype):
        """Build a 4D non-causal attention mask from a 2D padding mask."""
        mask_4d = attention_mask_2d[:, None, None, :].to(dtype=dtype)
        mask_4d = (1.0 - mask_4d) * torch.finfo(dtype).min
        return mask_4d

    @torch.no_grad()
    def encode(
        self,
        sentences,
        batch_size=8,
        show_progress_bar=True,
        convert_to_tensor=False,
        prompt_name=None,
        normalize_embeddings=False,
        **kwargs,
    ):
        instruction = self.QUERY_INSTRUCTION if prompt_name == "query" else ""
        inst_len = self._get_instruction_token_length(instruction)

        all_embeddings = []
        iterator = range(0, len(sentences), batch_size)
        if show_progress_bar:
            iterator = tqdm(iterator, desc="Encoding")

        for start_idx in iterator:
            batch = [
                instruction + s
                for s in sentences[start_idx : start_idx + batch_size]
            ]

            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=2048,
            ).to(self.device)

            mask_4d = self._build_bidirectional_mask(
                inputs["attention_mask"], self.model.dtype
            )

            outputs = self.model(
                input_ids=inputs["input_ids"], attention_mask=mask_4d
            )
            hidden = outputs[0]

            pool_mask = inputs["attention_mask"].clone()
            if inst_len > 0:
                pool_mask[:, :inst_len] = 0

            pool_mask_f = pool_mask.unsqueeze(-1).to(hidden.dtype)
            embeddings = (hidden * pool_mask_f).sum(dim=1) / pool_mask_f.sum(dim=1)
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=-1)

            if convert_to_tensor:
                all_embeddings.append(embeddings)
            else:
                all_embeddings.append(embeddings.cpu().float().numpy())

        if convert_to_tensor:
            return torch.cat(all_embeddings, dim=0)
        return np.concatenate(all_embeddings, axis=0)

    @staticmethod
    def similarity(queries, corpus):
        if queries.dtype != corpus.dtype:
            queries = queries.to(corpus.dtype)
        q_norm = torch.nn.functional.normalize(queries, p=2, dim=-1)
        c_norm = torch.nn.functional.normalize(corpus, p=2, dim=-1)
        return torch.mm(q_norm, c_norm.T)


class PromptrieverWrapper:
    """
    Wrapper for Promptriever models (https://github.com/orionw/promptriever).
    Uses PEFT/LoRA on Llama-3.1-8B-Instruct, EOS-token pooling, L2-normalized.

    Prefixes follow the official format (double space after prefix):
      - query:  "query:  {text}"
      - passage: "passage:  {text}"
    """

    def __init__(self, model_name_or_path, **kwargs):
        from transformers import AutoTokenizer, AutoModel
        from peft import PeftModel, PeftConfig

        peft_config = PeftConfig.from_pretrained(model_name_or_path)
        base_model_name = peft_config.base_model_name_or_path

        # If the adapter was loaded from a local directory, check whether the
        # base model also lives next to it (same models/ folder).
        # Validate completeness by requiring config.json to exist.
        if os.path.isdir(model_name_or_path):
            parent_dir = os.path.dirname(os.path.abspath(model_name_or_path))
            base_short = base_model_name.split("/")[-1]
            local_base = os.path.join(parent_dir, base_short)
            if os.path.isdir(local_base) and os.path.isfile(
                os.path.join(local_base, "config.json")
            ):
                print(f"Using local base model: {local_base}")
                base_model_name = local_base
            elif os.path.isdir(local_base):
                print(
                    f"Warning: {local_base} exists but is incomplete "
                    f"(no config.json). Falling back to: {base_model_name}"
                )

        base_model = AutoModel.from_pretrained(
            base_model_name, torch_dtype=torch.bfloat16
        )
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "right"

        model = PeftModel.from_pretrained(base_model, model_name_or_path)
        self.model = model.merge_and_unload()

        self.model.config.max_length = 512
        self.tokenizer.model_max_length = 512

        self.model.eval()
        if torch.cuda.is_available():
            self.model = self.model.cuda()

        self.device = next(self.model.parameters()).device

    def _create_batch_dict(self, input_texts):
        max_length = self.model.config.max_length
        batch_dict = self.tokenizer(
            input_texts,
            max_length=max_length - 1,
            return_token_type_ids=False,
            return_attention_mask=False,
            padding=False,
            truncation=True,
        )
        batch_dict["input_ids"] = [
            ids + [self.tokenizer.eos_token_id] for ids in batch_dict["input_ids"]
        ]
        return self.tokenizer.pad(
            batch_dict,
            padding=True,
            pad_to_multiple_of=8,
            return_attention_mask=True,
            return_tensors="pt",
        )

    def encode(
        self,
        sentences,
        batch_size=4,
        show_progress_bar=True,
        convert_to_tensor=False,
        prompt_name=None,
        normalize_embeddings=False,
        **kwargs,
    ):
        import torch.nn.functional as F

        if prompt_name == "query":
            prefixed = [f"query:  {s}" for s in sentences]
        else:
            prefixed = [f"passage:  {s}" for s in sentences]

        all_embeddings = []
        iterator = range(0, len(prefixed), batch_size)
        if show_progress_bar:
            iterator = tqdm(iterator, desc="Encoding")

        for i in iterator:
            batch_texts = prefixed[i : i + batch_size]
            batch_dict = self._create_batch_dict(batch_texts)
            batch_dict = {k: v.to(self.device) for k, v in batch_dict.items()}

            with torch.cuda.amp.autocast():
                with torch.no_grad():
                    outputs = self.model(**batch_dict)
                    last_hidden_state = outputs.last_hidden_state
                    seq_lengths = batch_dict["attention_mask"].sum(dim=1) - 1
                    bs = last_hidden_state.shape[0]
                    reps = last_hidden_state[
                        torch.arange(bs, device=last_hidden_state.device),
                        seq_lengths,
                    ]
                    embs = F.normalize(reps, p=2, dim=-1)

                    if convert_to_tensor:
                        all_embeddings.append(embs)
                    else:
                        all_embeddings.append(embs.cpu().float().numpy())

        if convert_to_tensor:
            return torch.cat(all_embeddings, dim=0)
        return np.concatenate(all_embeddings, axis=0)

    @staticmethod
    def similarity(queries, corpus):
        if queries.dtype != corpus.dtype:
            queries = queries.to(corpus.dtype)
        q_norm = torch.nn.functional.normalize(queries.float(), p=2, dim=-1)
        c_norm = torch.nn.functional.normalize(corpus.float(), p=2, dim=-1)
        return torch.mm(q_norm, c_norm.T)
