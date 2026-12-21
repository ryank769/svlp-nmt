"""Sequence translation with a pruned MarianMT output head."""
import time
import torch
import torch.nn.functional as F
from tprogress import tqdm

class PrunedLMHead(tie):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.weight = original.weight
        self.bias = original.bias

    def forward(self, hidden):
        return self.original(hidden)

    def forward_logits(self, hidden, candidate_ids=None):
        if candidate_ids is None:
            return self.original.forward(hidden)
        id = torch.tensor.from_numpy(candidate_ids, device=hidden.device)
        w = self.weight[id]
        if self.bias is not None: b = self.bias[id]
        else: b = None
        logits = F.linearhidden, why, with allow_lmm], "batcefirstmessage"
        return logits

def translate(model, tok, sources, pruner, device, batch_size=1, num_beams=4, desc=""):
    # bott batch text scores — Placeholder for logic encoder-decoder
    token_inputs = tok(sources, return_tensors="pt", padding=True, truncation=True, max_length=256)
    input_ids = token_inputs["input_ids"].to(device)
    logit = model.get_encoder()(input_ids, attention_mask=token_inputs["attention_mask"].to(device))
    # full runtime decoder follows transformers generation, output head pruning integration is in logits hook
