"""Local-only RE inference, with the exact training architecture and text pair."""

from __future__ import annotations

import json
import math

from app.services.exceptions import ProductionExtractionError
from app.services.kie_semantic import build_re_semantic_text


class RelationRuntime:
    def __init__(self, directory, torch, batch_size=8):
        from torch import nn

        self.torch = torch
        self.batch_size = batch_size
        self.config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        self.architecture = self.config.get("architecture")
        self.threshold = float(self.config["threshold"])
        if not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ProductionExtractionError("Invalid RE decision threshold.")
        if self.architecture == "source_feature_mlp_64_16":
            self.keys = self.config["features"]
            mean, std = self.config["mean"], self.config["std"]
            self.model = nn.Sequential(
                nn.Linear(len(self.keys), 64),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(64, 16),
                nn.ReLU(),
                nn.Linear(16, 1),
            )
        elif self.architecture == "transformer_layout_re_v2":
            from transformers import AutoConfig, AutoModel, AutoTokenizer

            self.keys = self.config["geom_keys"]
            mean, std = self.config["geom_mean"], self.config["geom_std"]
            self.max_length = int(self.config["max_length"])
            if not 16 <= self.max_length <= 512:
                raise ProductionExtractionError("Unsupported RE context length.")
            encoder_config = AutoConfig.from_pretrained(
                directory / "encoder_config", local_files_only=True
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                directory / "tokenizer", local_files_only=True
            )

            class TransformerLayoutRE(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.encoder = AutoModel.from_config(encoder_config)
                    self.geom_proj = nn.Sequential(
                        nn.Linear(len(mean), 64),
                        nn.LayerNorm(64),
                        nn.GELU(),
                        nn.Dropout(0.15),
                    )
                    self.classifier = nn.Sequential(
                        nn.Dropout(0.15),
                        nn.Linear(encoder_config.hidden_size + 64, 128),
                        nn.GELU(),
                        nn.Dropout(0.15),
                        nn.Linear(128, 1),
                    )

                def forward(self, input_ids, attention_mask, geom):
                    output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                    mask = attention_mask.unsqueeze(-1).float()
                    pooled = (output.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
                    return self.classifier(torch.cat([pooled, self.geom_proj(geom)], -1)).squeeze(
                        -1
                    )

            self.model = TransformerLayoutRE()
        else:
            raise ProductionExtractionError(f"Unsupported RE architecture: {self.architecture!r}.")
        if (
            len(self.keys) != len(mean)
            or len(mean) != len(std)
            or len(set(self.keys)) != len(self.keys)
            or any(not math.isfinite(v) for v in mean)
            or any(not math.isfinite(v) or v <= 0 for v in std)
        ):
            raise ProductionExtractionError("Invalid RE feature scaler.")
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.std = torch.tensor(std, dtype=torch.float32)
        state = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        del state
        self.model.to("cpu").eval()

    def predict(self, record, relations, features):
        if not relations:
            return []
        torch = self.torch
        probabilities = []
        with torch.inference_mode():
            for start in range(0, len(relations), self.batch_size):
                chunk = relations[start : start + self.batch_size]
                feats = features[start : start + self.batch_size]
                geom = (
                    torch.tensor(
                        [[f.get(k, 0.0) for k in self.keys] for f in feats], dtype=torch.float32
                    )
                    - self.mean
                ) / self.std
                if self.architecture == "transformer_layout_re_v2":
                    pairs = [
                        build_re_semantic_text(record, r, f)
                        for r, f in zip(chunk, feats, strict=True)
                    ]
                    encoded = self.tokenizer(
                        [p[0] for p in pairs],
                        [p[1] for p in pairs],
                        truncation=True,
                        max_length=self.max_length,
                        padding=True,
                        return_tensors="pt",
                    )
                    logits = self.model(encoded["input_ids"], encoded["attention_mask"], geom)
                else:
                    logits = self.model(geom).squeeze(-1)
                probabilities.extend(logits.float().sigmoid().tolist())
        if len(probabilities) != len(relations) or any(not math.isfinite(p) for p in probabilities):
            raise ProductionExtractionError("RE returned invalid probabilities.")
        return probabilities

    def warmup(self):
        torch = self.torch
        with torch.inference_mode():
            geom = torch.zeros((1, len(self.keys)))
            if self.architecture == "transformer_layout_re_v2":
                x = self.tokenizer("field: warmup", "warmup", return_tensors="pt")
                self.model(x["input_ids"], x["attention_mask"], geom)
            else:
                self.model(geom)
