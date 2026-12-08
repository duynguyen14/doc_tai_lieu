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


def discover_identity_records(record, resolution, model, max_candidates):
    """Semantic fallback for non-table records with passport/birth evidence.

    Proposals remain private until one distinct full-name interpretation is
    supported. Multiple accepted names remain unresolved, regardless of scores.
    Bare names are never used to manufacture applicants.
    """
    if resolution.people or model.architecture != "transformer_layout_re_v2":
        return []
    from collections import defaultdict

    from app.services.kie_features import relation_features
    from app.services.kie_identity import identity_key, literal
    from app.services.kie_role import distinct_name_cluster_count

    entities = record["annotation"]["entities"]
    names = [
        e
        for e in entities
        if e["labels"] == ["FULL_NAME"] and e["entity_id"] not in resolution.suppressed
    ]
    groups = defaultdict(list)
    for e in entities:
        if e["labels"] == ["PASSPORT_NUMBER"]:
            groups[identity_key(literal(e))].append(e)
    if not groups:
        for e in entities:
            if e["labels"] == ["DATE_OF_BIRTH"]:
                groups[identity_key(literal(e))].append(e)
    hypotheses = [
        {
            "subject_id": f"hypothesis_{i}",
            "kind": "APPLICANT",
            "anchor_entity_ids": [e["entity_id"] for e in es],
        }
        for i, es in enumerate(groups.values(), 1)
    ]
    original_subjects = record["annotation"]["subjects"]
    record["annotation"]["subjects"] = [*original_subjects, *hypotheses]
    relations = []
    features = []
    try:
        for subject in hypotheses:
            for name in names:
                if len(relations) >= max_candidates:
                    raise ProductionExtractionError("Too many semantic identity candidates.")
                rel = {
                    "subject_id": subject["subject_id"],
                    "entity_id": name["entity_id"],
                    "field_key": "applicant.full_name",
                }
                relations.append(rel)
                features.append(relation_features(record, rel))
        scores = model.predict(record, relations, features)
    finally:
        record["annotation"]["subjects"] = original_subjects
    by_id = {e["entity_id"]: e for e in entities}
    accepted = defaultdict(list)
    for rel, score in zip(relations, scores, strict=True):
        rel.update(score=score, decision="LINK" if score >= model.threshold else "NO_LINK")
        if rel["decision"] == "LINK":
            accepted[rel["subject_id"]].append(rel["entity_id"])
    for hypothesis in hypotheses:
        ids = accepted[hypothesis["subject_id"]]
        if distinct_name_cluster_count([literal(by_id[eid]) for eid in ids]) != 1:
            resolution.unresolved.append(
                {
                    "reason": "SEMANTIC_IDENTITY_AMBIGUOUS_OR_UNSUPPORTED",
                    "anchor_entity_ids": hypothesis["anchor_entity_ids"],
                    "name_entity_ids": ids,
                }
            )
            continue
        sid = f"person_{len(resolution.people) + 1}"
        anchor_ids = [*ids, *hypothesis["anchor_entity_ids"]]
        resolution.people.append(
            {
                "subject_id": sid,
                "kind": "APPLICANT",
                "identity_status": "MODEL_SUPPORTED",
                "anchor_entity_ids": anchor_ids,
                "identity_evidence": [{"method": "IDENTITY_PAIR_RE_V2"}],
            }
        )
        for eid in anchor_ids:
            resolution.owners.setdefault(eid, set()).add(sid)
    # An identical name source cannot simultaneously resolve different people.
    conflicted = {
        sid for eid, owners in resolution.owners.items() if len(owners) > 1 for sid in owners
    }
    if conflicted:
        resolution.people[:] = [p for p in resolution.people if p["subject_id"] not in conflicted]
        for owners in resolution.owners.values():
            owners.difference_update(conflicted)
        resolution.unresolved.append(
            {"reason": "COMPETING_SEMANTIC_IDENTITY_PROPOSALS", "subject_ids": sorted(conflicted)}
        )
    resolution.unresolved[:] = [
        item
        for item in resolution.unresolved
        if not (
            item.get("reason") in {"NO_UNIQUE_IDENTITY_EVIDENCE", "NO_SUPPORTED_PERSON_RECORD"}
            and len(resolution.owners.get(item.get("entity_id"), set())) == 1
        )
    ]
    return relations
