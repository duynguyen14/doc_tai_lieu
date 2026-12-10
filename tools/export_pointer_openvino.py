"""Export kie_pointer_v1 LayoutLMv3 backbone + SER head to lossless OpenVINO FP32 IR."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import openvino as ov
import torch
import torch.nn as nn
from transformers import LayoutLMv3Model
from transformers.models.layoutlmv3.modeling_layoutlmv3 import LayoutLMv3ClassificationHead


class _BackboneSerWrapper(nn.Module):
    def __init__(self, backbone: LayoutLMv3Model, ser_classifier: LayoutLMv3ClassificationHead) -> None:
        super().__init__()
        self.backbone = backbone
        self.ser_classifier = ser_classifier

    def forward(self, input_ids, attention_mask, bbox, pixel_values):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            bbox=bbox,
            pixel_values=pixel_values,
        )
        seq_len = input_ids.shape[1]
        seq_out = outputs.last_hidden_state[:, :seq_len, :]
        ser_logits = self.ser_classifier(seq_out)
        return ser_logits, seq_out


def export_pointer_openvino(model_dir: Path, output_xml: Path | None = None) -> Path:
    backbone_dir = model_dir / "backbone"
    heads_path = model_dir / "heads.pt"
    cfg_path = model_dir / "pointer_config.json"
    if not (backbone_dir.is_dir() and heads_path.is_file() and cfg_path.is_file()):
        raise FileNotFoundError(f"Missing kie_pointer artifacts under {model_dir}")

    xml_path = output_xml or (model_dir / "openvino_fp32" / "backbone_ser.xml")
    xml_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    backbone = LayoutLMv3Model.from_pretrained(str(backbone_dir), local_files_only=True)
    backbone.config.num_labels = len(cfg["bio_labels"])
    ser_cls = LayoutLMv3ClassificationHead(backbone.config, pool_feature=False)
    heads = torch.load(str(heads_path), map_location="cpu")
    ser_cls.load_state_dict(heads["ser_classifier"])
    backbone.eval()
    ser_cls.eval()

    wrapper = _BackboneSerWrapper(backbone, ser_cls).eval()
    dummy_ids = torch.ones((1, 64), dtype=torch.long)
    dummy_mask = torch.ones((1, 64), dtype=torch.long)
    dummy_bbox = torch.zeros((1, 64, 4), dtype=torch.long)
    dummy_pv = torch.zeros((1, 3, 224, 224), dtype=torch.float32)

    started = time.perf_counter()
    ov_model = ov.convert_model(
        wrapper,
        example_input=(dummy_ids, dummy_mask, dummy_bbox, dummy_pv),
        input=[
            ov.PartialShape([-1, -1]),
            ov.PartialShape([-1, -1]),
            ov.PartialShape([-1, -1, 4]),
            ov.PartialShape([-1, 3, 224, 224]),
        ],
    )
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=False)
    elapsed = time.perf_counter() - started
    size_mb = xml_path.with_suffix(".bin").stat().st_size / 1e6
    print(f"Exported {xml_path} ({size_mb:.1f} MB) in {elapsed:.2f}s")
    return xml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export kie_pointer backbone+SER to OpenVINO FP32 IR.")
    parser.add_argument("--model-dir", type=Path, default=Path("models/kie_pointer_v1"))
    parser.add_argument("--output-xml", type=Path, default=None)
    args = parser.parse_args()
    export_pointer_openvino(args.model_dir, args.output_xml)


if __name__ == "__main__":
    main()
