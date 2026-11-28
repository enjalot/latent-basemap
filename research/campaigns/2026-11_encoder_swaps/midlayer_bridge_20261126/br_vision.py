"""Vision backbones: per-layer pooled states (B2 / B3a). Keys are "<layer>/<pooling>".

DINOv2-base: l in {3, 6, 9}: hidden_states[l] (pre final layernorm) CLS and patch mean;
             12: last_hidden_state (after layernorm) CLS and patch mean.
SigLIP 2:    l in {7, 13, 19, 24}: hidden_states[l] patch mean; 27: last_hidden_state (post
             layernorm) patch mean = input of the attention-pool head; final: pooler_output
             (= get_image_features, 1152-d).
CLIP B/32:   l in {3, 6, 9}: hidden_states[l] CLS; 12: pooler_output (post layernorm CLS,
             768-d); final: visual_projection(pooler_output) (512-d) = get_image_features.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from experiments.midlayer_bridge_20261126 import br_models as M


class VisionExtractor:
    def __init__(self, key: str, spec: dict, settings: dict):
        from transformers import AutoModel, AutoProcessor, BitImageProcessor
        self.key = key
        self.spec = spec
        path = M.snapshot(spec["repo"], spec["revision"])
        if key == "dinov2":
            self.proc = BitImageProcessor.from_pretrained(path, local_files_only=True)  # PIL processor (no torchvision in this env)
        else:
            self.proc = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16).cuda().eval()
        self.layers = settings["b2"]["layers"][key]
        if key == "dinov2":
            cfg = self.model.config
            self.vis = self.model
        else:
            self.vis = self.model.vision_model
            cfg = self.model.config.vision_config
        L, H = int(cfg.num_hidden_layers), int(cfg.hidden_size)
        if L != int(spec["n_layers"]) or H != int(spec["hidden"]):
            raise RuntimeError(f"HARD STOP: {key}: {L} layers / {H} hidden, frozen {spec['n_layers']} / {spec['hidden']}")
        self.L = L
        self.info: dict[str, Any] = {"n_layers": L, "hidden": H}
        self._checked = False

    def keys(self) -> list[str]:
        if self.key == "dinov2":
            return [f"{l}/{p}" for l in self.layers for p in ("cls", "mean")]
        if self.key == "siglip2":
            return [f"{l}/mean" for l in self.layers]
        return [f"{l}/cls" for l in self.layers]

    @torch.no_grad()
    def run(self, images: list) -> dict[str, np.ndarray]:
        inp = self.proc(images=images, return_tensors="pt")
        inp = {k: (v.cuda().to(torch.bfloat16) if v.dtype.is_floating_point else v.cuda()) for k, v in inp.items() if hasattr(v, "cuda")}
        out: dict[str, torch.Tensor] = {}
        if self.key == "dinov2":
            o = self.vis(pixel_values=inp["pixel_values"], output_hidden_states=True)
            hs = o.hidden_states
            assert len(hs) == self.L + 1
            for l in self.layers:
                h = (o.last_hidden_state if l == self.L else hs[l]).float()
                out[f"{l}/cls"] = h[:, 0]
                out[f"{l}/mean"] = h[:, 1:].mean(1)
        else:
            kw = {k: v for k, v in inp.items() if k not in ("input_ids", "attention_mask")}
            o = self.vis(**kw, output_hidden_states=True)
            hs = o.hidden_states
            assert len(hs) == self.L + 1
            for l in self.layers:
                if self.key == "siglip2":
                    if l == "final":
                        out["final/mean"] = o.pooler_output.float()
                    elif l == self.L:
                        mask = kw.get("pixel_attention_mask")
                        h = o.last_hidden_state.float()
                        out[f"{l}/mean"] = (h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True) if mask is not None else h.mean(1)
                    else:
                        mask = kw.get("pixel_attention_mask")
                        h = hs[l].float()
                        out[f"{l}/mean"] = (h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True) if mask is not None else h.mean(1)
                else:  # clip
                    if l == "final":
                        out["final/cls"] = self.model.visual_projection(o.pooler_output).float()
                    elif l == self.L:
                        out[f"{l}/cls"] = o.pooler_output.float()
                    else:
                        out[f"{l}/cls"] = hs[l][:, 0].float()
            if not self._checked:
                ref = self.model.get_image_features(**kw)
                ref = (ref.pooler_output if hasattr(ref, "pooler_output") else ref).float()
                fin = out["final/mean"] if self.key == "siglip2" else out["final/cls"]
                c = torch.nn.functional.cosine_similarity(ref, fin, dim=1)
                self.info["final_equals_get_image_features_cos_min"] = float(c.min())
                if float(c.min()) < 0.9999:
                    raise RuntimeError(f"HARD STOP: {self.key} final hook differs from get_image_features (cos {float(c.min()):.6f})")
                self.info["processor_keys"] = sorted(kw.keys())
                self.info["pixel_values_shape"] = list(kw["pixel_values"].shape)
        if not self._checked and self.key == "dinov2":
            self.info["pixel_values_shape"] = list(inp["pixel_values"].shape)
        self._checked = True
        res = {}
        for k, v in out.items():
            if not torch.isfinite(v).all():
                raise RuntimeError(f"HARD STOP: {self.key} {k}: non-finite")
            res[k] = v.cpu().numpy().astype(np.float32)
        return res

    def close(self) -> None:
        del self.model, self.vis
        torch.cuda.empty_cache()
