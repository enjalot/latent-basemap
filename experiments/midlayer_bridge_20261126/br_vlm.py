"""Qwen2.5-VL-3B-Instruct middle residual stream (B3b). One forward pass per item, no generation.

Both modalities use the model's chat template with its default system prompt and
add_generation_prompt=True:
  image:   user = [image, "Describe this image."]; pools: vis_mean (mean over the image's visual
           tokens) and last (the final position, the assistant turn's opening newline)
  caption: user = [caption text] alone;           pools: mean (over the caption's own tokens,
           located by character offsets) and last (the final position)
hidden_states[l] of the language model; [0] = input embeddings, [36] = after the final norm.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from experiments.midlayer_bridge_20261126 import br_models as M


class VLMExtractor:
    def __init__(self, settings: dict):
        import json as _json
        from transformers import AutoModel, AutoTokenizer
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
        spec = settings["models"]["qwen25vl"]
        b = settings["b3"]["b3b"]
        path = M.snapshot(spec["repo"], spec["revision"])
        # The packaged processor also builds a video processor, which needs torchvision (absent in this
        # env). We assemble the same inputs from the PIL image processor + tokenizer + chat template:
        # the template's single <|image_pad|> is expanded to t*h*w / merge^2 tokens, as the processor does.
        self.ip = Qwen2VLImageProcessorPil.from_pretrained(path, local_files_only=True, min_pixels=int(b["min_pixels"]), max_pixels=int(b["max_pixels"]))
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tok.padding_side = "left"
        self.chat_template = _json.load(open(f"{path}/chat_template.json"))["chat_template"]
        self.model = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16).cuda().eval()
        cfg = getattr(self.model.config, "text_config", self.model.config)
        L, H = int(cfg.num_hidden_layers), int(cfg.hidden_size)
        if L != int(spec["n_layers"]) or H != int(spec["hidden"]):
            raise RuntimeError(f"HARD STOP: qwen25vl {L} layers / {H} hidden, frozen {spec['n_layers']} / {spec['hidden']}")
        self.L = L
        self.prompt = b["image_prompt"]
        self.image_token_id = int(self.tok.convert_tokens_to_ids("<|image_pad|>"))
        cfg_id = getattr(self.model.config, "image_token_id", None)
        if cfg_id is not None and int(cfg_id) != self.image_token_id:
            raise RuntimeError(f"HARD STOP: image token id mismatch {cfg_id} vs {self.image_token_id}")
        self.info: dict[str, Any] = {"n_layers": L, "hidden": H, "image_token_id": self.image_token_id,
                                     "processor": "Qwen2VLImageProcessorPil + tokenizer + chat_template (manual image-token expansion)"}
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt}]}]
        self.img_template = self.tok.apply_chat_template(msgs, chat_template=self.chat_template, tokenize=False, add_generation_prompt=True)
        assert self.img_template.count("<|image_pad|>") == 1
        self.info["image_template"] = self.img_template

    def _text_template(self, cap: str) -> tuple[str, int, int]:
        marker = "\x00CAPTION\x00"
        msgs = [{"role": "user", "content": [{"type": "text", "text": marker}]}]
        t = self.tok.apply_chat_template(msgs, chat_template=self.chat_template, tokenize=False, add_generation_prompt=True)
        s = t.index(marker)
        full = t[:s] + cap + t[s + len(marker):]
        return full, s, s + len(cap)

    @torch.no_grad()
    def images(self, imgs: list, layers: list[int]) -> dict[str, np.ndarray]:
        px = self.ip(images=imgs, return_tensors="pt")
        thw = px["image_grid_thw"]
        merge = int(self.ip.merge_size) ** 2
        texts = [self.img_template.replace("<|image_pad|>", "<|image_pad|>" * (int(g.prod()) // merge)) for g in thw]
        enc = self.tok(texts, padding=True, return_tensors="pt")
        inp = {"input_ids": enc["input_ids"].cuda(), "attention_mask": enc["attention_mask"].cuda(),
               "pixel_values": px["pixel_values"].cuda().to(torch.bfloat16), "image_grid_thw": thw.cuda()}
        o = self.model(**inp, output_hidden_states=True, use_cache=False)
        hs = o.hidden_states
        assert len(hs) == self.L + 1, len(hs)
        vis = (inp["input_ids"] == self.image_token_id)
        nvis = vis.sum(1)
        if (nvis == 0).any():
            raise RuntimeError("HARD STOP: an image produced no visual tokens")
        self.info.setdefault("visual_tokens_seen", []).extend(sorted(set(nvis.tolist())))
        self.info["visual_tokens_seen"] = sorted(set(self.info["visual_tokens_seen"]))
        w = vis.float() / nvis[:, None].float()
        out = {}
        for l in layers:
            h = hs[l].float()
            out[f"{l}/vis_mean"] = (h * w[:, :, None]).sum(1)
            out[f"{l}/last"] = h[:, -1]
        return self._np(out)

    @torch.no_grad()
    def texts(self, caps: list[str], layers: list[int]) -> dict[str, np.ndarray]:
        tok = self.tok
        fulls, spans = [], []
        for c in caps:
            f, s, e = self._text_template(c)
            fulls.append(f)
            spans.append((s, e))
        enc = tok(fulls, padding=True, return_tensors="pt", return_offsets_mapping=True)
        off = enc.pop("offset_mapping")
        T = off.shape[1]
        mask = torch.zeros((len(caps), T), dtype=torch.bool)
        for i, (s, e) in enumerate(spans):
            a, b = off[i, :, 0], off[i, :, 1]
            mask[i] = (enc["attention_mask"][i] == 1) & (a >= s) & (b <= e) & (b > a)
        if (mask.sum(1) == 0).any():
            raise RuntimeError("HARD STOP: a caption has no tokens inside its span")
        inp = {k: v.cuda() for k, v in enc.items()}
        o = self.model(**inp, output_hidden_states=True, use_cache=False)
        hs = o.hidden_states
        assert len(hs) == self.L + 1
        mk = mask.cuda().float()
        w = mk / mk.sum(1, keepdim=True)
        out = {}
        for l in layers:
            h = hs[l].float()
            out[f"{l}/mean"] = (h * w[:, :, None]).sum(1)
            out[f"{l}/last"] = h[:, -1]
        return self._np(out)

    @staticmethod
    def _np(out: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
        res = {}
        for k, v in out.items():
            if not torch.isfinite(v).all():
                raise RuntimeError(f"HARD STOP: VLM {k}: non-finite")
            res[k] = v.cpu().numpy().astype(np.float32)
        return res

    def close(self) -> None:
        del self.model
        torch.cuda.empty_cache()
