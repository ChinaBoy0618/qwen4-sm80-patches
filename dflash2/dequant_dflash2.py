#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dequantize the compressed-tensors FP8 DFlash2 draft to plain BF16.

SM80 has no native FP8; the FP8 draft runs through per-token scaled-mm
software paths that are slow. The draft is tiny (5 layers), so BF16 is cheap
and exact (weights = fp8 * per-channel scale, no activation quant).

Usage: python3 dequant_dflash2.py <src_dir> <dst_dir>
"""
import json
import os
import sys

import torch
from safetensors.torch import load_file, save_file


def main():
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    print("loading", src)
    sd = load_file(os.path.join(src, "model.safetensors"))
    out = {}
    ndq = 0
    for k, v in sd.items():
        if k.endswith(".weight_scale"):
            continue
        base = k[:-len(".weight")] if k.endswith(".weight") else None
        if base is not None and (base + ".weight_scale") in sd:
            w = sd[k]
            if w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                scale = sd[base + ".weight_scale"].to(torch.float32)
                wf = (w.to(torch.float32) * scale).to(torch.bfloat16)
                out[k] = wf
                ndq += 1
                continue
        out[k] = v
    print("dequantized tensors:", ndq)
    save_file(out, os.path.join(dst, "model.safetensors"))

    cfg = json.load(open(os.path.join(src, "config.json")))
    cfg.pop("quantization_config", None)
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
    for name in ("README.md", ".gitattributes"):
        p = os.path.join(src, name)
        if os.path.exists(p):
            open(os.path.join(dst, name), "w", encoding="utf-8").write(
                open(p, encoding="utf-8").read()
            )
    print("done ->", dst)


if __name__ == "__main__":
    main()
