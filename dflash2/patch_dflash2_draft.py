#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Force DFlash2 draft's grouped-conv kernel projections to stay unquantized.

The checkpoint's quantization_config.ignore keeps
`layers.*.{attention,mlp}_conv.kernel_projection` in BF16 (the grouped-conv
coefficient predictor is quantization-sensitive), but vLLM's
DFlashGroupedConv passes the global quant_config to ReplicatedLinear, so the
BF16 weights get cast into FP8 and the draft is destroyed (0% acceptance).

Usage: python3 patch_dflash2_draft.py <qwen3_dflash2.py> [--check]
"""
import sys


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    path = sys.argv[1]
    with open(path, encoding="utf-8") as f:
        text = f.read()

    old = """        self.kernel_projection = ReplicatedLinear(
            hidden_size,
            2 * taps * self.num_groups,
            bias=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "kernel_projection"),
            return_bias=False,
        )"""
    new = """        self.kernel_projection = ReplicatedLinear(
            hidden_size,
            2 * taps * self.num_groups,
            bias=False,
            params_dtype=params_dtype,
            # [dflash2-patch] the checkpoint keeps this coefficient predictor
            # in BF16 (quantization_config.ignore); forcing FP8 here destroys
            # the grouped conv and collapses draft acceptance to 0%.
            quant_config=None,
            prefix=maybe_prefix(prefix, "kernel_projection"),
            return_bias=False,
        )"""
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"FATAL: pattern matched {n} times (expected 1)")
    text = text.replace(old, new)

    if "--check" in sys.argv:
        print("check OK")
        return
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print("patched:", path)


if __name__ == "__main__":
    main()
