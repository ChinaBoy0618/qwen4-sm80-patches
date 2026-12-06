#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Apply DFlash2-draft support to vLLM's Qwen4Exp target implementation.

Two files are patched:
  A. vllm/model_executor/models/config.py  -> allow speculative method "dflash"
  B. vllm/models/qwen4_exp/nvidia/model.py -> EAGLE-style aux hidden state output
     (captured at the per-layer single-stream attention input, the same point the
      SGLang fork captures at for DFlash2 draft training)

Every replacement is exact-match and asserted to hit exactly once.
Usage:
  python3 apply_dflash2_patch.py <config.py> <model.py> [--check]
"""
import sys

MARK = "[dflash2-patch]"


def patch(text, old, new, tag):
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"FATAL: pattern for {tag} matched {n} times (expected 1)")
    return text.replace(old, new)


def patch_config(text):
    old = """        if spec_config is not None and spec_config.method not in {
            "mtp",
            "ngram",
            "ngram_gpu",
        }:"""
    new = """        if spec_config is not None and spec_config.method not in {
            "mtp",
            "ngram",
            "ngram_gpu",
            # [dflash2-patch] allow DFlash/DFlash2 draft models; the target's
            # aux hidden states are provided by Qwen4ExpModel below.
            "dflash",
        }:"""
    return patch(text, old, new, "config-guard")


def patch_model(text):
    # 1) import EagleModelMixin
    old = """from vllm.model_executor.models.interfaces import (
    HasInnerState,"""
    new = """from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,"""
    text = patch(text, old, new, "import-eagle-mixin")

    # 2) decoder model inherits EagleModelMixin
    text = patch(
        text,
        "class Qwen4ExpModel(nn.Module):",
        "class Qwen4ExpModel(nn.Module, EagleModelMixin):",
        "model-base-class",
    )

    # 3) decoder layer forward: new capture flag + return slot
    old = """        *,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:"""
    new = """        *,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
        capture_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:"""
    text = patch(text, old, new, "layer-forward-signature")

    # 4) capture the single-stream attention input (HC mix of prev layer output)
    old = """        if self.use_hc_sequence_parallel:
            # Positions retain the full token axis for both text and MRoPE inputs.
            block_input = sp_all_gather(block_input)[: positions.shape[-1]]
        if self.layer_type == "linear_attention":"""
    new = """        # [dflash2-patch] Capture the single-stream attention input (the HC
        # mix of the previous layer's output) for DFlash drafting. This is the
        # same capture point the draft was trained against in the SGLang fork
        # (attn_boundary.prepare output).
        aux_hidden = block_input if capture_aux else None
        if self.use_hc_sequence_parallel:
            # Positions retain the full token axis for both text and MRoPE inputs.
            block_input = sp_all_gather(block_input)[: positions.shape[-1]]
        if self.layer_type == "linear_attention":"""
    text = patch(text, old, new, "layer-capture")

    old = """        return hidden_states, mlp_out, injection
"""
    new = """        return hidden_states, mlp_out, injection, aux_hidden
"""
    text = patch(text, old, new, "layer-return")

    # 5) model loop: collect aux hidden states
    old = """        full_num_tokens = positions.shape[-1]
        block_output = None
        injection = None
        last_layer = None"""
    new = """        full_num_tokens = positions.shape[-1]
        block_output = None
        injection = None
        last_layer = None
        aux_hidden_states: list[torch.Tensor] = []"""
    text = patch(text, old, new, "model-aux-init")

    old = """            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )"""
    new = """            hidden_states, block_output, injection, aux_hidden = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                capture_aux=layer_idx in self.aux_hidden_state_layers,
            )
            if aux_hidden is not None:
                aux_hidden_states.append(aux_hidden)"""
    text = patch(text, old, new, "model-loop")

    # 6) model return: tuple when aux requested
    old = """            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        return sample_hidden_states"""
    new = """            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        if aux_hidden_states:
            # [dflash2-patch] EAGLE/DFlash-style aux outputs for the draft.
            return sample_hidden_states, aux_hidden_states
        return sample_hidden_states"""
    text = patch(text, old, new, "model-return")

    # 7) ForCausalLM: EAGLE3 interface
    old = """    Qwen4ExpMixtureOfExperts,
    IsHybrid,
):
    # The QSA indexer is not listed"""
    new = """    Qwen4ExpMixtureOfExperts,
    IsHybrid,
):
    # [dflash2-patch] EAGLE3/DFlash draft support: the decoder (Qwen4ExpModel)
    # captures its single-stream per-layer attention inputs.
    supports_eagle3 = True

    # The QSA indexer is not listed"""
    text = patch(text, old, new, "causal-lm-class-attr")

    old = """    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)
"""
    new = """    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model.aux_hidden_state_layers = tuple(layers)

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        # [dflash2-patch] DFlash2 draft for Qwen4-35B-A3B was trained on the
        # entry streams of these layers (dflash_config.target_layer_ids + 1).
        return (20, 24, 28, 32, 36)
"""
    text = patch(text, old, new, "causal-lm-methods")

    # 8) ForConditionalGeneration: delegate EAGLE3 interface
    old = """    \"\"\"Qwen3-VL vision tower backed by the Qwen4Exp language model.\"\"\"

    requires_raw_input_tokens = True"""
    new = """    \"\"\"Qwen3-VL vision tower backed by the Qwen4Exp language model.\"\"\"

    requires_raw_input_tokens = True
    # [dflash2-patch] EAGLE3/DFlash draft support (delegated to the decoder).
    supports_eagle3 = True"""
    text = patch(text, old, new, "cond-gen-class-attr")

    old = """    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.language_model.get_mtp_target_hidden_states()
"""
    new = """    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.language_model.get_mtp_target_hidden_states()

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.language_model.set_aux_hidden_state_layers(layers)

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return self.language_model.get_eagle3_default_aux_hidden_state_layers()
"""
    text = patch(text, old, new, "cond-gen-methods")

    return text


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    config_path, model_path = sys.argv[1], sys.argv[2]
    check = "--check" in sys.argv

    with open(config_path, encoding="utf-8") as f:
        cfg = f.read()
    new_cfg = patch_config(cfg)

    with open(model_path, encoding="utf-8") as f:
        mod = f.read()
    new_mod = patch_model(mod)

    if check:
        print("check OK: all patterns matched exactly once")
        return

    with open(config_path, "w", encoding="utf-8") as f:
        f.write(new_cfg)
    with open(model_path, "w", encoding="utf-8") as f:
        f.write(new_mod)
    print("patched:", config_path)
    print("patched:", model_path)


if __name__ == "__main__":
    main()
