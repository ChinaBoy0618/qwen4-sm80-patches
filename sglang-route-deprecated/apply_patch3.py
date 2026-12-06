import ast

p = "/mnt/data/hq-170hx/prod/qwen4-sm80/qwen4_exp.py"
s = open(p, encoding="utf-8").read()

# The v1 patch removed the raise but left the fp8-swap block reachable:
# "PLE embedding switched to fp8 storage" ran right after our log line.
# Guard the swap behind else so a pinned bf16 table is never rebuilt as fp8.
old = """                if isinstance(emb, Qwen4ExpPinnedHostEmbedding):
                    # 170HX/SM80 patch: table was built bf16 on purpose, so keep
                    # the pinned host allocation and downcast the fp8 shard into
                    # it instead of swapping in a pageable tensor.
                    logger.info(
                        "SM80: downcasting fp8 PLE shard into pinned bf16 table: %s",
                        mod_prefix,
                    )
                logger.info(
                    "PLE embedding switched to fp8 storage: %s (%s)",
                    mod_prefix,
                    tuple(emb.weight.data.shape),
                )
                old_weight_data = emb.weight.data
                # StartupWeightLoadManager enforces tensor identity/dtype; this
                # swap breaks that contract if the model is ever enrolled.
                emb.weight = torch.nn.Parameter(
                    torch.empty_like(old_weight_data, dtype=torch.float8_e4m3fn),
                    requires_grad=False,
                )
                del old_weight_data
                # params_dict was snapshotted before the loop; drop the stale
                # entry or it pins the old bf16 storage until load end.
                params_dict.pop(f"{mod_prefix}.ngram_embedding.weight", None)
                torch.cuda.empty_cache()"""
new = """                if isinstance(emb, Qwen4ExpPinnedHostEmbedding):
                    # 170HX/SM80 patch: table was built bf16 on purpose, so keep
                    # the pinned host allocation; copy_ple_rows_to_tp_embedding
                    # below downcasts the fp8 shard via .to(emb.weight.dtype).
                    # Must NOT fall through to the fp8 swap - it would rebuild
                    # the table as fp8 and the SM80 Triton gather would crash.
                    logger.info(
                        "SM80: downcasting fp8 PLE shard into pinned bf16 table: %s",
                        mod_prefix,
                    )
                else:
                    logger.info(
                        "PLE embedding switched to fp8 storage: %s (%s)",
                        mod_prefix,
                        tuple(emb.weight.data.shape),
                    )
                    old_weight_data = emb.weight.data
                    # StartupWeightLoadManager enforces tensor identity/dtype; this
                    # swap breaks that contract if the model is ever enrolled.
                    emb.weight = torch.nn.Parameter(
                        torch.empty_like(old_weight_data, dtype=torch.float8_e4m3fn),
                        requires_grad=False,
                    )
                    del old_weight_data
                    # params_dict was snapshotted before the loop; drop the stale
                    # entry or it pins the old bf16 storage until load end.
                    params_dict.pop(f"{mod_prefix}.ngram_embedding.weight", None)
                    torch.cuda.empty_cache()"""
assert s.count(old) == 1, "patch3 anchor count=%d" % s.count(old)
s = s.replace(old, new)
ast.parse(s)
open(p, "w", encoding="utf-8").write(s)
print("PATCH3 OK")
