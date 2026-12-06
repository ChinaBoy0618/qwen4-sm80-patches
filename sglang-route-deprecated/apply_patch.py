import sys

p = "/mnt/data/hq-170hx/prod/qwen4-sm80/qwen4_exp.py"
s = open(p, encoding="utf-8").read()
orig = s

# ---- patch 1: SM80 (no fp8 tensor core) escape hatch for PLE table dtype ----
old1 = """    if config.ple_embedding_dtype == "float8_e4m3fn":
        return True
    if quant_config is None:
        return False"""
new1 = """    if config.ple_embedding_dtype == "float8_e4m3fn":
        return True
    # 170HX/SM80 patch: no fp8 tensor cores, Triton rejects fp8e4nv.
    # Explicit bfloat16 forces a bf16 table (fp8 shards downcast on load).
    if config.ple_embedding_dtype == "bfloat16":
        return False
    if quant_config is None:
        return False"""
assert s.count(old1) == 1, "patch1 anchor count=%d" % s.count(old1)
s = s.replace(old1, new1)

# ---- patch 2: allow fp8 shards to downcast into a pinned bf16 table ----
old2 = """                if isinstance(emb, Qwen4ExpPinnedHostEmbedding):
                    # offload gathers from pinned host memory; a swapped-in
                    # pageable tensor would fault in the Triton kernel.
                    raise ValueError(
                        "fp8 PLE auto-switch is unsupported with "
                        "ple_offload_embedding; set "
                        'text_config.ple_embedding_dtype="float8_e4m3fn" instead'
                    )"""
new2 = """                if isinstance(emb, Qwen4ExpPinnedHostEmbedding):
                    # 170HX/SM80 patch: table was built bf16 on purpose, so keep
                    # the pinned host allocation and downcast the fp8 shard into
                    # it instead of swapping in a pageable tensor.
                    logger.info(
                        "SM80: downcasting fp8 PLE shard into pinned bf16 table: %s",
                        mod_prefix,
                    )"""
assert s.count(old2) == 1, "patch2 anchor count=%d" % s.count(old2)
s = s.replace(old2, new2)

assert s != orig
open(p, "w", encoding="utf-8").write(s)
print("PATCHED OK")
