import ast

p = "/mnt/data/hq-170hx/prod/qwen4-sm80/skinny_gemm_plans.py"
s = open(p, encoding="utf-8").read()

# ---- 1) add SM80 plan builder right before the capability table ----
anchor = 'SKINNY_GEMM_PLANS_BY_CAPABILITY: dict['
assert s.count(anchor) == 1, "anchor count=%d" % s.count(anchor)

sm80_block = '''# 170HX (SM80 / sm_80): no fp8 tensor cores, but these bf16 linear GEMMs are
# vectorized CuTe-DSL kernels that beat cuBLAS on M<=16.  Configs are derived
# with the same `_config(m,n,k)` the SM121 table used.  Qwen4-35B-A3B bf16 shapes.
_QFEN4_BF16_SHAPES_M1 = [
    (512, 2048), (2048, 512), (256, 2048), (32, 2048), (8192, 2048),
    (2048, 4096), (4096, 2048), (248320, 2048), (256, 8192), (8192, 256),
    (640, 2048), (2048, 2048), (4608, 4608), (2048, 4608),
    (3456, 1152), (1152, 1152), (4304, 1152), (1152, 4304),
]
SM80_SKINNY_GEMM_PLANS: dict[tuple[int, int], SkinnyGemmPlan] = {}
for _n, _k in _QFEN4_BF16_SHAPES_M1:
    SM80_SKINNY_GEMM_PLANS[(_n, _k)] = {1: shape_dynamic_skinny_gemm._config(1, _n, _k)}

SKINNY_GEMM_PLANS_BY_CAPABILITY: dict['''
s = s.replace(anchor, sm80_block, 1)

# ---- 2) register the SM80 key in the capability table ----
old = "    (12, 1): SM121_SKINNY_GEMM_PLANS,\n}"
assert s.count(old) == 1, "cap table set count=%d" % s.count(old)
new = "    (12, 1): SM121_SKINNY_GEMM_PLANS,\n    (8, 0): SM80_SKINNY_GEMM_PLANS,\n}"
s = s.replace(old, new, 1)

ast.parse(s)
open(p, "w", encoding="utf-8").write(s)
print("SKINNY PLANS PATCH OK")
