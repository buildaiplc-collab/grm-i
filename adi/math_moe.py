"""ADI Math MoE (WSP-routed, compressed multi-task experts)."""
from adi.complex_moe import ADIComplexMoE as ADIMathMoE

def load_math_moe():
    return ADIMathMoE()

if __name__ == "__main__":
    import sys, json
    m = load_math_moe()
    expr = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "minus 23 + 24 -56 x34 plsu 50 div 5"
    out = m.solve(expr)
    print(out["result"])
    print(json.dumps(out, ensure_ascii=False, indent=2))
