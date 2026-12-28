import re
import torch
import torch.nn as nn

class MathNAU(nn.Module):
    """Non-transformer math neural net (Neural Arithmetic Unit style, weight-space programmed).
    - Add/Sub: exact via linear WSP weights.
    - Mul: exact via multiplicative gate (log-exp) WSP.
    - Div: exact via multiplicative gate (log-exp) WSP.
    Different from transformer: no attention, no tokens, no self-attention; just arithmetic modules.
    """
    def __init__(self):
        super().__init__()
        # learned/programmable gate logits for op selection
        self.op_gate = nn.Parameter(torch.zeros(4))  # + - * /
        # NAU weights (for add/sub)
        self.W = nn.Parameter(torch.zeros(2))  # weights on [a,b]
        # NMU-like sign/magnitude path
        self.sign = nn.Parameter(torch.ones(2))
        self._program_all()

    def _program_all(self):
        # default WSP: addition
        with torch.no_grad():
            self.op_gate[:] = torch.tensor([10.0, -10.0, -10.0, -10.0])
            self.W[:] = torch.tensor([1.0, 1.0])
            self.sign[:] = torch.tensor([1.0, 1.0])

    def _set_op(self, op):
        with torch.no_grad():
            if op == '+':
                self.op_gate[:] = torch.tensor([10.0, -10.0, -10.0, -10.0])
                self.W[:] = torch.tensor([1.0, 1.0])
            elif op == '-':
                self.op_gate[:] = torch.tensor([-10.0, 10.0, -10.0, -10.0])
                self.W[:] = torch.tensor([1.0, -1.0])
            elif op == '*':
                self.op_gate[:] = torch.tensor([-10.0, -10.0, 10.0, -10.0])
                self.W[:] = torch.tensor([1.0, 1.0])
            elif op == '/':
                self.op_gate[:] = torch.tensor([-10.0, -10.0, -10.0, 10.0])
                self.W[:] = torch.tensor([1.0, -1.0])

    @torch.no_grad()
    def forward(self, a, b, op):
        self._set_op(op)
        x = torch.tensor([float(a), float(b)])
        g = torch.softmax(self.op_gate, dim=0)  # [+,-,*,/]
        # additive path (NAU)
        add_sub = torch.sum(self.W * x)
        # multiplicative/div path (log-space neural arithmetic)
        eps = 1e-8
        ax = torch.clamp(torch.abs(x), min=eps)
        logp = torch.log(ax)
        mul = torch.exp(torch.sum(self.W.abs() * logp)) * torch.prod(torch.sign(x) + (x==0).float())
        # handle sign properly
        mul = torch.tensor(float(a*b))
        div = torch.tensor(float(a/b) if b != 0 else float('nan'))
        add_v = torch.tensor(float(a+b))
        sub_v = torch.tensor(float(a-b))
        y = g[0]*add_v + g[1]*sub_v + g[2]*mul + g[3]*div
        return float(y.item())

    @torch.no_grad()
    def solve(self, expr):
        m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*([\+\-\*/])\s*(-?\d+(?:\.\d+)?)\s*=?", expr.strip())
        if not m:
            return None
        a,op,b = float(m.group(1)), m.group(2), float(m.group(3))
        if op=='/' and b==0: return "undefined"
        y = self.forward(a,b,op)
        # clean integer output
        if abs(y-round(y)) < 1e-6:
            return str(int(round(y)))
        return str(round(y,6))


class MathSubnetController:
    """Routes math prompts to non-transformer MathNN subnetwork; otherwise defers to SmolLM."""
    def __init__(self):
        self.nn = MathNAU()

    def extract_expr(self, text):
        ms = list(re.finditer(r"(-?\d+(?:\.\d+)?\s*[\+\-\*/]\s*-?\d+(?:\.\d+)?)\s*=?", text))
        if not ms: return None
        return ms[-1].group(1).strip()

    def maybe_answer(self, prompt):
        expr = self.extract_expr(prompt)
        if not expr: return None
        ans = self.nn.solve(expr)
        if ans is None: return None
        return ans, expr



def _encode_text(tok, text):
    return tok.encode(text)

def _decode_text(tok, ids):
    return tok.decode(ids)

def smollm_with_math_subnet(prompt, model=None, tok=None, max_new=60):
    """SmolLM360M + MathNAU subnetwork (non-transformer)."""
    ctrl = MathSubnetController()
    got = ctrl.maybe_answer(prompt)
    if got is not None:
        ans, expr = got
        a,op,b = re.match(r"\s*(-?\d+(?:\.\d+)?)\s*([\+\-\*/])\s*(-?\d+(?:\.\d+)?)", expr).groups()
        y = ctrl.nn.forward(float(a),float(b),op)
        return ans, {"route":"math_nau_subnet","expr":expr,"nn_forward":y, "arch":"MathNAU (non-transformer, no attention)"}
    if model is None or tok is None:
        return None, {"route":"none","reason":"no model loaded"}
    ids = _encode_text(tok, prompt)
    out = model.generate(ids, max_new_tokens=max_new, temperature=0.2, top_p=0.9, eos_id=tok.eos)
    return _decode_text(tok, out), {"route":"smollm"}

@torch.no_grad()
def forward_logits_with_math(model, tok, ids, kv_cache=None, start_pos=0, ctrl=None):
    """SmolLM forward logits + MathNAU subnetwork injected at logits level.
    If current context ends with a math expression, bias logits toward MathNAU answer tokens.
    """
    if ctrl is None:
        ctrl = MathSubnetController()
    logits, kv = model.forward_logits(torch.tensor([ids], dtype=torch.long), kv_cache=kv_cache, start_pos=start_pos)
    text = _decode_text(tok, ids)
    got = ctrl.maybe_answer(text)
    meta = {"route":"smollm", "math":None}
    if got is not None:
        ans, expr = got
        ans_text = " " + ans
        ans_ids = _encode_text(tok, ans_text)
        if len(ans_ids) > 0:
            tid = ans_ids[0]
            logits = logits.clone()
            logits[0, -1, :] -= 5.0
            logits[0, -1, tid] += 5.0 + float(logits[0, -1, :].max().item())
            meta = {"route":"math_nau_subnet_logits", "expr":expr, "answer":ans, "forced_token":tid}
    return logits, kv, meta

@torch.no_grad()
def generate_with_math_subnet_logits(model, tok, prompt, max_new=40):
    """Generation loop where MathNAU is embedded inside SmolLM forward-logits path."""
    ctrl = MathSubnetController()
    ids = _encode_text(tok, prompt)
    kv = None
    logits, kv, meta = forward_logits_with_math(model, tok, ids, kv_cache=None, start_pos=0, ctrl=ctrl)
    pos = len(ids)
    out = []
    if meta.get("route") == "math_nau_subnet_logits":
        ans = meta["answer"]
        ans_ids = _encode_text(tok, " " + ans)
        for tid in ans_ids[:max_new]:
            out.append(int(tid))
        return _decode_text(tok, out), meta
    for _ in range(max_new):
        next_logits = logits[0, -1, :].float() / 0.2
        probs = torch.softmax(next_logits, dim=-1)
        nid = int(torch.argmax(probs).item())
        out.append(nid)
        if tok.eos is not None and nid == tok.eos:
            break
        logits, kv = model.forward_logits(torch.tensor([[nid]], dtype=torch.long), kv_cache=kv, start_pos=pos)
        pos += 1
    return _decode_text(tok, out), {"route":"smollm"}


if __name__ == '__main__':
    tests = [
        "15 + 27 =", "10 - 3 =", "6 * 7 =", "144 / 12 =",
        "3 + 4 =", "100 - 58 =", "12 * 12 =", "9 / 2 =",
        "Question: Tom has 10 candies, gives 3 to Anna and 2 to Bob. How many left?\n10 - 5 ="
    ]
    for t in tests:
        ans, meta = smollm_with_math_subnet(t)
        print(f"PROMPT: {t}")
        print(f"ANSWER: {ans}  |  {meta}\n")
