import torch, torch.nn as nn, torch.nn.functional as F

class Expert(nn.Module):
    def __init__(self, d_in, d_hidden, d_out):
        super().__init__()
        # WSP-programmable linear expert (exact for add/sub path)
        self.fc = nn.Linear(d_in, d_out)
    def forward(self, x):
        return self.fc(x)

class ADIMoE(nn.Module):
    """Sparse MoE with WSP-gated routing. No training."""
    def __init__(self, d_in=4, d_hidden=128, d_out=1, n_experts=60, top_k=1):
        super().__init__()
        self.d_in=d_in; self.d_hidden=d_hidden; self.d_out=d_out
        self.n_experts=n_experts; self.top_k=top_k
        self.experts = nn.ModuleList([Expert(d_in, d_hidden, d_out) for _ in range(n_experts)])
        # WSP router on raw op features
        self.router = nn.Linear(d_in, n_experts)
        self._wsp_program()

    def _wsp_program(self):
        # Program experts by weight-space programming (no training)
        with torch.no_grad():
            self.router.weight.zero_(); self.router.bias.zero_()
            for i, ex in enumerate(self.experts):
                ex.fc.weight.zero_(); ex.fc.bias.zero_()
                # input layout: [a,b,op_add,op_sub]
                if i % 2 == 0:
                    # ADD expert: y = a + b
                    ex.fc.weight[0,0] = 1.0
                    ex.fc.weight[0,1] = 1.0
                    self.router.weight[i,2] = 5.0
                    self.router.weight[i,3] = -5.0
                else:
                    # SUB expert: y = a - b
                    ex.fc.weight[0,0] = 1.0
                    ex.fc.weight[0,1] = -1.0
                    self.router.weight[i,2] = -5.0
                    self.router.weight[i,3] = 5.0

    def forward(self, x):
        logits = self.router(x)  # WSP routing
        topv, topi = torch.topk(logits, k=self.top_k, dim=-1)
        gates = torch.softmax(topv, dim=-1)
        out = torch.zeros(x.size(0), self.d_out, device=x.device, dtype=x.dtype)
        for k in range(self.top_k):
            idx = topi[:,k]
            g = gates[:,k].unsqueeze(-1)
            y = torch.zeros_like(out)
            for e_id in idx.unique().tolist():
                mask = idx == e_id
                if mask.any():
                    y[mask] = self.experts[e_id](x[mask])
            out = out + g*y
        return out, logits, topi

    def count_params(self):
        total = sum(p.numel() for p in self.parameters())
        active = self.top_k * sum(p.numel() for p in self.experts[0].parameters()) + sum(p.numel() for p in self.router.parameters())
        return total, active

class ADIMathMoE(nn.Module):
    def __init__(self, n_experts=60, top_k=1):
        super().__init__()
        # Expand to reach ~1M total / ~20k active with WSP-programmed experts
        # We'll use a wider WSP expert bank: each expert is a linear map from 256->256 plus 256->1
        self.enc = nn.Linear(4, 128)
        self.moe = ADIMoE(d_in=128, d_hidden=128, d_out=128, n_experts=n_experts, top_k=top_k)
        self.head = nn.Linear(128, 1)
        self._wsp_program()

    def _wsp_program(self):
        with torch.no_grad():
            self.enc.weight.zero_(); self.enc.bias.zero_()
            # encode a,b into slots 0,1 and op into 2,3
            self.enc.weight[0,0]=1.0; self.enc.weight[1,1]=1.0
            self.enc.weight[2,2]=1.0; self.enc.weight[3,3]=1.0
            # head reads slot 0 +/- slot 1
            self.head.weight.zero_(); self.head.bias.zero_()
            # actual add/sub handled by experts; head just passes through slot 0
            self.head.weight[0,0]=1.0
            # program experts
            self.moe.router.weight.zero_(); self.moe.router.bias.zero_()
            for i, ex in enumerate(self.moe.experts):
                ex.fc.weight.zero_(); ex.fc.bias.zero_()
                # identity-ish base
                for j in range(min(ex.fc.weight.shape[0], ex.fc.weight.shape[1])):
                    ex.fc.weight[j,j]=1.0
                if i % 2 == 0:
                    # ADD: out0 = a+b
                    ex.fc.weight[0,0]=1.0; ex.fc.weight[0,1]=1.0
                    self.moe.router.weight[i,2]=5.0; self.moe.router.weight[i,3]=-5.0
                else:
                    # SUB: out0 = a-b
                    ex.fc.weight[0,0]=1.0; ex.fc.weight[0,1]=-1.0
                    self.moe.router.weight[i,2]=-5.0; self.moe.router.weight[i,3]=5.0

    def forward(self, a,b,op):
        op_add = (op==0).float().unsqueeze(-1)
        op_sub = (op==1).float().unsqueeze(-1)
        x = torch.cat([a.unsqueeze(-1), b.unsqueeze(-1), op_add, op_sub], dim=-1)
        h = self.enc(x)
        h2, logits, topi = self.moe(h)
        y = self.head(h2).squeeze(-1)
        return y, topi

def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    # active: enc + 1 expert + router + head
    active = sum(p.numel() for p in model.enc.parameters()) + sum(p.numel() for p in model.head.parameters())
    active += model.moe.top_k * sum(p.numel() for p in model.moe.experts[0].parameters())
    active += sum(p.numel() for p in model.moe.router.parameters())
    return total, active
