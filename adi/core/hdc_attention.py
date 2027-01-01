import torch, torch.nn as nn, math

def _seed(s):
    h=2166136261
    for c in s: h=(h ^ ord(c))*16777619 & 0xffffffff
    return h

def hv_rand(name, dim, device=None):
    g=torch.Generator(device=device); g.manual_seed(_seed(name))
    v=torch.randn(dim, generator=g, device=device)
    return torch.sign(v)

class HierarchicalHDCAttention(nn.Module):
    """Replaces self-attention with hierarchical HDC attention.
    Levels: token -> local window (phrase) -> global (sentence/context).
    """
    def __init__(self, dim=128, n_heads=4, hdc_dim=256, window=4):
        super().__init__()
        self.dim=dim; self.n_heads=n_heads; self.hdc_dim=hdc_dim; self.window=window
        self.inp = nn.Linear(dim, hdc_dim)
        self.out = nn.Linear(hdc_dim, dim)
        self.gate = nn.Linear(dim, 3) # token, phrase, global
        self.role = nn.Parameter(torch.randn(3, hdc_dim) * 0.02) # level roles
        self.norm = nn.LayerNorm(dim)

    def _bind(self,a,b): return a*b
    def _bundle(self, xs): 
        v=torch.stack(xs,dim=0).sum(0)
        return torch.sign(v) + (v==0).float()

    def forward(self, x):
        # x: [B,T,D]
        B,T,D=x.shape
        h=torch.tanh(self.inp(x))  # [B,T,H]
        # token HDC
        token=h
        # phrase level: local window bundle
        phrase=torch.zeros_like(h)
        for t in range(T):
            lo=max(0,t-self.window+1)
            chunk=h[:,lo:t+1] # [B,w,H]
            v=torch.sign(chunk.sum(dim=1))
            phrase[:,t]=v
        # global level
        glob=torch.sign(h.sum(dim=1, keepdim=True)).expand(-1,T,-1)
        # hierarchical binding with role vectors
        token = token * self.role[0]
        phrase = phrase * self.role[1]
        glob = glob * self.role[2]
        gates=torch.softmax(self.gate(x), dim=-1) # [B,T,3]
        mix = gates[...,0:1]*token + gates[...,1:2]*phrase + gates[...,2:3]*glob
        out = self.out(mix)
        return self.norm(x + out), gates

class HybridBlock(nn.Module):
    """Transformer-style block where attention is replaced by HierarchicalHDCAttention."""
    def __init__(self, dim=128, mlp=256, n_heads=4, hdc_dim=256):
        super().__init__()
        self.hdc_attn = HierarchicalHDCAttention(dim=dim, n_heads=n_heads, hdc_dim=hdc_dim)
        self.ff = nn.Sequential(nn.Linear(dim,mlp), nn.GELU(), nn.Linear(mlp,dim))
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        x,gates = self.hdc_attn(x)
        x = self.norm2(x + self.ff(x))
        return x, gates

class TinyHDCLM(nn.Module):
    """Tiny LM demo: embeddings + hybrid HDC-attention blocks (attention replaced)."""
    def __init__(self, vocab=256, dim=128, layers=2):
        super().__init__()
        self.emb=nn.Embedding(vocab,dim)
        self.pos=nn.Embedding(256,dim)
        self.blocks=nn.ModuleList([HybridBlock(dim=dim) for _ in range(layers)])
        self.lm=nn.Linear(dim,vocab)
    def forward(self, idx):
        B,T=idx.shape
        pos=torch.arange(T, device=idx.device).unsqueeze(0)
        x=self.emb(idx)+self.pos(pos)
        gates=[]
        for b in self.blocks:
            x,g=b(x); gates.append(g)
        return self.lm(x), gates
