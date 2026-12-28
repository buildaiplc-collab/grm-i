import torch, torch.nn as nn, torch.nn.functional as F, math
from gguf import GGUFReader
from grmi.smol360m_faithful_moe import load_faithful_model, GGUF_PATH, CFG, GGUFTokenizer, rms_norm

class WSPULSTM(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.ln = nn.LayerNorm(H)
        self.Wg = nn.Linear(2*H, 4*H)
        self.Wu = nn.Linear(H, H)
        self.out = nn.Linear(H, H)
        for m in [self.Wg, self.Wu, self.out]:
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        with torch.no_grad():
            Hh=H; self.Wg.bias[Hh:2*Hh]=1.0
    def step(self, x_t, h, c):
        z=self.ln(x_t); inp=torch.cat([z,h],dim=-1)
        i,f,o,g=self.Wg(inp).chunk(4,dim=-1)
        i=torch.sigmoid(i); f=torch.sigmoid(f); o=torch.sigmoid(o); g=torch.tanh(g)
        c=f*c+i*g; hc=o*torch.tanh(c); u=torch.sigmoid(self.Wu(hc))
        h=u*hc+(1-u)*h
        return self.out(h), h, c

class HDCAttention(nn.Module):
    """No-training recurrent HDC/VSA memory: O(1) state per layer."""
    def __init__(self, H, D=512, seed=0):
        super().__init__()
        g=torch.Generator(); g.manual_seed(seed)
        P = torch.randn(H, D, generator=g) / math.sqrt(H)
        self.register_buffer('P', P)
        self.scale = 1.0 / math.sqrt(D)
        self.D = D
    def step(self, x_t, mem):
        # x_t: [H], mem: [D,H] bundled memory matrix (O(1))
        q = torch.tanh(x_t @ self.P)           # [D]
        # read
        read = (q @ mem) * (self.scale / (mem.norm()+1e-6) * (x_t.norm()+1e-6))  # scaled to input magnitude
        # write: bind current token into memory (WSP recurrent update)
        k = torch.tanh(x_t @ self.P)            # [D]
        v = x_t / (x_t.norm()+1e-6)
        write = torch.outer(k, v)               # [D,H]
        mem = 0.98 * mem + 0.02 * write         # decay + bundle (on-the-fly)
        # normalize memory
        mem = mem / (mem.norm()+1e-6)
        return read, mem

class HierWSPModel(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base=base; self.cfg=base.cfg
        H=self.cfg['hidden']; L=self.cfg['n_layer']
        self.ulstm = nn.ModuleList([WSPULSTM(H) for _ in range(L)])
        self.hdc = nn.ModuleList([HDCAttention(H, D=256, seed=100+i) for i in range(L)])
        # WSP on-the-fly knobs (can adjust during inference)
        self.w_ulstm = 0.02  # small by default
        self.w_hdc = 0.02
        self.w_orig = 1.0

    @torch.no_grad()
    def generate(self, tok, prompt, max_new=60):
        ids=tok.encode(prompt); B=1; H=self.cfg['hidden']; L=self.cfg['n_layer']
        state={i:(torch.zeros(B,H),torch.zeros(B,H)) for i in range(L)}
        kv=[None]*L
        # recurrent HDC memory (O(1)) per layer
        hdc_mem={i:torch.zeros(self.hdc[i].D, H) for i in range(L)}
        def step(tok_id,pos):
            x=self.base.embed(torch.tensor([[tok_id]],dtype=torch.long))[:,0,:]
            for li,blk in enumerate(self.base.blocks):
                residual=x
                # Level 0 original attention (kept for quality) - mixed
                inp=x.unsqueeze(1)
                a,kv[li]=blk.attn(inp,pos,kv[li])
                orig=a[:,0,:]
                # Level 1 recurrent HDC memory (O(1), no training)
                hdc_out, hdc_mem[li] = self.hdc[li].step(residual.squeeze(0), hdc_mem[li])
                hdc_out = hdc_out.unsqueeze(0)
                # Level 2 uLSTM live memory
                h,c=state[li]; y,h,c=self.ulstm[li].step(residual,h,c); state[li]=(h,c)
                # WSP on-the-fly adjustment: if hdc/orig disagree a lot, trust orig more
                agree = F.cosine_similarity(orig.flatten().unsqueeze(0), hdc_out.flatten().unsqueeze(0), dim=-1).item()
                # WSP on-the-fly: only use hdc when strongly aligned, else near-zero
                conf = max(0.0, min(1.0, (agree - 0.2) / 0.8))
                w_hdc = self.w_hdc * conf
                w_ulstm = self.w_ulstm
                x = residual + self.w_orig*orig + w_hdc*hdc_out + w_ulstm*y
                # FFN original
                h2=rms_norm(x, blk.ffn_norm, self.cfg['rms_eps'])
                x = x + blk.down(torch.nn.functional.silu(blk.gate(h2)) * blk.up(h2))
            x=rms_norm(x,self.base.norm,self.cfg['rms_eps'])
            return x @ self.base.embed.weight.t()
        logits=None
        for pos,tid in enumerate(ids): logits=step(tid,pos)
        out=[]
        for i in range(max_new):
            l=logits[0,:].clone()
            for tid in set(out[-20:]):
                l[tid] = l[tid]/1.2 if l[tid]>0 else l[tid]*1.2
            if len(out)>=4:
                last2=tuple(out[-2:]); bad=set()
                for j in range(len(out)-2):
                    if tuple(out[j:j+2])==last2: bad.add(out[j+2])
                for tid in bad: l[tid]=-1e9
            nid=int(torch.argmax(l).item()); out.append(nid)
            if nid==tok.eos: break
            logits=step(nid,len(ids)+i)
        return tok.decode(out)

if __name__=='__main__':
    print('Loading base...')
    reader=GGUFReader(GGUF_PATH)
    base,inv,total=load_faithful_model(GGUF_PATH,CFG)
    tok=GGUFTokenizer(reader)
    model=HierWSPModel(base)
    n_ulstm=sum(p.numel() for p in model.ulstm.parameters())
    n_hdc=sum(p.numel() for p in model.hdc.buffers())
    print(f'Hierarchy: original attn + HDC attn({n_hdc:,} fixed proj) + uLSTM({n_ulstm:,} WSP params). No training. On-the-fly WSP gate.')
    prompts=[
        "The capital of France is",
        "In the morning, I like to",
        "<|im_start|>user\nHello, who are you?<|im_end|>\n<|im_start|>assistant\n",
    ]
    for p in prompts:
        print('\nPROMPT:', p.replace('\n',' | '))
        print('OUT:', model.generate(tok,p,max_new=50).strip()[:350])
