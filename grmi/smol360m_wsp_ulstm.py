import torch, torch.nn as nn, math
from gguf import GGUFReader
from grmi.smol360m_faithful_moe import load_faithful_model, GGUF_PATH, CFG, GGUFTokenizer, rms_norm

class WSPULSTMMixer(nn.Module):
    """Non-transformer recurrent mixer (uLSTM-style) with WSP (no training).
    Initialized so output is zero -> inert/coherent when added as residual.
    """
    def __init__(self, H):
        super().__init__()
        self.ln = nn.LayerNorm(H)
        self.Wg = nn.Linear(2*H, 4*H)
        self.Wu = nn.Linear(H, H)
        self.out = nn.Linear(H, H)
        self._wsp_init()

    def _wsp_init(self):
        # WSP: stable gates, zero output projection => no behavior change initially.
        for m in [self.Wg, self.Wu, self.out]:
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        # set forget gate bias positive so state can carry if later enabled
        # Wg chunks: i,f,o,g
        H = self.out.out_features
        with torch.no_grad():
            self.Wg.bias[H:2*H] = 1.0  # forget gate open
            self.Wg.bias[2*H:3*H] = 0.0
        # keep out zero (inert)

    def forward_step(self, x_t, h, c):
        z = self.ln(x_t)
        inp = torch.cat([z, h], dim=-1)
        i,f,o,g = self.Wg(inp).chunk(4, dim=-1)
        i = torch.sigmoid(i); f = torch.sigmoid(f); o = torch.sigmoid(o); g = torch.tanh(g)
        c = f*c + i*g
        hc = o*torch.tanh(c)
        u = torch.sigmoid(self.Wu(hc))
        h = u*hc + (1-u)*h
        return self.out(h), h, c

class SmolWSPULSTM(nn.Module):
    """SmolLM + WSP uLSTM attached to every layer (no training, no deletion).
    uLSTM runs in parallel as residual; WSP out=0 keeps it inert/coherent.
    """
    def __init__(self, base, alpha=0.0):
        super().__init__()
        self.base = base
        self.cfg = base.cfg
        H = self.cfg['hidden']
        self.ulstm_attn = nn.ModuleList([WSPULSTMMixer(H) for _ in range(self.cfg['n_layer'])])
        self.alpha = alpha  # WSP knob; 0.0 = inert/coherent

    @torch.no_grad()
    def generate(self, tok, prompt, max_new=60):
        ids = tok.encode(prompt)
        B=1; H=self.cfg['hidden']
        state={i:(torch.zeros(B,H), torch.zeros(B,H)) for i in range(self.cfg['n_layer'])}
        kv=[None]*self.cfg['n_layer']
        def step(tok_id,pos):
            x=self.base.embed(torch.tensor([[tok_id]],dtype=torch.long))[:,0,:]
            for li,blk in enumerate(self.base.blocks):
                residual=x
                # original attention (kept)
                inp=x.unsqueeze(1)
                a,kv[li]=blk.attn(inp,pos,kv[li])
                attn_out=a[:,0,:]
                # WSP uLSTM path (runs, but inert when alpha/out=0)
                h,c=state[li]
                y,h,c=self.ulstm_attn[li].forward_step(residual,h,c)
                state[li]=(h,c)
                x = residual + attn_out + self.alpha * y
                # original FFN (kept)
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
    model=SmolWSPULSTM(base, alpha=0.0)  # no training, inert WSP
    # prove uLSTM modules exist and run
    n_ulstm = sum(1 for _ in model.ulstm_attn)
    n_params = sum(p.numel() for p in model.ulstm_attn.parameters())
    print(f'Attached WSP uLSTM modules: {n_ulstm} layers, {n_params:,} params (WSP-initialized, no training)')
    prompts=[
        "The capital of France is",
        "In the morning, I like to",
        "<|im_start|>user\nHello, who are you?<|im_end|>\n<|im_start|>assistant\n",
    ]
    for p in prompts:
        print('\nPROMPT:', p.replace('\n',' | '))
        print('OUT:', model.generate(tok,p,max_new=40).strip()[:300])
    # save WSP ulstm weights (no deletion of anything)
    out=r'C:\Users\ola\downloads\ctm\grmi\smollm360m_wsp_ulstm_weights.pt'
    torch.save({'ulstm_state_dict':model.ulstm_attn.state_dict(),'alpha':model.alpha,'config':CFG,'note':'WSP no-training uLSTM attached to all 32 layers; out=0 inert'}, out)
    print('\nSaved WSP uLSTM weights:', out)
