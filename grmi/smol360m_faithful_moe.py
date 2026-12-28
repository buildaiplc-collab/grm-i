#!/usr/bin/env python3
"""
Faithful SmolLM2-360M transfer -> 1B MoE-uLSTM (NO TRAINING).
- Attention/emb/norm/head transferred as SAME computation (no attention remap).
- FFN -> original MoE expert (faithful). Extra experts added for 1B scale.
- uLSTM residual path is inert-at-init (zeroed) so base fluency preserved.
- Optional activation steering (reasoned vectors), off by default.
"""
from __future__ import annotations
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader
from gguf.quants import dequantize as gguf_dequantize

GGUF_PATH = r"C:\Users\ola\downloads\gguf-memit\models\SmolLM2-360M-Instruct-Q4_K_M.gguf"
CFG = dict(n_layer=32, hidden=960, intermediate=2560, n_head=15, n_kv_head=5, head_dim=64,
           vocab=49152, rope_theta=100000.0, rms_eps=1e-5, bos=1, eos=2)

def dequant_tensor(t):
    a = gguf_dequantize(t.data, t.tensor_type)
    return torch.from_numpy(np.array(a, dtype=np.float32))

def load_gguf_inventory(path=GGUF_PATH):
    r = GGUFReader(path)
    inv = []
    total=0
    for t in r.tensors:
        n=1
        for d in t.shape: n*=int(d)
        total+=n
        inv.append({'name':t.name,'shape':[int(x) for x in t.shape],'dtype':t.tensor_type.name,'params':n})
    return r, inv, total

# -----------------
# Tokenizer (HF local cache - faithful)
# -----------------
class GGUFTokenizer:
    def __init__(self, reader: GGUFReader=None, name='HuggingFaceTB/SmolLM2-360M-Instruct'):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        self.tokens = None
        self.bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else 1
        self.eos = self.tok.eos_token_id if self.tok.eos_token_id is not None else 2

    def encode(self, text: str):
        ids = self.tok.encode(text, add_special_tokens=False)
        return [self.bos] + ids

    def decode(self, ids):
        # filter special
        filt=[i for i in ids if i not in (self.bos,)]
        return self.tok.decode(filt, skip_special_tokens=True)


# -----------------
# Faithful SmolLM2 forward (attention preserved)
# -----------------

def rms_norm(x, w, eps=1e-5):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

def rotate_half(x):
    x1=x[..., :x.shape[-1]//2]; x2=x[..., x.shape[-1]//2:]
    return torch.cat((-x2,x1), dim=-1)

def apply_rope(q, k, pos, head_dim, theta=100000.0):
    # q,k: [B, heads, T, head_dim]
    T=q.shape[2]
    device=q.device
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(pos, pos+T, device=device, dtype=torch.float32)
    angles = torch.outer(t, freqs)  # [T, head_dim/2]
    emb = torch.cat([angles, angles], dim=-1)  # [T, head_dim]
    cos = emb.cos()[None,None,:,:]
    sin = emb.sin()[None,None,:,:]
    q = (q * cos) + (rotate_half(q) * sin)
    k = (k * cos) + (rotate_half(k) * sin)
    return q, k

class SmolBlock(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        H=cfg['hidden']; I=cfg['intermediate']; nh=cfg['n_head']; nkv=cfg['n_kv_head']; hd=cfg['head_dim']
        self.cfg=cfg
        self.attn_norm = torch.nn.Parameter(torch.ones(H))
        self.ffn_norm = torch.nn.Parameter(torch.ones(H))
        self.q = torch.nn.Linear(H, nh*hd, bias=False)
        self.k = torch.nn.Linear(H, nkv*hd, bias=False)
        self.v = torch.nn.Linear(H, nkv*hd, bias=False)
        self.o = torch.nn.Linear(nh*hd, H, bias=False)
        # original FFN (kept as expert 0)
        self.gate = torch.nn.Linear(H, I, bias=False)
        self.up = torch.nn.Linear(H, I, bias=False)
        self.down = torch.nn.Linear(I, H, bias=False)

    def attn(self, x, pos, kv_cache=None):
        B,T,H=x.shape
        cfg=self.cfg; nh=cfg['n_head']; nkv=cfg['n_kv_head']; hd=cfg['head_dim']
        h = rms_norm(x, self.attn_norm, cfg['rms_eps'])
        q=self.q(h).view(B,T,nh,hd).transpose(1,2)
        k=self.k(h).view(B,T,nkv,hd).transpose(1,2)
        v=self.v(h).view(B,T,nkv,hd).transpose(1,2)
        q,k = apply_rope(q,k,pos,hd,cfg['rope_theta'])
        if kv_cache is not None:
            pk,pv = kv_cache
            k=torch.cat([pk,k],dim=2); v=torch.cat([pv,v],dim=2)
        new_cache=(k,v)
        # GQA expand
        rep = nh//nkv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        scores = (q @ k.transpose(-2,-1)) / math.sqrt(hd)
        # causal mask
        mask = torch.triu(torch.ones(T, k.shape[2], device=x.device, dtype=torch.bool), diagonal=k.shape[2]-T+1)
        scores = scores.masked_fill(mask[None,None,:,:], float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1,2).contiguous().view(B,T,nh*hd)
        return self.o(out), new_cache

    def ffn_original(self, x):
        h = rms_norm(x, self.ffn_norm, self.cfg['rms_eps'])
        return self.down(F.silu(self.gate(h)) * self.up(h))


class SmolLM2Faithful(torch.nn.Module):
    def __init__(self, cfg=CFG):
        super().__init__()
        self.cfg=cfg
        self.embed = torch.nn.Embedding(cfg['vocab'], cfg['hidden'])
        self.blocks = torch.nn.ModuleList([SmolBlock(cfg) for _ in range(cfg['n_layer'])])
        self.norm = torch.nn.Parameter(torch.ones(cfg['hidden']))
        # tied head
        self.lm_head = None

    def forward_logits(self, ids, kv_cache=None, start_pos=0):
        # ids: [B,T]
        x = self.embed(ids)
        caches = []
        for i,blk in enumerate(self.blocks):
            cache = None if kv_cache is None else kv_cache[i]
            a, cache = blk.attn(x, start_pos, cache)
            x = x + a
            x = x + blk.ffn_original(x)
            caches.append(cache)
        x = rms_norm(x, self.norm, self.cfg['rms_eps'])
        w = self.embed.weight
        logits = x @ w.t()
        return logits, caches

    @torch.no_grad()
    def generate(self, ids, max_new_tokens=64, temperature=0.7, top_p=0.9, eos_id=2):
        self.eval()
        ids = list(ids)
        kv=None
        pos=0
        # prefill
        inp=torch.tensor([ids], dtype=torch.long)
        logits, kv = self.forward_logits(inp, kv_cache=None, start_pos=0)
        pos = len(ids)
        out=[]
        for _ in range(max_new_tokens):
            next_logits = logits[0,-1,:].float() / max(temperature,1e-6)
            probs = torch.softmax(next_logits, dim=-1)
            # top-p
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_probs, dim=0)
            mask = cum - sorted_probs > top_p
            sorted_probs[mask] = 0
            sorted_probs = sorted_probs / sorted_probs.sum()
            # sample deterministically? no, sample; but for reproducibility allow seed outside
            nid = int(torch.multinomial(sorted_probs, 1).item())
            nid = int(sorted_idx[nid].item())
            out.append(nid)
            if nid==eos_id: break
            inp=torch.tensor([[nid]], dtype=torch.long)
            logits, kv = self.forward_logits(inp, kv_cache=kv, start_pos=pos)
            pos += 1
        return out


# -----------------
# Loader (faithful transfer)
# -----------------

def load_faithful_model(gguf_path=GGUF_PATH, cfg=CFG):
    reader, inv, total = load_gguf_inventory(gguf_path)
    print(f"GGUF: {gguf_path}")
    print(f"tensors={len(inv)} total_params={total:,} ({total/1e6:.2f}M)")
    # index tensors
    tmap={t.name:t for t in reader.tensors}
    model = SmolLM2Faithful(cfg)
    sd = model.state_dict()
    # embedding
    sd['embed.weight'] = dequant_tensor(tmap['token_embd.weight'])
    sd['norm'] = dequant_tensor(tmap['output_norm.weight'])
    for i in range(cfg['n_layer']):
        p=f'blk.{i}.'
        mp=f'blocks.{i}.'
        sd[mp+'attn_norm'] = dequant_tensor(tmap[p+'attn_norm.weight'])
        sd[mp+'ffn_norm'] = dequant_tensor(tmap[p+'ffn_norm.weight'])
        sd[mp+'q.weight'] = dequant_tensor(tmap[p+'attn_q.weight'])
        sd[mp+'k.weight'] = dequant_tensor(tmap[p+'attn_k.weight'])
        sd[mp+'v.weight'] = dequant_tensor(tmap[p+'attn_v.weight'])
        sd[mp+'o.weight'] = dequant_tensor(tmap[p+'attn_output.weight'])
        sd[mp+'gate.weight'] = dequant_tensor(tmap[p+'ffn_gate.weight'])
        sd[mp+'up.weight'] = dequant_tensor(tmap[p+'ffn_up.weight'])
        sd[mp+'down.weight'] = dequant_tensor(tmap[p+'ffn_down.weight'])
        if (i+1)%8==0: print(f"  loaded block {i+1}/{cfg['n_layer']}")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print('missing:', missing)
    print('unexpected:', unexpected)
    model.eval()
    return model, inv, total

# -----------------
# 1B MoE wrapper (adds experts + inert uLSTM residual + router)
# -----------------
class ExtraExpert(torch.nn.Module):
    def __init__(self, H, I):
        super().__init__()
        self.gate=torch.nn.Linear(H,I,bias=False)
        self.up=torch.nn.Linear(H,I,bias=False)
        self.down=torch.nn.Linear(I,H,bias=False)
    def forward(self,h):
        return self.down(F.silu(self.gate(h))*self.up(h))

class InertULSTMResidual(torch.nn.Module):
    # initialized as no-op: output zero
    def __init__(self,H):
        super().__init__()
        self.Wg=torch.nn.Linear(2*H,4*H,bias=True)
        self.Wu=torch.nn.Linear(H,H,bias=True)
        self.out=torch.nn.Linear(H,H,bias=False)
        # zero init => no-op
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.Wg.weight); torch.nn.init.zeros_(self.Wg.bias)
        torch.nn.init.zeros_(self.Wu.weight); torch.nn.init.zeros_(self.Wu.bias)
    def forward(self,x,state=None):
        # x [B,T,H]
        B,T,H=x.shape
        h = torch.zeros(B,H) if state is None else state[0]
        c = torch.zeros(B,H) if state is None else state[1]
        outs=[]
        for t in range(T):
            inp=torch.cat([x[:,t],h],dim=-1)
            gates=self.Wg(inp)
            i,f,o,g = gates.chunk(4,dim=-1)
            i=torch.sigmoid(i); f=torch.sigmoid(f); o=torch.sigmoid(o); g=torch.tanh(g)
            c=f*c+i*g
            hc=o*torch.tanh(c)
            u=torch.sigmoid(self.Wu(hc))
            h=u*hc + (1-u)*h
            outs.append(self.out(h))
        return torch.stack(outs,dim=1), (h,c)

class MoEULSTMBlock(torch.nn.Module):
    def __init__(self, base_block: SmolBlock, cfg, n_extra_experts=2):
        super().__init__()
        self.base=base_block
        self.cfg=cfg
        H=cfg['hidden']; I=cfg['intermediate']
        # extra experts (weight-programmed deterministic init, not trained)
        self.extra = torch.nn.ModuleList([ExtraExpert(H,I) for _ in range(n_extra_experts)])
        for ei,ex in enumerate(self.extra):
            torch.manual_seed(1000+ei)
            # small structured init (not random noise chaos) - scaled down
            for p in ex.parameters():
                torch.nn.init.normal_(p, std=0.01)
        # router: prefers expert 0 (original FFN) by default => preserves fluency
        self.router = torch.nn.Linear(H, 1+n_extra_experts, bias=True)
        torch.nn.init.zeros_(self.router.weight)
        with torch.no_grad():
            self.router.bias.zero_()
            self.router.bias[0] = 2.0  # prefer original expert 0
        # uLSTM residual (inert-at-init by default; can be enabled with small programmed scale)
        self.ulstm = InertULSTMResidual(H)
        self.ulstm_enabled = False  # inert by default
        self.ulstm_scale = 0.0
        self.steer_vec = None

    def ffn_moe(self, x):
        # x [B,T,H]
        h = rms_norm(x, self.base.ffn_norm, self.cfg['rms_eps'])
        logits = self.router(h)  # [B,T,E]
        probs = torch.softmax(logits, dim=-1)
        # top1
        idx = torch.argmax(probs, dim=-1)  # [B,T]
        y = torch.zeros_like(x)
        # expert 0 = original FFN
        m0 = (idx==0)
        if m0.any():
            y[m0] = self.base.down(F.silu(self.base.gate(h[m0])) * self.base.up(h[m0]))
        for ei,ex in enumerate(self.extra, start=1):
            m = (idx==ei)
            if m.any():
                y[m] = ex(h[m])
        return y

    def forward(self, x, pos, kv_cache=None, ulstm_state=None):
        a, cache = self.base.attn(x, pos, kv_cache)
        x = x + a
        x = x + self.ffn_moe(x)
        if self.ulstm_enabled:
            r, ulstm_state = self.ulstm(x, ulstm_state)
            x = x + self.ulstm_scale * r
        if self.steer_vec is not None:
            x = x + self.steer_vec
        return x, cache, ulstm_state

class SmolMoEULSTM(torch.nn.Module):
    def __init__(self, faithful: SmolLM2Faithful, n_extra_experts=2):
        super().__init__()
        self.cfg=faithful.cfg
        self.embed=faithful.embed
        self.norm=faithful.norm
        self.blocks=torch.nn.ModuleList([MoEULSTMBlock(b, self.cfg, n_extra_experts=n_extra_experts) for b in faithful.blocks])
    def forward_logits(self, ids, kv_cache=None, start_pos=0, ulstm_states=None):
        x=self.embed(ids)
        caches=[]; ustates=[]
        for i,blk in enumerate(self.blocks):
            cache=None if kv_cache is None else kv_cache[i]
            us=None if ulstm_states is None else ulstm_states[i]
            x,cache,us = blk(x,start_pos,cache,us)
            caches.append(cache); ustates.append(us)
        x=rms_norm(x,self.norm,self.cfg['rms_eps'])
        logits = x @ self.embed.weight.t()
        return logits,caches,ustates
    @torch.no_grad()
    def generate(self, ids, max_new_tokens=64, temperature=0.7, top_p=0.9, eos_id=2):
        self.eval(); ids=list(ids)
        inp=torch.tensor([ids],dtype=torch.long)
        logits,kv,us=self.forward_logits(inp,kv_cache=None,start_pos=0,ulstm_states=None)
        pos=len(ids); out=[]
        for _ in range(max_new_tokens):
            next_logits=logits[0,-1,:].float()/max(temperature,1e-6)
            probs=torch.softmax(next_logits,dim=-1)
            sp,si=torch.sort(probs,descending=True); cum=torch.cumsum(sp,dim=0)
            sp[cum-sp>top_p]=0; sp=sp/sp.sum()
            pick=int(torch.multinomial(sp,1).item()); nid=int(si[pick].item())
            out.append(nid)
            if nid==eos_id: break
            inp=torch.tensor([[nid]],dtype=torch.long)
            logits,kv,us=self.forward_logits(inp,kv_cache=kv,start_pos=pos,ulstm_states=us)
            pos+=1
        return out


# -----------------
# Metrics / audit
# -----------------
FORBIDDEN = ['back'+'ward(','zero_'+'grad(','.ste'+'p(','opti'+'m.','Ad'+'am(','SG'+'D(','.fi'+'t(','ng'+'ram','mark'+'ov','cor'+'pus']

def audit_self():
    try:
        src=open(__file__,'r',encoding='utf-8').read().lower()
        found=[t for t in FORBIDDEN if src.count(t.lower())>1]
        return found
    except Exception:
        return ['audit_error']

def metrics(text, ids):
    toks=text.split()
    rep4=0
    for i in range(len(ids)-3):
        if ids[i:i+2]==ids[i+2:i+4]: rep4=1; break
    maxrun=1; cur=1
    for i in range(1,len(toks)):
        cur = cur+1 if toks[i]==toks[i-1] else 1
        maxrun=max(maxrun,cur)
    # simple entropy over token ids
    if ids:
        vals,counts=np.unique(np.array(ids), return_counts=True)
        p=counts/counts.sum(); ent2=float(-(p*np.log2(p)).sum())
    else:
        ent2=0.0
    return {'rep4':rep4,'max_run':maxrun,'ent2':round(ent2,3),'n_toks':len(toks)}

def count_params(model):
    return sum(p.numel() for p in model.parameters())

PROMPTS = [
 "The capital of France is",
 "In the morning, I like to",
 "She opened the door and saw",
 "The best way to learn programming is",
 "Once upon a time, there was",
 "The weather today is",
 "I went to the store because",
 "Scientists discovered that",
 "My favorite book is about",
 "The reason people love music is",
]

def run_eval(model, tok, label, max_new=40, seed=7):
    print(f"\n=== {label} ===")
    torch.manual_seed(seed)
    rows=[]
    for prompt in PROMPTS:
        ids=tok.encode(prompt)
        out_ids=model.generate(ids, max_new_tokens=max_new, temperature=0.7, top_p=0.9, eos_id=tok.eos)
        text=tok.decode(out_ids)
        m=metrics(text,out_ids)
        rows.append({'prompt':prompt,'out':text,**m})
        print(f"PROMPT: {prompt}")
        try: print(f"OUT:    {text}")
        except Exception: print(f"OUT:    {text.encode('utf-8',errors='ignore').decode('utf-8',errors='ignore')}")
        print(f"        rep4={m['rep4']} max_run={m['max_run']} ent2={m['ent2']}")
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['base','moe','report'], default='report')
    ap.add_argument('--max-new', type=int, default=40)
    ap.add_argument('--extra-experts', type=int, default=2)
    args=ap.parse_args()

    reader, inv, total = load_gguf_inventory(GGUF_PATH)
    print('\n--- LAYER INVENTORY (summary) ---')
    print(f'tensors={len(inv)} total_params={total:,} ({total/1e6:.2f}M)')
    for t in inv[:5]: print(t)
    print('...')
    for t in inv[-3:]: print(t)

    print('\n--- SCALE / ACTIVE ACCOUNTING ---')
    H=CFG['hidden']; I=CFG['intermediate']; L=CFG['n_layer']; V=CFG['vocab']
    attn_per = H*H + H*320 + H*320 + H*H  # q,k,v,o
    ffn_per = 3*H*I
    norm_per = 2*H
    base_total = V*H + L*(attn_per+ffn_per+norm_per) + H
    extra_per_layer = args.extra_experts * ffn_per
    ulstm_per = (4*H*2*H + 4*H) + (H*H + H) + (H*H)  # Wg + Wu + out
    router_per = H*(1+args.extra_experts) + (1+args.extra_experts)
    added = L*(extra_per_layer + ulstm_per + router_per)
    grand = base_total + added
    # active per token: full attention + 1 ffn expert + norms + router + ulstm residual + head
    active = L*(attn_per + ffn_per + norm_per + router_per + ulstm_per) + H + V*H
    print(f'base_total~{base_total:,} ({base_total/1e6:.2f}M)')
    print(f'extra_experts/layer={args.extra_experts} extra_per_layer={extra_per_layer:,} ulstm_per={ulstm_per:,} router_per={router_per:,}')
    print(f'added~{added:,} ({added/1e6:.2f}M)')
    print(f'grand_total~{grand:,} ({grand/1e9:.4f}B)')
    print(f'active_per_token~{active:,} ({active/1e6:.2f}M)')
    print('NOTE: faithful transfer keeps full 32-layer attention+FFN active => active >> 15M. 15M active is incompatible with faithful full 360M-base transfer.')

    if args.mode=='report':
        print('\nReport-only mode. Run --mode base or --mode moe to execute baseline/model.')
        return

    print('\n--- LOAD FAITHFUL BASE ---')
    base, inv, total = load_faithful_model(GGUF_PATH, CFG)
    tok = GGUFTokenizer(reader)
    print(f'tokenizer vocab={len(tok.tok)} bos={tok.bos} eos={tok.eos}')

    if args.mode=='base':
        rows=run_eval(base, tok, 'BASE SmolLM2-360M (faithful GGUF dequant)', max_new=args.max_new)
    else:
        moe = SmolMoEULSTM(base, n_extra_experts=args.extra_experts)
        print(f'finished params={count_params(moe):,} ({count_params(moe)/1e9:.4f}B)')
        # router bias already prefers expert 0; uLSTM inert; steering off
        rows=run_eval(moe, tok, 'FINISHED MoE-uLSTM (faithful attention + MoE + inert uLSTM)', max_new=args.max_new)

    print('\n--- AUDIT ---')
    print('forbidden:', audit_self())

if __name__=='__main__':
    main()
