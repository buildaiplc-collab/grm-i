
import torch, os, math, os as _os
from gguf import GGUFReader
from grmi.smol360m_faithful_moe import load_faithful_model, GGUF_PATH, CFG, GGUFTokenizer, rms_norm
import torch.nn as nn, torch.nn.functional as F

class ULSTMMixer(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.ln = nn.LayerNorm(H)
        self.Wg = nn.Linear(2*H, 4*H)
        self.Wu = nn.Linear(H, H)
        self.out = nn.Linear(H, H)
    def forward_step(self, x_t, h, c):
        # x_t [B,H]
        z = self.ln(x_t)
        inp=torch.cat([z,h],dim=-1)
        i,f,o,g = self.Wg(inp).chunk(4,dim=-1)
        i=torch.sigmoid(i); f=torch.sigmoid(f); o=torch.sigmoid(o); g=torch.tanh(g)
        c=f*c + i*g
        hc=o*torch.tanh(c)
        u=torch.sigmoid(self.Wu(hc))
        h=u*hc + (1-u)*h
        return self.out(h), h, c

@torch.no_grad()
def generate(model, tok, attn_mixers, ffn_mixers, prompt, max_new=30, use_original_ffn_layers=None, use_original_attn_layers=None):
    ids = tok.encode(prompt)
    B=1; H=CFG['hidden']
    use_original_ffn_layers=set(use_original_ffn_layers or [])
    use_original_attn_layers=set(use_original_attn_layers or [])
    state_attn={i:(torch.zeros(B,H),torch.zeros(B,H)) for i in attn_mixers}
    state_ffn ={i:(torch.zeros(B,H),torch.zeros(B,H)) for i in ffn_mixers}
    kv_cache=[None]*len(model.blocks)
    def step_token(tok_id, pos):
        x = model.embed(torch.tensor([[tok_id]],dtype=torch.long))[:,0,:] # [B,H]
        for li in range(len(model.blocks)):
            blk=model.blocks[li]
            residual=x
            # compute original attn when needed (for fallback or blend)
            need_orig = (li in use_original_attn_layers) or (li in attn_mixers)
            if need_orig:
                inp = x.unsqueeze(1)
                a, kv_cache[li] = blk.attn(inp, pos, kv_cache[li])
                orig_attn = a[:,0,:]
            if li in attn_mixers and li not in use_original_attn_layers:
                h,c=state_attn[li]
                y,h,c = attn_mixers[li].forward_step(residual, h,c)
                state_attn[li]=(h,c)
                alpha = 0.5  # half-half
                attn_out = alpha*orig_attn + (1-alpha)*y * attn_gain.get(li,1.0)
            else:
                attn_out = orig_attn
            x = residual + attn_out
            residual2=x
            h2=rms_norm(x, blk.ffn_norm, CFG['rms_eps'])
            if li in ffn_mixers and li not in use_original_ffn_layers:
                h,c=state_ffn[li]
                y,h,c = ffn_mixers[li].forward_step(h2,h,c)
                state_ffn[li]=(h,c)
                mlp_out=y
            else:
                mlp_out = blk.down(F.silu(blk.gate(h2)) * blk.up(h2))
            x = residual2 + mlp_out
        x = rms_norm(x, model.norm, CFG['rms_eps'])
        logits = x @ model.embed.weight.t()
        return logits
    logits=None
    for pos,tid in enumerate(ids):
        logits = step_token(tid, pos)
    out_ids=[]
    seen = set(ids)
    for i in range(max_new):
        l = logits[0,:].clone()
        # repetition penalty (WSP/generation rule)
        for tid in set(out_ids[-20:]):
            if l[tid] > 0: l[tid] /= 1.2
            else: l[tid] *= 1.2
        # block immediate 3-gram repeat
        if len(out_ids) >= 4:
            last2 = tuple(out_ids[-2:])
            bad = set()
            for j in range(len(out_ids)-2):
                if tuple(out_ids[j:j+2]) == last2:
                    bad.add(out_ids[j+2])
            for tid in bad: l[tid] = -1e9
        nid = int(torch.argmax(l).item())
        out_ids.append(nid)
        if nid == tok.eos: break
        logits = step_token(nid, len(ids)+i)
    return tok.decode(out_ids)

# load
reader = GGUFReader(GGUF_PATH)
base, inv, total = load_faithful_model(GGUF_PATH, CFG)
tok = GGUFTokenizer(reader)
obj = torch.load(r'C:\Users\ola\Downloads\ulstm_replace_attn.zip', map_location='cpu')
cfg=obj.get('config',{}); losses=cfg.get('losses',{})
# WSP: Replace ATTENTION with uLSTM where fit is good; fallback bad attn to original.
# Keep FFN original (user request).
THR_ATTN = float(os.environ.get('THR_ATTN','0.05'))
bad_attn=[]; bad_ffn=list(range(32))  # keep all FFN original
attn_gain={}
for k,v in losses.items():
    layer,kind=k.split('_')
    if kind=='attn':
        lv=float(v)
        if (not math.isfinite(lv)) or lv > THR_ATTN:
            bad_attn.append(int(layer))
        else:
            # WSP: confidence gain from fit quality
            attn_gain[int(layer)] = max(0.6, min(1.0, 1.0 - (lv/THR_ATTN)*0.25))
bad_attn=sorted(set(bad_attn))
print('WSP fallback bad attn (use original attention):', bad_attn)
print('FFN: original for all layers')
print('WSP attn gains:', {k:round(v,3) for k,v in list(attn_gain.items())[:6]}, '...')

attn_mixers={}; ffn_mixers={}
H=CFG['hidden']
for i in range(32):
    k=f'layer_{i}';
    if k in obj and i not in bad_attn:
        m=ULSTMMixer(H); m.load_state_dict(obj[k]); m.eval(); attn_mixers[i]=m
print('loaded mixers attn=',len(attn_mixers),'ffn=0 (all original)')

prompts=[
"<|im_start|>user\nHello, who are you?<|im_end|>\n<|im_start|>assistant\n",
"<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n",
"<|im_start|>user\nWrite a short email to a client about a project delay.<|im_end|>\n<|im_start|>assistant\n",
"<|im_start|>user\nCan you help me plan my day?<|im_end|>\n<|im_start|>assistant\n",
"<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n",
]
for p in prompts:
    print('PROMPT:',p)
    print('OUT:   ', generate(base,tok,attn_mixers,ffn_mixers,p,max_new=30, use_original_ffn_layers=bad_ffn, use_original_attn_layers=bad_attn))
