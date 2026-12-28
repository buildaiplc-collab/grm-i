import json, torch, math
from http.server import BaseHTTPRequestHandler, HTTPServer
from gguf import GGUFReader
from grmi.smol360m_faithful_moe import load_faithful_model, GGUF_PATH, CFG, GGUFTokenizer, rms_norm

def forward_embeds(model, x, kv_cache=None, start_pos=0):
    caches = []
    for i,blk in enumerate(model.blocks):
        cache = None if kv_cache is None else kv_cache[i]
        a, cache = blk.attn(x, start_pos, cache)
        x = x + a
        x = x + blk.ffn_original(x)
        caches.append(cache)
    h = rms_norm(x, model.norm, model.cfg['rms_eps'])
    logits = h @ model.embed.weight.t()
    return logits, caches, h

@torch.no_grad()
def coconut_generate(model, tok, prompt, latent_steps=6, max_new_tokens=120, temperature=0.7, top_p=0.9, alpha=0.8):
    ids = tok.encode(prompt)
    inp = torch.tensor([ids], dtype=torch.long)
    x = model.embed(inp)
    logits, kv, h = forward_embeds(model, x, kv_cache=None, start_pos=0)
    pos = len(ids)
    norms=[]
    for k in range(latent_steps):
        last_h = h[:, -1:, :]
        emb_norm = model.embed.weight.detach().float().norm(dim=1).mean().item()
        h_norm = last_h.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
        latent = last_h * (alpha * emb_norm / h_norm)  # WSP scale/normalize
        norms.append(float(h_norm.squeeze().item()))
        logits, kv, h = forward_embeds(model, latent, kv_cache=kv, start_pos=pos)
        pos += 1
    out=[]
    for _ in range(max_new_tokens):
        next_logits = logits[0,-1,:].float() / max(temperature,1e-6)
        probs = torch.softmax(next_logits, dim=-1)
        sp, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, dim=0); mask = cum - sp > top_p; sp[mask]=0
        s=sp.sum()
        if s<=0: nid=int(torch.argmax(next_logits).item())
        else:
            sp=sp/s; pick=int(torch.multinomial(sp,1).item()); nid=int(si[pick].item())
        out.append(nid)
        if tok.eos is not None and nid==tok.eos: break
        inp=torch.tensor([[nid]],dtype=torch.long); x=model.embed(inp)
        logits,kv,h = forward_embeds(model,x,kv_cache=kv,start_pos=pos); pos+=1
    return tok.decode(out), norms

print('Loading SmolLM2-360M GGUF + Coconut WSP...')
reader=GGUFReader(GGUF_PATH)
base,inv,total=load_faithful_model(GGUF_PATH,CFG)
tok=GGUFTokenizer(reader)
print('Model loaded.')

class H(BaseHTTPRequestHandler):
    def do_POST(self):
        n=int(self.headers.get('Content-Length',0))
        body=self.rfile.read(n).decode('utf-8') if n else '{}'
        try:
            req=json.loads(body)
        except:
            req={}
        prompt=req.get('prompt','Hello')
        # support openai-like messages minimally
        if not prompt and 'messages' in req:
            msgs=req['messages']
            prompt = "\n".join([f"<|im_start|>{m.get('role','user')}\n{m.get('content','')}<|im_end|>" for m in msgs]) + "\n<|im_start|>assistant\n"
        latent_steps=int(req.get('latent_steps',6))
        max_new=int(req.get('max_tokens', req.get('n_predict',120)))
        temp=float(req.get('temperature',0.7))
        top_p=float(req.get('top_p',0.9))
        alpha=float(req.get('alpha',0.8))  # WSP knob
        text,norms=coconut_generate(base,tok,prompt,latent_steps,max_new,temp,top_p,alpha)
        resp={'content':text.strip(),'latent_steps':latent_steps,'alpha':alpha,'latent_norms':[round(x,3) for x in norms],
              'choices':[{'text':text,'message':{'role':'assistant','content':text.strip()}}]}
        data=json.dumps(resp).encode('utf-8')
        self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
    def log_message(self,fmt,*a):
        print(fmt%a)

if __name__=='__main__':
    port=8089
    server=HTTPServer(('127.0.0.1',port),H)
    print(f'Coconut+WSP server on http://127.0.0.1:{port}  (POST JSON: prompt, latent_steps, alpha, max_tokens)')
    server.serve_forever()
