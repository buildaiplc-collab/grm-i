import re, json, sys
from pathlib import Path
import torch

# HDC helpers
DIM=2048
def _seed(tok):
    h=2166136261
    for c in tok: h=(h ^ ord(c))*16777619 & 0xffffffff
    return h

def hv_token(tok):
    g=torch.Generator(); g.manual_seed(_seed(tok.lower()))
    return torch.sign(torch.randn(DIM, generator=g))

def hv_text(text, n=3):
    toks=re.findall(r"[a-z0-9']+", text.lower())
    vecs=[]
    for t in toks:
        vecs.append(hv_token(t))
    for i in range(len(toks)-n+1):
        ng=" ".join(toks[i:i+n])
        vecs.append(hv_token(ng))
    if not vecs: return torch.zeros(DIM)
    v=torch.stack(vecs).sum(0)
    return torch.sign(v) + (v==0).float()

def cos(a,b):
    return float((a*b).mean())

class ADIGeneralMoE:
    """Mixed MoE: HDC router -> math/email/writing/general(SmolLM) experts."""
    def __init__(self, smol_path=None):
        self.smol_path = smol_path or r"C:\Users\ola\downloads\GRM-H-platonic-kaggle\model\SmolLM2-360M-Instruct-Q4_K_M.gguf"
        self.llm = None
        # domain prototypes
        self.protos = {
            'math': hv_text('math solve equation algebra derivative integral matrix add subtract multiply divide sqrt limit calculus probability numbers'),
            'email': hv_text('email write to dear subject follow up apology thank you application request regards hello'),
            'writing': hv_text('essay story write about narrative introduction conclusion paragraph character plot creative'),
        }
        # lazy experts
        self.math=None; self.email=None; self.writing=None

    def _load_math(self):
        if self.math is None:
            from adi.complex_moe import ADIComplexMoE
            self.math=ADIComplexMoE()
        return self.math

    def _load_email(self):
        if self.email is None:
            from adi.email_moe import load_email_moe
            self.email=load_email_moe()
        return self.email

    def _load_writing(self):
        if self.writing is None:
            from adi.writing_moe import load_writing_moe
            self.writing=load_writing_moe()
        return self.writing

    def _load_llm(self):
        if self.llm is None:
            from llama_cpp import Llama
            self.llm = Llama(model_path=self.smol_path, n_ctx=1024, verbose=False)
        return self.llm

    def route(self, prompt):
        p=prompt.lower()
        # strong rules + HDC
        if any(w in p for w in ['email','subject:','dear ','follow up','apology to']):
            return 'email', 1.0
        if any(w in p for w in ['essay','story','poem','paragraph about','write about']):
            return 'writing', 1.0
        if re.search(r'[0-9].*[+\-*/^=]|solve|deriv|integral|sqrt|lim |det2|matmul|mean\(|std\(|var\(', p):
            return 'math', 1.0
        if 'write to' in p and any(w in p for w in ['email','message','letter']):
            return 'email', 1.0
        q=hv_text(prompt)
        scores={k:cos(q,v) for k,v in self.protos.items()}
        best=max(scores, key=scores.get)
        second=sorted(scores.values(), reverse=True)[1]
        # require clear margin for HDC route; else general LM
        if scores[best] > 0.08 and (scores[best]-second) > 0.01:
            if best=='email' and not any(w in p for w in ['email','mail','subject','dear','follow','apolog','thank','regards','application','request']):
                return 'general', scores[best]
            return best, scores[best]
        return 'general', scores[best]

    def generate(self, prompt, max_tokens=180):
        expert, score = self.route(prompt)
        if expert=='math':
            r=self._load_math().solve(prompt)
            text = str(r.get('result'))
            return {'expert':'math','route_score':score,'text':text,'detail':r}
        if expert=='email':
            r=self._load_email().generate(prompt)
            return {'expert':'email','route_score':score,'text':r['text'],'detail':r}
        if expert=='writing':
            r=self._load_writing().generate(prompt)
            return {'expert':'writing','route_score':score,'text':r['text'],'detail':r}
        # general via SmolLM
        llm=self._load_llm()
        out=llm.create_chat_completion(messages=[
            {"role":"system","content":"You are a helpful assistant. Be clear and concise."},
            {"role":"user","content":prompt}
        ], max_tokens=max_tokens, temperature=0.7)
        text=out['choices'][0]['message']['content'].strip()
        return {'expert':'general_smolLM','route_score':score,'text':text,'detail':None}

if __name__=='__main__':
    prompt=" ".join(sys.argv[1:]) if len(sys.argv)>1 else "What is gravity?"
    m=ADIGeneralMoE()
    out=m.generate(prompt)
    print(out['expert'], out['route_score'])
    print(out['text'])
