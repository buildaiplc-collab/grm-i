import torch, torch.nn as nn
import re, random

def tok(s):
    return re.findall(r"[A-Za-z0-9']+|[.,!?;:]", s.lower())

class TinyEmailNet(nn.Module):
    def __init__(self, vocab, d=128, h=256):
        super().__init__()
        self.vocab=vocab
        self.stoi={w:i for i,w in enumerate(vocab)}
        self.itos={i:w for i,w in enumerate(vocab)}
        self.pad=self.stoi['<pad>']; self.bos=self.stoi['<bos>']; self.eos=self.stoi['<eos>']; self.unk=self.stoi['<unk>']
        self.emb=nn.Embedding(len(vocab), d, padding_idx=self.pad)
        self.rnn=nn.GRU(d, h, batch_first=True)
        self.out=nn.Linear(h, len(vocab))

    def encode(self, s, max_len=64):
        ids=[self.bos]+[self.stoi.get(t,self.unk) for t in tok(s)[:max_len-2]]+[self.eos]
        return ids

    def forward(self, x, h=None):
        e=self.emb(x)
        y,h=self.rnn(e,h)
        return self.out(y), h

    @torch.no_grad()
    def generate(self, prompt, max_new=80, temp=0.8):
        self.eval()
        ids=self.encode(prompt, max_len=64)
        x=torch.tensor([ids])
        logits,h=self.forward(x)
        out=ids[:]
        cur=torch.tensor([[out[-1]]])
        for _ in range(max_new):
            logits,h=self.forward(cur,h)
            p=torch.softmax(logits[0,-1]/max(temp,1e-6), dim=-1)
            nxt=torch.multinomial(p,1).item()
            out.append(nxt); cur=torch.tensor([[nxt]])
            if nxt==self.eos: break
        words=[self.itos[i] for i in out[1:] if i not in (self.pad,self.bos,self.eos)]
        # simple detokenize
        s=" ".join(words)
        s=re.sub(r"\s+([.,!?;:])", r"\1", s)
        # remove prompt echo if present
        pl = " ".join(tok(prompt.lower())).strip()
        if pl and s.startswith(pl):
            s = s[len(pl):].strip()
        s=s.replace('<unk>','').strip()
        return s.strip()
