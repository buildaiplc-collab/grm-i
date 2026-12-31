import torch, torch.nn as nn, torch.nn.functional as F, math

class PAdicFeature(nn.Module):
    """p-adic character/ball features for a prime p.
    Trainable Fourier/character relaxation of p-adic ball indicators (adelic UAT-inspired).
    """
    def __init__(self, p, max_r=2, max_m=2):
        super().__init__()
        self.p=p
        ks=[]
        for r in range(1,max_r+1):
            mod = p**r
            for m in range(1,max_m+1):
                ks.append((m/mod))
        self.register_buffer('freqs', torch.tensor(ks, dtype=torch.float32)) # [K]
        self.out_dim = 4 * len(ks) + p + 2

    def forward(self, a,b,cin,da,db):
        s = (a.float()+b.float()+cin.float())
        d = (a.float()-b.float()+cin.float())
        ang_s = 2*math.pi*s.unsqueeze(-1)*self.freqs
        ang_d = 2*math.pi*d.unsqueeze(-1)*self.freqs
        feats=[torch.cos(ang_s), torch.sin(ang_s), torch.cos(ang_d), torch.sin(ang_d)]
        p=self.p
        r = ((a.long()+b.long()+cin.long()) % p)
        feats.append(F.one_hot(r, p).float())
        feats.append((s>=p).float().unsqueeze(-1))
        feats.append((s>=10).float().unsqueeze(-1))
        return torch.cat(feats,-1)

class AdelicMLP(nn.Module):
    """Adelic MLP: real MLP experts gated by p-adic features.
    Inspired by arXiv:2611.35077 (real outputs as real networks gated by p-adic ball indicators;
    Fourier relaxation for trainability).
    """
    def __init__(self, d=64, primes=(2,3,5,10), n_experts=4):
        super().__init__()
        self.primes=primes
        self.padic = nn.ModuleList([PAdicFeature(p, max_r=2, max_m=2) for p in primes])
        p_dim = sum(m.out_dim for m in self.padic)
        self.real_in = nn.Linear(6, d)
        self.padic_in = nn.Linear(p_dim, d)
        self.gate = nn.Linear(p_dim, n_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d+d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
            for _ in range(n_experts)
        ])
        self.pred_carry = nn.Linear(d+d, 2)
        self.refine = nn.Linear(d + 2 + 2, d)
        self.digit = nn.Linear(d,10)
        self.carry = nn.Linear(d,2)
        self.halt  = nn.Linear(d,2)
        self.n_experts=n_experts

    def forward(self,a,b,cin,da,db):
        B,L=a.shape
        af=a.reshape(-1).float(); bf=b.reshape(-1).float(); cf=cin.reshape(-1).float()
        daf=da.reshape(-1).float(); dbf=db.reshape(-1).float()
        pfeats = torch.cat([m(af,bf,cf,daf,dbf) for m in self.padic], -1)
        s=(af+bf+cf)
        real = torch.stack([af/9.0,bf/9.0,cf,daf,dbf,s/19.0], -1)
        x_real = torch.tanh(self.real_in(real))
        x_padic = torch.tanh(self.padic_in(pfeats))
        x = torch.cat([x_real, x_padic], -1)
        gw = torch.softmax(self.gate(pfeats), -1)
        expert_outs = torch.stack([ex(x) for ex in self.experts], dim=1)
        h = (gw.unsqueeze(-1)*expert_outs).sum(1)
        pred = self.pred_carry(torch.cat([x_padic, x_real], -1))
        provisional = torch.softmax(self.carry(h), -1)
        pe = provisional - torch.softmax(pred, -1)
        h = h + torch.tanh(self.refine(torch.cat([h, provisional, pe], -1)))
        return (self.digit(h).view(B,L,10), self.carry(h).view(B,L,2), self.halt(h).view(B,L,2),
                pred.view(B,L,2), gw.view(B,L,-1))

    @torch.no_grad()
    def solve_addition(self, a:int, b:int, max_steps:int=12):
        A=[(abs(a)//(10**i))%10 for i in range(max_steps)]
        B=[(abs(b)//(10**i))%10 for i in range(max_steps)]
        cin=0; out=[]; trace=[]
        for i in range(max_steps):
            da=1 if all(x==0 for x in A[i+1:]) else 0
            db=1 if all(x==0 for x in B[i+1:]) else 0
            dl,cl,hl,pc,w=self.forward(torch.tensor([[A[i]]]),torch.tensor([[B[i]]]),torch.tensor([[cin]]),torch.tensor([[da]]),torch.tensor([[db]]))
            d=int(dl.argmax()); cout=int(cl.argmax()); halt=int(hl.argmax())
            trace.append({'i':i,'a':A[i],'b':B[i],'cin':cin,'out':d,'cout':cout,'halt':halt,'gate':w[0,0].tolist()})
            out.append(d); cin=cout
            if halt==1: break
        pred=sum(out[i]*10**i for i in range(len(out)))
        return {'a':a,'b':b,'pred':pred,'true':a+b,'correct':pred==a+b,'trace':trace}
