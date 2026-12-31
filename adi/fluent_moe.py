import re
import torch, torch.nn as nn

class WSPExpert(nn.Module):
    def __init__(self,name,fn): super().__init__(); self.name=name; self.fn=fn; self.w=nn.Parameter(torch.tensor([1.0]))
    def forward(self,*a,**k): return self.fn(*a,**k)

class ADIFluentMoE(nn.Module):
    """WSP-routed fluency MoE (rule-based)."""
    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleDict({
            'clean': WSPExpert('clean', self.clean_expert),
            'transition': WSPExpert('transition', self.transition_expert),
            'repeat': WSPExpert('repeat', self.repeat_expert),
        })

    def clean_expert(self, text):
        text=re.sub(r'\s+([.,!?])', r'\1', text)
        text=re.sub(r'[ \t]+',' ',text)
        text=re.sub(r'\n{3,}','\n\n',text)
        return text.strip()

    def repeat_expert(self, text, topic):
        paras=[p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
        out=[]
        for p in paras:
            count=0
            def repl(m):
                nonlocal count
                count+=1
                if count==1: return m.group(0)
                return 'it' if count%2==0 else 'this subject'
            p2=re.sub(re.escape(topic), repl, p, flags=re.I)
            out.append(p2)
        return "\n\n".join(out)

    def transition_expert(self, text):
        paras=[p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
        trans=['Moreover,','However,','At the same time,','For this reason,','Ultimately,']
        out=[]
        for i,p in enumerate(paras):
            if i>0 and i < len(paras)-1:
                if not re.match(r'^(Moreover|However|As a result|In addition|For example|In conclusion|Ultimately|At the same time)', p):
                    p = trans[(i-1) % len(trans)] + ' ' + p[0].lower()+p[1:]
            out.append(p)
        return "\n\n".join(out)

    def polish(self, text, topic='this topic'):
        text=self.experts['clean'].forward(text)
        text=self.experts['repeat'].forward(text, topic)
        text=self.experts['transition'].forward(text)
        text=self.experts['clean'].forward(text)
        return text

def load_fluent_moe():
    return ADIFluentMoE()
