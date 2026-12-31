import re, random, json, sys
try:
    from adi.fluent_moe import ADIFluentMoE
except Exception:
    ADIFluentMoE=None
import torch, torch.nn as nn

class WSPExpert(nn.Module):
    def __init__(self, name, fn):
        super().__init__(); self.name=name; self.fn=fn; self.w=nn.Parameter(torch.tensor([1.0]))
    def forward(self, *a, **k): return self.fn(*a, **k)

class ADIWritingMoE(nn.Module):
    """WSP-routed writing MoE (no external LLM). Compressed multi-task experts for essay/story."""
    def __init__(self):
        super().__init__()
        self.memory = {}
        self.experts = nn.ModuleDict({
            'plan': WSPExpert('plan', self.plan_expert),        # outline/arc
            'essay': WSPExpert('essay', self.essay_expert),     # intro/body/conclusion
            'story': WSPExpert('story', self.story_expert),     # scene/character/arc
            'style': WSPExpert('style', self.style_expert),     # tone/clean
        })

    def route(self, prompt):
        p=prompt.lower()
        if any(w in p for w in ['story','tale','once upon','character','scene','fiction']): return 'story'
        return 'essay'

    def _topic(self, prompt):
        t = prompt.strip()
        t = re.sub(r'^(write|make|create|give me)\s+','', t, flags=re.I)
        t = re.sub(r'^(an?|the)\s+','', t, flags=re.I)
        t = re.sub(r'^(essay|story|tale)\s+','', t, flags=re.I)
        t = re.sub(r'^(about|on)\s+','', t, flags=re.I)
        t = t.strip().rstrip('.!?')
        return t or prompt.strip()

    def _essay_type(self, topic):
        t=topic.lower()
        if any(w in t for w in ['vs','versus','compare','difference','similar']):
            return 'compare'
        if any(w in t for w in ['should','why','agree','disagree','argue','opinion']):
            return 'argumentative'
        if any(w in t for w in ['how','process','steps','guide']):
            return 'process'
        return 'expository'

    def plan_expert(self, topic, mode):
        if mode=='story':
            return {
                'mode':'story','topic':topic,
                'arc':['setup','conflict','turning point','resolution'],
                'characters':['protagonist','supporting character'],
                'setting':'a vivid place connected to '+topic
            }
        etype=self._essay_type(topic)
        if etype=='compare':
            a,b = (topic.split(' vs ')[0], topic.split(' vs ')[1]) if ' vs ' in topic.lower() else (topic, 'its alternative')
            points=[f'Similarities between {a} and {b}', f'Differences between {a} and {b}', f'Which is more effective and why']
        elif etype=='argumentative':
            points=[f'Main argument supporting {topic}', f'Counterargument and rebuttal about {topic}', f'Why the position on {topic} is strongest']
        elif etype=='process':
            points=[f'Key steps involved in {topic}', f'Common mistakes and how to avoid them', f'How to evaluate success in {topic}']
        else:
            points=[f'Meaning and importance of {topic}', f'Causes/effects and evidence around {topic}', f'Practical implications of {topic}']
        thesis=f"{topic.capitalize()} is significant because it influences decisions, outcomes, and future progress."
        return {'mode':'essay','topic':topic,'type':etype,'thesis':thesis,'points':points}

    def _sent(self, pattern, **kw):
        s=pattern.format(**kw)
        s=s[0].upper()+s[1:] if s else s
        s=re.sub(r'\s+',' ',s).strip()
        if not s.endswith(('.', '!', '?')): s+='.'
        return s

    def essay_expert(self, topic, plan):
        thesis=plan['thesis']; pts=plan['points']; etype=plan.get('type','expository')
        T=topic.strip()
        Tcap=T[:1].upper()+T[1:]
        pron='it'  # pronoun pattern
        hooks={
            'expository': [f"{Tcap} shapes everyday life more than most people realize.", f"At first glance, {T} may seem simple, but its influence runs deeper."],
            'argumentative': [f"People often disagree about {T}, yet the issue matters too much to ignore.", f"The debate around {T} is not just theoretical; it affects real choices."],
            'compare': [f"When we compare {T}, the real differences become clearer.", f"{Tcap} can be understood better by looking at both sides carefully."],
            'process': [f"To understand {T}, it helps to follow a clear process.", f"{Tcap} becomes much easier when it is approached step by step."]
        }
        trans=['Moreover,','However,','As a result,','In practice,','For this reason,']
        intro = " ".join([hooks.get(etype,hooks['expository'])[0], hooks.get(etype,hooks['expository'])[1], self._sent("{thesis}", thesis=thesis)])
        body=[]
        for i,p in enumerate(pts):
            a = self._sent("{p}", p=p)
            b = self._sent("{tr} {t} influences how people think, act, and make decisions", tr=trans[i%len(trans)], t=T)
            c = self._sent("For example, when someone pays attention to {t}, {pron} can lead to clearer outcomes and fewer avoidable mistakes", t=T, pron=pron)
            d = self._sent("This shows that {t} is not just an abstract idea but something with real consequences", t=T)
            body.append(" ".join([a,b,c,d]))
        conclusion = " ".join([
            self._sent("In conclusion, {t} remains important because it affects both understanding and action", t=T),
            self._sent("{thesis}", thesis=thesis),
            self._sent("When people approach {t} with care and good judgment, they are more likely to get better results", t=T)
        ])
        return intro + "\n\n" + "\n\n".join(body) + "\n\n" + conclusion

    def story_expert(self, topic, plan):
        t=topic
        setup = f"Once, in {plan['setting']}, a young protagonist cared deeply about {t}. Every day felt ordinary, but a quiet question about {t} would not leave."
        conflict = f"One day, a real problem appeared. {t.capitalize()} was no longer just an idea; it tested everyone around them. The protagonist doubted they were ready."
        turn = f"With help from a supporting character, the protagonist faced the challenge. They learned that {t} required courage, patience, and a difficult choice."
        resolution = f"In the end, the choice changed everything. The problem was not solved perfectly, but {t} became a source of growth. The protagonist understood that {t} was not just a word, but a path forward."
        return "\n\n".join([setup,conflict,turn,resolution])

    def style_expert(self, text):
        text=re.sub(r'\s+\n','\n',text).strip()
        text=re.sub(r'\n{3,}','\n\n',text)
        return text

    def generate(self, prompt):
        mode=self.route(prompt)
        topic=self._topic(prompt)
        plan=self.experts['plan'].forward(topic, mode)
        if mode=='story':
            text=self.experts['story'].forward(topic, plan)
        else:
            text=self.experts['essay'].forward(topic, plan)
        text=self.experts['style'].forward(text)
        if ADIFluentMoE is not None:
            try:
                text = ADIFluentMoE().polish(text, topic)
            except Exception:
                pass
        return {'mode':mode,'topic':topic,'plan':plan,'text':text}

def load_writing_moe():
    return ADIWritingMoE()

if __name__=='__main__':
    prompt = " ".join(sys.argv[1:]) if len(sys.argv)>1 else "essay about discipline"
    m=load_writing_moe()
    out=m.generate(prompt)
    print(out['text'])
