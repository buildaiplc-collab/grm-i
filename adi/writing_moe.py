import re, random, json, sys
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

    def plan_expert(self, topic, mode):
        if mode=='story':
            return {
                'mode':'story','topic':topic,
                'arc':['setup','conflict','turning point','resolution'],
                'characters':['protagonist','supporting character'],
                'setting':'a vivid place connected to '+topic
            }
        return {
            'mode':'essay','topic':topic,
            'thesis': f"{topic} matters because it shapes outcomes, choices, and understanding.",
            'points':[f'Background and meaning of {topic}', f'Key challenges and evidence around {topic}', f'Implications and practical direction for {topic}']
        }

    def essay_expert(self, topic, plan):
        thesis=plan['thesis']; pts=plan['points']
        intro = f"{topic.capitalize()} is an important subject. {thesis} By examining it clearly, we can better understand its value and impact."
        body=[]
        for i,p in enumerate(pts,1):
            body.append(f"{p}. This point shows how {topic} affects real decisions and outcomes. A clear example is when people apply this idea in practice and see measurable change. Understanding this helps explain why {topic} cannot be ignored.")
        conclusion = f"In conclusion, {topic} remains significant. {thesis} With thoughtful action and clear understanding, {topic} can lead to better results."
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
        return {'mode':mode,'topic':topic,'plan':plan,'text':text}

def load_writing_moe():
    return ADIWritingMoE()

if __name__=='__main__':
    prompt = " ".join(sys.argv[1:]) if len(sys.argv)>1 else "essay about discipline"
    m=load_writing_moe()
    out=m.generate(prompt)
    print(out['text'])
