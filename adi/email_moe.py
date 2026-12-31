import re, sys, json
import torch, torch.nn as nn
try:
    from adi.email_neural_expert import NeuralEmailExpert
except Exception:
    NeuralEmailExpert = None

class WSPExpert(nn.Module):
    def __init__(self,name,fn): super().__init__(); self.name=name; self.fn=fn; self.w=nn.Parameter(torch.tensor([1.0]))
    def forward(self,*a,**k): return self.fn(*a,**k)

class ADIEmailMoE(nn.Module):
    """WSP-routed email MoE (compressed multi-task experts)."""
    def __init__(self):
        super().__init__()
        self.neural = None
        if NeuralEmailExpert is not None:
            try:
                self.neural = NeuralEmailExpert()
            except Exception:
                self.neural = None
        self.experts = nn.ModuleDict({
            'plan': WSPExpert('plan', self.plan_expert),
            'compose': WSPExpert('compose', self.compose_expert),
            'style': WSPExpert('style', self.style_expert),
            'neural_compose': WSPExpert('neural_compose', self.neural_compose_expert),
            'slot_fix': WSPExpert('slot_fix', self.slot_fix_expert),
        })

    def route(self, prompt):
        p=prompt.lower()
        if any(w in p for w in ['apolog','sorry']): return 'apology'
        if any(w in p for w in ['follow up','follow-up','checking in']): return 'followup'
        if any(w in p for w in ['thank','appreciate','grateful']): return 'thanks'
        if any(w in p for w in ['apply','application','job','role','position']): return 'application'
        if any(w in p for w in ['request','ask','could you','please']): return 'request'
        return 'general'

    def _extract(self, prompt):
        to = re.search(r'to ([A-Za-z ]+?)(?: about| for| regarding|$)', prompt)
        to = to.group(1).strip().title() if to else 'there'
        subj = re.search(r'about (.+)$', prompt, flags=re.I)
        subject = subj.group(1).strip().rstrip('.') if subj else prompt.strip()
        return to, subject

    def plan_expert(self, prompt):
        kind=self.route(prompt); to,subject=self._extract(prompt)
        plans={
            'request': {'subject':f'Request regarding {subject}','goal':'make a clear request','cta':'Could you please let me know?'},
            'followup': {'subject':f'Following up on {subject}','goal':'follow up politely','cta':'I would appreciate any update when you have a moment.'},
            'apology': {'subject':f'Apology for {subject}','goal':'apologize clearly','cta':'Please let me know how I can make this right.'},
            'thanks': {'subject':f'Thank you for {subject}','goal':'express thanks','cta':'Thanks again for your help.'},
            'application': {'subject':f'Application for {subject}','goal':'apply professionally','cta':'I would welcome the opportunity to discuss this further.'},
            'general': {'subject':subject.capitalize(),'goal':'communicate clearly','cta':'Please let me know your thoughts.'},
        }
        plan=plans[kind]; plan['kind']=kind; plan['to']=to; plan['topic']=subject
        return plan

    def compose_expert(self, plan):
        to=plan['to']; topic=plan['topic']; kind=plan['kind']; cta=plan['cta']
        greeting=f"Hi {to},"
        openings={
            'request': f"I hope you are doing well. I am reaching out regarding {topic}.",
            'followup': f"I hope you are doing well. I wanted to follow up regarding {topic}.",
            'apology': f"I am writing to apologize regarding {topic}.",
            'thanks': f"I hope you are doing well. I wanted to thank you for {topic}.",
            'application': f"I hope you are doing well. I am writing to express my interest in {topic}.",
            'general': f"I hope you are doing well. I am writing regarding {topic}."
        }
        bodies={
            'request': f"I would appreciate your help with this. If possible, please share the next steps or any information I should know.",
            'followup': f"I understand you may be busy, but I wanted to check whether there has been any progress.",
            'apology': f"I understand the inconvenience this may have caused, and I take responsibility for it.",
            'thanks': f"Your support made a real difference, and I truly appreciate your time and effort.",
            'application': f"I believe my skills and experience make me a strong fit, and I would be excited to contribute.",
            'general': f"I wanted to share this clearly and make sure we are aligned."
        }
        closing="Best regards,\n[Your Name]"
        return f"Subject: {plan['subject']}\n\n{greeting}\n\n{openings[kind]}\n\n{bodies[kind]} {cta}\n\n{closing}"

    def style_expert(self, text):
        text=re.sub(r'\n{3,}','\n\n',text).strip()
        # basic formatting
        if text and 'subject:' in text.lower():
            # capitalize first letter of hi/name line
            text=text.replace(' hi ',' Hi ',1)
        return text

    def neural_compose_expert(self, prompt):
        if self.neural is None: return None
        return self.neural.generate(prompt)

    def slot_fix_expert(self, text, plan):
        # fix names/topics the neural expert may mix up
        to = plan['to']
        topic = plan['topic']
        subject = plan['subject']
        # replace greeting name
        text=re.sub(r'\bhi\s+[a-zA-Z]+\s*,', f'Hi {to},', text, count=1, flags=re.I)
        # enforce subject (only up to greeting/body start)
        m=re.search(r'\bsubject\s*:', text, flags=re.I)
        if m:
            # replace subject up to "hi ..."
            text=re.sub(r'(?i)subject\s*:\s*(.*?)(?=\s+hi\s+)', f"Subject: {subject}\n\n", text, count=1)
        else:
            text=f"Subject: {subject}\n\n{text}"
        # ensure correct name present
        if f"Hi {to}," not in text:
            text=re.sub(r'\bhi\b', f'Hi {to},', text, count=1, flags=re.I)
        # ensure topic present in body
        body = text.lower().split(f'hi {to.lower()},')[-1] if f'hi {to.lower()},' in text.lower() else text.lower()
        if topic.lower() not in body:
            text=text.replace(f'Hi {to},', f"Hi {to},\n\nI am writing regarding {topic}.", 1)
        # format
        text=text.replace(' best regards', '\n\nBest regards').replace(' Best regards', '\n\nBest regards')
        return text.strip()

    def generate(self, prompt, prefer_neural=True):
        plan=self.experts['plan'].forward(prompt)
        used='compose'
        text=None
        if prefer_neural and self.neural is not None:
            text=self.experts['neural_compose'].forward(prompt)
            used='neural_compose+slot_fix'
        if not text:
            text=self.experts['compose'].forward(plan)
            used='compose'
        text=self.experts['slot_fix'].forward(text, plan)
        text=self.experts['style'].forward(text)
        return {'kind':plan['kind'],'plan':plan,'expert':used,'text':text}

def load_email_moe():
    return ADIEmailMoE()

if __name__=='__main__':
    prompt=" ".join(sys.argv[1:]) if len(sys.argv)>1 else "write an email to Sarah about project update"
    out=load_email_moe().generate(prompt)
    print(out['text'])
