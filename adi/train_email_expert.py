import torch, torch.nn as nn, random, re, json
from pathlib import Path
from adi.core.email_expert_net import TinyEmailNet, tok

random.seed(0); torch.manual_seed(0)

names=['Sarah','James','Alex','Mina','David','Ruth','Daniel','Aisha']
topics=['the project update','the meeting schedule','the invoice','your feedback','the report deadline','the job application','the delay','the support request']
kinds=['follow up','request','apology','thank you','application']

def make_pair():
    name=random.choice(names); topic=random.choice(topics); kind=random.choice(kinds)
    prompt=f"write a {kind} email to {name} about {topic}"
    if kind=='follow up':
        body=f"i hope you are doing well. i wanted to follow up regarding {topic}. i understand you may be busy, but i would appreciate any update when you have a moment."
        subject=f"following up on {topic}"
    elif kind=='request':
        body=f"i hope you are doing well. i am reaching out regarding {topic}. could you please help me with the next steps. i would appreciate your guidance."
        subject=f"request regarding {topic}"
    elif kind=='apology':
        body=f"i am writing to apologize regarding {topic}. i understand the inconvenience this caused and i take responsibility. please let me know how i can make this right."
        subject=f"apology for {topic}"
    elif kind=='thank you':
        body=f"i hope you are doing well. i wanted to thank you for {topic}. your support made a real difference and i truly appreciate your time."
        subject=f"thank you for {topic}"
    else:
        body=f"i hope you are doing well. i am writing to express my interest in {topic}. i believe my skills make me a strong fit and i would welcome the opportunity to discuss this further."
        subject=f"application for {topic}"
    target=f"subject: {subject} hi {name.lower()} , {body} best regards , [your name]"
    return prompt, target

pairs=[make_pair() for _ in range(1200)]
# build vocab
vocab=['<pad>','<bos>','<eos>','<unk>']
seen=set(vocab)
for p,t in pairs:
    for w in tok(p)+tok(t):
        if w not in seen: seen.add(w); vocab.append(w)

model=TinyEmailNet(vocab, d=96, h=192)
opt=torch.optim.AdamW(model.parameters(), lr=2e-3)
loss_fn=nn.CrossEntropyLoss(ignore_index=model.pad)

def batch(bs=32, max_len=96):
    xs=[]; ys=[]
    for _ in range(bs):
        p,t=random.choice(pairs)
        ids = model.encode(p + " => " + t, max_len=max_len)
        xs.append(ids[:-1]); ys.append(ids[1:])
    m=max(len(x) for x in xs)
    X=torch.full((bs,m), model.pad, dtype=torch.long)
    Y=torch.full((bs,m), model.pad, dtype=torch.long)
    for i,(x,y) in enumerate(zip(xs,ys)):
        X[i,:len(x)]=torch.tensor(x); Y[i,:len(y)]=torch.tensor(y)
    return X,Y

for step in range(600):
    X,Y=batch()
    logits,_=model(X)
    loss=loss_fn(logits.reshape(-1,len(vocab)), Y.reshape(-1))
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
    if step%100==0:
        print('step',step,'loss',float(loss))

out=Path(__file__).resolve().parent/'email_expert.pt'
torch.save({'vocab':vocab,'state':model.state_dict(),'config':{'d':96,'h':192}}, out)
print('saved',out)

# sample
for prompt in [
    "write a follow up email to Sarah about the project update",
    "write an apology email to James about the delay",
]:
    print('PROMPT:',prompt)
    print('GEN:', model.generate(prompt, max_new=70))
    print('---')
