import torch
from pathlib import Path
from adi.core.email_expert_net import TinyEmailNet

class NeuralEmailExpert:
    def __init__(self, ckpt_path=None):
        ckpt_path = Path(ckpt_path or Path(__file__).resolve().parent/'email_expert.pt')
        ckpt=torch.load(ckpt_path, map_location='cpu', weights_only=False)
        self.model=TinyEmailNet(ckpt['vocab'], **ckpt.get('config',{'d':96,'h':192}))
        self.model.load_state_dict(ckpt['state'])
        self.model.eval()
    @torch.no_grad()
    def generate(self, prompt, max_new=80):
        return self.model.generate(prompt, max_new=max_new)

if __name__=='__main__':
    e=NeuralEmailExpert()
    print(e.generate('write a follow up email to Sarah about the project update'))
