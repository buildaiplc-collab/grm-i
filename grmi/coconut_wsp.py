import torch, math, os, argparse
from gguf import GGUFReader
from grmi.smol360m_faithful_moe import load_faithful_model, GGUF_PATH, CFG, GGUFTokenizer, rms_norm

@torch.no_grad()
def forward_embeds(model, x, kv_cache=None, start_pos=0):
    # x: [B,T,H] embeddings (continuous thoughts or token embeds)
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
def coconut_generate(model, tok, prompt, latent_steps=4, max_new_tokens=120, temperature=0.2, top_p=0.9, alpha=1.0, beta=0.25, mode='soft'):
    """Coconut-inspired latent reasoning with WSP controls (no training).
    mode='soft': feed expected token embedding (softmax(logits) @ W_embed) as continuous thought.
                 Stays on-manifold (convex combo of embeddings) without training.
    mode='hidden': feed hidden state back (paper mechanism); needs training for best results.
    alpha: softmax temperature for soft mode / scale for hidden mode.
    beta:  blend with top-1 token embedding (soft mode) or anchor (hidden mode).
    """
    ids = tok.encode(prompt)
    inp = torch.tensor([ids], dtype=torch.long)
    x = model.embed(inp)
    logits, kv, h = forward_embeds(model, x, kv_cache=None, start_pos=0)
    pos = len(ids)
    emb = model.embed.weight.detach().float()
    emb_norm = emb.norm(dim=1).mean().item()

    latent_norms = []
    last_token_embed = x[:, -1:, :].detach().float()
    for k in range(latent_steps):
        last_h = h[:, -1:, :].float()
        h_norm = last_h.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        if mode == 'soft':
            # No-training Coconut variation: continuous thought = expected embedding.
            probs = torch.softmax(logits[0, -1, :].float() / max(alpha, 0.05), dim=-1)
            soft_embed = (probs.unsqueeze(0) @ emb).unsqueeze(0)  # [1,1,H]
            top1 = int(torch.argmax(probs).item())
            top1_embed = model.embed.weight[top1].detach().float().unsqueeze(0).unsqueeze(0)
            # WSP: blend soft expected embedding with top-1 anchor for stability
            latent = (1.0 - beta) * soft_embed + beta * top1_embed
            latent = latent / latent.norm(dim=-1, keepdim=True).clamp(min=1e-6) * emb_norm
        else:
            h_dir = last_h / h_norm
            latent = alpha * emb_norm * h_dir
            latent = (1.0 - beta) * latent + beta * last_token_embed
            latent = latent / latent.norm(dim=-1, keepdim=True).clamp(min=1e-6) * (alpha * emb_norm)
        latent = latent.to(model.embed.weight.dtype)
        latent_norms.append(float(h_norm.squeeze().item()))
        logits, kv, h = forward_embeds(model, latent, kv_cache=kv, start_pos=pos)
        pos += 1
        last_token_embed = latent.detach().float()

    out = []
    recent = []
    for _ in range(max_new_tokens):
        next_logits = logits[0, -1, :].float()
        for tid in set(recent[-40:]):
            if next_logits[tid] > 0: next_logits[tid] /= 1.15
            else: next_logits[tid] *= 1.15
        if temperature <= 0.01:
            nid = int(torch.argmax(next_logits).item())
        else:
            next_logits = next_logits / max(temperature, 1e-6)
            probs = torch.softmax(next_logits, dim=-1)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_probs, dim=0)
            mask = cum - sorted_probs > top_p
            sorted_probs[mask] = 0
            s = sorted_probs.sum()
            if s <= 0:
                nid = int(torch.argmax(probs).item())
            else:
                sorted_probs = sorted_probs / s
                pick = int(torch.multinomial(sorted_probs, 1).item())
                nid = int(sorted_idx[pick].item())
        out.append(nid); recent.append(nid)
        if tok.eos is not None and nid == tok.eos:
            break
        inp = torch.tensor([[nid]], dtype=torch.long)
        x = model.embed(inp)
        logits, kv, h = forward_embeds(model, x, kv_cache=kv, start_pos=pos)
        pos += 1
    return tok.decode(out), latent_norms

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--latent_steps', type=int, default=4)
    ap.add_argument('--alpha', type=float, default=1.0)
    ap.add_argument('--beta', type=float, default=0.35)
    ap.add_argument('--max_new', type=int, default=100)
    ap.add_argument('--temp', type=float, default=0.2)
    ap.add_argument('--top_p', type=float, default=0.9)
    ap.add_argument('--mode', type=str, default='soft')
    args = ap.parse_args()

    print('Loading model...')
    reader = GGUFReader(GGUF_PATH)
    base, inv, total = load_faithful_model(GGUF_PATH, CFG)
    tok = GGUFTokenizer(reader)
    print('loaded.')

    prompts = [
        "Question: If a store has 3 boxes with 4 apples each, how many apples total?\nAnswer:",
        "<|im_start|>user\nWrite a short professional email to a client about a project delay.<|im_end|>\n<|im_start|>assistant\n",
    ]
    for p in prompts:
        print('\n' + '='*60)
        print('PROMPT:', p.replace('\n',' | ')[:160])
        for ls in [0, args.latent_steps]:
            text, norms = coconut_generate(base, tok, p, latent_steps=ls, max_new_tokens=args.max_new,
                                           temperature=args.temp, top_p=args.top_p, alpha=args.alpha, beta=args.beta, mode=args.mode)
            label = 'BASELINE' if ls==0 else f'COCONUT_WSP_{args.mode}(ls={ls},alpha={args.alpha},beta={args.beta})'
            print(f'[{label}] latent_norms={[round(n,3) for n in norms]}')
            print(text.strip()[:900])
            print()

if __name__ == '__main__':
    main()
