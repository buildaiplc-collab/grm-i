import math, re, random
import torch, torch.nn as nn

class WSPExpert(nn.Module):
    def __init__(self, name, fn):
        super().__init__()
        self.name=name
        self.fn=fn
        # tiny weight to make it a module with params
        self.w = nn.Parameter(torch.tensor([1.0]))
    def forward(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

class ADIComplexMoE(nn.Module):
    """WSP-routed mixture of experts for math parts. No training."""
    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleDict({
            'add': WSPExpert('add', lambda a,b:a+b),
            'sub': WSPExpert('sub', lambda a,b:a-b),
            'mul': WSPExpert('mul', lambda a,b:a*b),
            'div': WSPExpert('div', lambda a,b:a/b if b!=0 else float('nan')),
            'pow': WSPExpert('pow', lambda a,b:a**b),
            'mod': WSPExpert('mod', lambda a,b:a%b if b!=0 else float('nan')),
            'sqrt': WSPExpert('sqrt', lambda a:math.sqrt(a) if a>=0 else float('nan')),
            'fact': WSPExpert('fact', lambda a:math.factorial(int(a)) if a>=0 and int(a)==a and a<=20 else float('nan')),
            'lin': WSPExpert('lin', self.solve_linear),
            'quad': WSPExpert('quad', self.solve_quadratic),
            'poly_deriv': WSPExpert('poly_deriv', self.poly_deriv),
        })
        # WSP router weights (symbolic rules encoded as order/priority)
        self.routes = [
            ('quad', lambda s: bool(re.search(r'x\^2', s)) and '=' in s),
            ('lin',  lambda s: ('x' in s and '=' in s)),
            ('poly_deriv', lambda s: s.startswith('d/dx') or 'deriv' in s),
            ('sqrt', lambda s: s.startswith('sqrt(')),
            ('fact', lambda s: s.endswith('!')),
            ('pow', lambda s: '^' in s and 'x' not in s),
            ('mod', lambda s: '%' in s),
            ('add', lambda s: '+' in s[1:]),
            ('sub', lambda s: bool(re.search(r'\d\s*-\s*\d', s))),
            ('mul', lambda s: '*' in s),
            ('div', lambda s: '/' in s),
        ]

    def solve_linear(self, expr):
        # solve ax+b=c
        left,right = expr.split('=')
        left=left.replace(' ',''); right=right.replace(' ','')
        # parse left as ax+b
        m = re.match(r'^([+-]?\d*\.?\d*)x([+-]\d+\.?\d*)?$', left)
        if not m: return float('nan')
        a = m.group(1)
        a = 1.0 if a in ('','+') else (-1.0 if a=='-' else float(a))
        b = float(m.group(2)) if m.group(2) else 0.0
        c = float(right)
        return (c-b)/a if a!=0 else float('nan')

    def solve_quadratic(self, expr):
        # ax^2+bx+c=0
        left,right = expr.split('=')
        left=left.replace(' ',''); right=float(right)
        # move all to left
        m = re.match(r'^([+-]?\d*\.?\d*)x\^2([+-]\d*\.?\d*)x([+-]\d+\.?\d*)?$', left)
        if not m: return 'nan'
        a=m.group(1); b=m.group(2); c=m.group(3)
        a=1.0 if a in ('','+') else (-1.0 if a=='-' else float(a))
        b=1.0 if b in ('','+') else (-1.0 if b=='-' else float(b))
        c=float(c) if c else 0.0
        c = c-right
        d=b*b-4*a*c
        if d<0: return complex(-b/(2*a), math.sqrt(-d)/(2*a)), complex(-b/(2*a), -math.sqrt(-d)/(2*a))
        return ((-b+math.sqrt(d))/(2*a), (-b-math.sqrt(d))/(2*a))

    def poly_deriv(self, expr):
        # d/dx ax^n+bx^m+c
        s=expr.replace('d/dx','').replace('deriv','').replace(' ','')
        terms = re.findall(r'[+-]?\d*\.?\d*x(?:\^\d+)?|[+-]?\d+\.?\d*', s)
        out=[]
        for t in terms:
            if 'x' not in t: continue
            m=re.match(r'^([+-]?\d*\.?\d*)x(?:\^(\d+))?$', t)
            if not m: continue
            a=m.group(1); n=int(m.group(2)) if m.group(2) else 1
            a=1.0 if a in ('','+') else (-1.0 if a=='-' else float(a))
            na=a*n; nn=n-1
            if nn==0: out.append(f'{na:g}')
            elif nn==1: out.append(f'{na:g}x')
            else: out.append(f'{na:g}x^{nn}')
        return '+'.join(out).replace('+-','-') or '0'

    def route(self, expr):
        for name, pred in self.routes:
            if pred(expr):
                return name
        return None

    def _normalize_expr(self, expr):
        s=expr.strip().lower()
        s=s.replace('minus',' - ').replace('plus',' + ').replace('plsu',' + ')
        s=s.replace('divided by',' / ').replace('div',' / ').replace('times',' * ').replace(' x ',' * ').replace('x','*')
        s=s.replace('^',' ^ ').replace('=',' = ')
        s=re.sub(r'\s+','',s)
        # fix leading operator like -23
        return s

    def _tokenize(self, s):
        toks=[]; i=0
        while i < len(s):
            ch=s[i]
            if ch.isdigit() or (ch=='.'):
                j=i+1
                while j<len(s) and (s[j].isdigit() or s[j]=='.'): j+=1
                toks.append(float(s[i:j])); i=j
            elif ch in '+-*/^()%=':
                # unary minus
                if ch=='-' and (len(toks)==0 or isinstance(toks[-1],str) and toks[-1] in '+-*/^(='):
                    j=i+1
                    while j<len(s) and (s[j].isdigit() or s[j]=='.'): j+=1
                    if j>i+1:
                        toks.append(float(s[i:j])); i=j; continue
                toks.append(ch); i+=1
            elif ch.isalpha():
                j=i+1
                while j<len(s) and (s[j].isalpha() or s[j].isdigit()): j+=1
                toks.append(s[i:j]); i=j
            else:
                i+=1
        return toks

    def _eval_tokens(self, toks):
        # shunting-yard with expert dispatch
        prec={'^':4,'*':3,'/':3,'%':3,'+':2,'-':2}
        right_assoc={'^'}
        opmap={'+':'add','-':'sub','*':'mul','/':'div','^':'pow','%':'mod'}
        out=[]; ops=[]; trace=[]
        def apply():
            op=ops.pop(); b=out.pop(); a=out.pop()
            name=opmap[op]
            res=self.experts[name].forward(float(a),float(b))
            trace.append({'expert':name,'expr':f'{a}{op}{b}','result':res})
            out.append(res)
        for t in toks:
            if isinstance(t,float):
                out.append(t)
            elif t in opmap:
                while ops and ops[-1] in opmap and ((prec[ops[-1]]>prec[t]) or (prec[ops[-1]]==prec[t] and t not in right_assoc)):
                    apply()
                ops.append(t)
            elif t=='(':
                ops.append(t)
            elif t==')':
                while ops and ops[-1] != '(':
                    apply()
                if ops and ops[-1]=='(': ops.pop()
        while ops:
            apply()
        return out[-1] if out else float('nan'), trace

    def solve(self, expr):
        expr_raw=expr.strip()
        # keep algebra/deriv routing before normalization mangles x
        if ('x' in expr_raw.lower() and any(c.isalpha() for c in expr_raw.lower().replace('sqrt','').replace('x',''))) or ('=' in expr_raw and 'x' in expr_raw.lower()) or expr_raw.lower().startswith('d/dx') or 'deriv' in expr_raw.lower():
            expr2=expr_raw.strip()
            name=self.route(expr2)
            if name in ('lin','quad','poly_deriv'):
                return {'expr':expr_raw,'expert':name,'result':self.experts[name].forward(expr2),'trace':[{'expert':name,'expr':expr2,'result':self.experts[name].forward(expr2)}]}
        expr=self._normalize_expr(expr_raw)
        # sqrt / fact
        m=re.match(r'^sqrt\((.+)\)$', expr)
        if m:
            inner,_t=self._eval_tokens(self._tokenize(m.group(1)))
            res=self.experts['sqrt'].forward(float(inner))
            return {'expr':expr_raw,'expert':'sqrt','result':res,'trace':[{'expert':'sqrt','expr':expr_raw,'result':res}]}
        if expr.endswith('!'):
            val=float(expr[:-1]); res=self.experts['fact'].forward(val)
            return {'expr':expr_raw,'expert':'fact','result':res,'trace':[{'expert':'fact','expr':expr_raw,'result':res}]}
        # arithmetic expression -> routed to specialist experts
        toks=self._tokenize(expr)
        if not toks:
            return {'expr':expr_raw,'expert':None,'result':'unsupported','trace':[]}
        res,trace=self._eval_tokens(toks)
        return {'expr':expr_raw,'expert':'router', 'result':res, 'trace':trace}

if __name__=='__main__':
    m=ADIComplexMoE()
    tests=[
        '12+5','12-5','99*7','144/12','2^10','17%5','sqrt(81)','5!',
        '2x+3=11','3x-9=0','-2x+4=0',
        'x^2-5x+6=0','1x^2+2x+1=0',
        'd/dx 3x^3+2x^2+5x+7'
    ]
    for t in tests:
        r=m.solve(t)
        print(r['expert'],'|',r['expr'],'=',r['result'])
