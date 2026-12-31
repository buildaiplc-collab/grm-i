import math, re
import torch, torch.nn as nn

class WSPExpert(nn.Module):
    def __init__(self, name, fn):
        super().__init__()
        self.name=name
        self.fn=fn
        self.w = nn.Parameter(torch.tensor([1.0])) # WSP weight marker
    def forward(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

class ADIComplexMoE(nn.Module):
    """WSP-routed math-path MoE (no sympy, no gradient training). Experts are compressed multi-task WSP modules; router dispatches."""
    def __init__(self):
        super().__init__()
        self.memory = {} # learned solved patterns (WSP memory)
        # compressed multi-task experts (WSP-programmed). One expert handles multiple related tasks.
        self.experts = nn.ModuleDict({
            'arith': WSPExpert('arith', self.arith_expert),      # + - * / % ^
            'transc': WSPExpert('transc', self.transc_expert),   # sqrt/fact/sin/cos/tan/log/ln
            'algebra': WSPExpert('algebra', self.algebra_expert),# linear/quadratic
            'calculus': WSPExpert('calculus', self.calculus_expert),# deriv/integral/limit
            'linalg': WSPExpert('linalg', self.linalg_expert),   # det/matmul
            'stats': WSPExpert('stats', self.stats_expert),      # mean/var/std
        })
        # router (not planner): dispatch to compressed expert domain
        self.routes = [
            ('algebra', lambda s: ('x' in s and '=' in s)),
            ('calculus', lambda s: s.startswith('d/dx') or s.startswith('int ') or s.startswith('integral') or s.startswith('lim ')),
            ('linalg', lambda s: s.startswith('matmul(') or s.startswith('det2(')),
            ('stats', lambda s: s.startswith('mean(') or s.startswith('var(') or s.startswith('std(')),
            ('transc', lambda s: s.startswith(('sqrt(','sin(','cos(','tan(','log(','ln(')) or s.endswith('!')),
        ]

    # --- compressed multi-task WSP experts ---
    def arith_expert(self, op, a, b=None):
        if op=='+': return a+b
        if op=='-': return a-b
        if op=='*': return a*b
        if op=='/': return a/b if b!=0 else float('nan')
        if op=='^': return a**b
        if op=='%': return a%b if b!=0 else float('nan')
        return float('nan')

    def transc_expert(self, name, a):
        if name=='sqrt': return math.sqrt(a) if a>=0 else float('nan')
        if name=='fact': return math.factorial(int(a)) if a>=0 and int(a)==a and a<=20 else float('nan')
        if name=='sin': return math.sin(math.radians(a))
        if name=='cos': return math.cos(math.radians(a))
        if name=='tan': return math.tan(math.radians(a))
        if name=='log': return math.log10(a) if a>0 else float('nan')
        if name=='ln': return math.log(a) if a>0 else float('nan')
        return float('nan')

    def algebra_expert(self, expr):
        return self.solve_quadratic(expr) if ('x^2' in expr) else self.solve_linear(expr)

    def calculus_expert(self, expr):
        low=expr.lower().strip()
        if low.startswith('d/dx') or 'deriv' in low: return self.poly_deriv(expr)
        if low.startswith('int ') or low.startswith('integral'): return self.poly_integral(expr)
        if low.startswith('lim '): return self.limit_numeric(expr)
        return float('nan')

    def linalg_expert(self, expr):
        return self.matmul_expert(expr) if expr.lower().replace(' ','').startswith('matmul(') else self.det2_expert(expr)

    def stats_expert(self, expr):
        low=expr.lower()
        if low.startswith('mean('): return self.mean_expert(expr)
        if low.startswith('var('): return self.var_expert(expr)
        if low.startswith('std('): return self.std_expert(expr)
        return float('nan')

    # --- WSP algebra/calculus experts ---
    def solve_linear(self, expr):
        left,right = expr.split('='); left=left.replace(' ',''); right=right.replace(' ','')
        m = re.match(r'^([+-]?\d*\.?\d*)x([+-]\d+\.?\d*)?$', left)
        if not m: return float('nan')
        a = m.group(1); a = 1.0 if a in ('','+') else (-1.0 if a=='-' else float(a))
        b = float(m.group(2)) if m.group(2) else 0.0
        c = float(right)
        return (c-b)/a if a!=0 else float('nan')

    def solve_quadratic(self, expr):
        left,right = expr.split('='); left=left.replace(' ',''); right=float(right)
        m = re.match(r'^([+-]?\d*\.?\d*)x\^2([+-]\d*\.?\d*)x([+-]\d+\.?\d*)?$', left)
        if not m: return 'nan'
        a=m.group(1); b=m.group(2); c=m.group(3)
        a=1.0 if a in ('','+') else (-1.0 if a=='-' else float(a))
        b=1.0 if b in ('','+') else (-1.0 if b=='-' else float(b))
        c=float(c) if c else 0.0
        c = c-right
        d=b*b-4*a*c
        if d<0: return (complex(-b/(2*a), math.sqrt(-d)/(2*a)), complex(-b/(2*a), -math.sqrt(-d)/(2*a)))
        return ((-b+math.sqrt(d))/(2*a), (-b-math.sqrt(d))/(2*a))

    def _parse_poly(self, s):
        s=s.replace('d/dx','').replace('deriv','').replace('int','').replace('integral','').replace(' ','')
        s=s.replace('++','+')
        # split terms
        raw = re.findall(r'[+-]?[^+-]+', s)
        terms=[]
        for t in raw:
            if not t: continue
            if 'x' in t:
                m=re.match(r'^([+-]?\d*\.?\d*)x(?:\^([+-]?\d+))?$', t)
                if not m: continue
                a=m.group(1); n=int(m.group(2)) if m.group(2) else 1
                a=1.0 if a in ('','+') else (-1.0 if a=='-' else float(a))
                terms.append((a,n))
            else:
                try: terms.append((float(t),0))
                except: pass
        return terms

    def _fmt_poly(self, terms):
        out=[]
        for a,n in terms:
            if abs(a)<1e-12: continue
            if n==0: out.append(f'{a:g}')
            elif n==1: out.append(f'{a:g}x')
            else: out.append(f'{a:g}x^{n}')
        return '+'.join(out).replace('+-','-') if out else '0'

    def poly_deriv(self, expr):
        terms=self._parse_poly(expr)
        out=[]
        for a,n in terms:
            if n==0: continue
            out.append((a*n, n-1))
        return self._fmt_poly(out)

    def poly_integral(self, expr):
        terms=self._parse_poly(expr)
        out=[]
        for a,n in terms:
            out.append((a/(n+1), n+1))
        return self._fmt_poly(out) + '+C'

    def limit_numeric(self, expr):
        # format: lim x->a f(x)  (simple numeric WSP)
        m=re.match(r'lim\s*x->([^\s]+)\s+(.+)', expr)
        if not m: return float('nan')
        a=m.group(1); body=m.group(2)
        a=float(a)
        def f(x):
            s=body.replace('x',f'({x})')
            r=self.solve(s); return r['result'] if isinstance(r,dict) else r
        # approach from both sides
        vals=[]
        for eps in [1e-1,1e-2,1e-3,1e-4,1e-5]:
            try: vals.append(f(a+eps)); vals.append(f(a-eps))
            except: pass
        return sum(vals)/len(vals) if vals else float('nan')

    def _nums(self, s):
        return [float(x) for x in re.findall(r'-?\d+\.?\d*', s)]

    def mean_expert(self, expr):
        nums=self._nums(expr); return sum(nums)/len(nums) if nums else float('nan')
    def var_expert(self, expr):
        nums=self._nums(expr); mu=sum(nums)/len(nums); return sum((x-mu)**2 for x in nums)/len(nums)
    def std_expert(self, expr):
        return math.sqrt(self.var_expert(expr))
    def matmul_expert(self, expr):
        # matmul([[1,2],[3,4]]*[[5,6],[7,8]]) 2x2 only
        m=re.match(r'matmul\(\[\[([^\]]+)\],\[([^\]]+)\]\]\*\[\[([^\]]+)\],\[([^\]]+)\]\]\)', expr.replace(' ',''))
        if not m: return 'nan'
        A=[[float(x) for x in m.group(1).split(',')],[float(x) for x in m.group(2).split(',')]]
        B=[[float(x) for x in m.group(3).split(',')],[float(x) for x in m.group(4).split(',')]]
        C=[[A[0][0]*B[0][0]+A[0][1]*B[1][0], A[0][0]*B[0][1]+A[0][1]*B[1][1]],
           [A[1][0]*B[0][0]+A[1][1]*B[1][0], A[1][0]*B[0][1]+A[1][1]*B[1][1]]]
        return C
    def det2_expert(self, expr):
        m=re.match(r'det2\(\[\[([^\]]+)\],\[([^\]]+)\]\]\)', expr.replace(' ',''))
        if not m: return 'nan'
        a,b=[float(x) for x in m.group(1).split(',')]; c,d=[float(x) for x in m.group(2).split(',')]
        return a*d-b*c

    # --- router + expression engine ---
    def _normalize_expr(self, expr):
        s=expr.strip().lower()
        s=s.replace('minus',' - ').replace('plus',' + ').replace('plsu',' + ')
        s=s.replace('divided by',' / ').replace('div',' / ').replace('times',' * ').replace(' x ',' * ').replace('x','*')
        s=s.replace('^',' ^ ')
        s=re.sub(r'\s+','',s)
        return s

    def _tokenize(self, s):
        toks=[]; i=0
        while i < len(s):
            ch=s[i]
            if ch.isdigit() or ch=='.':
                j=i+1
                while j<len(s) and (s[j].isdigit() or s[j]=='.'): j+=1
                toks.append(float(s[i:j])); i=j
            elif ch in '+-*/^()%':
                if ch=='-' and (len(toks)==0 or (isinstance(toks[-1],str) and toks[-1] in '+-*/^(%')):
                    j=i+1
                    while j<len(s) and (s[j].isdigit() or s[j]=='.'): j+=1
                    if j>i+1:
                        toks.append(float(s[i:j])); i=j; continue
                toks.append(ch); i+=1
            else:
                i+=1
        return toks

    def _eval_tokens(self, toks):
        prec={'^':4,'*':3,'/':3,'%':3,'+':2,'-':2}
        right_assoc={'^'}
        opmap={'+','-','*','/','^','%'}
        out=[]; ops=[]; trace=[]
        def apply():
            op=ops.pop(); b=out.pop(); a=out.pop()
            res=self.experts['arith'].forward(op, float(a), float(b))
            trace.append({'expert':'arith','task':op,'expr':f'{a}{op}{b}','result':res})
            out.append(res)
        for t in toks:
            if isinstance(t,float): out.append(t)
            elif t in opmap:
                while ops and ops[-1] in opmap and ((prec[ops[-1]]>prec[t]) or (prec[ops[-1]]==prec[t] and t not in right_assoc)):
                    apply()
                ops.append(t)
            elif t=='(': ops.append(t)
            elif t==')':
                while ops and ops[-1] != '(': apply()
                if ops and ops[-1]=='(': ops.pop()
        while ops: apply()
        return out[-1] if out else float('nan'), trace

    def learn(self, expr, result):
        # WSP memory learning (store solved pattern)
        self.memory[expr.strip().lower()] = result
        return True

    def solve(self, expr):
        expr_raw=expr.strip()
        key=expr_raw.lower()
        if key in self.memory:
            return {'expr':expr_raw,'expert':'memory','result':self.memory[key],'trace':[{'expert':'memory','expr':expr_raw,'result':self.memory[key]}]}

        low=expr_raw.lower().replace(' ','')
        for name,pred in self.routes:
            if pred(low) or pred(expr_raw.lower()):
                if name=='algebra':
                    res=self.experts['algebra'].forward(expr_raw)
                    return {'expr':expr_raw,'expert':'algebra','result':res,'trace':[{'expert':'algebra','task':'algebra','expr':expr_raw,'result':res}]}
                if name=='calculus':
                    res=self.experts['calculus'].forward(expr_raw)
                    return {'expr':expr_raw,'expert':'calculus','result':res,'trace':[{'expert':'calculus','task':'calculus','expr':expr_raw,'result':res}]}
                if name=='linalg':
                    res=self.experts['linalg'].forward(expr_raw)
                    return {'expr':expr_raw,'expert':'linalg','result':res,'trace':[{'expert':'linalg','task':'linalg','expr':expr_raw,'result':res}]}
                if name=='stats':
                    res=self.experts['stats'].forward(expr_raw)
                    return {'expr':expr_raw,'expert':'stats','result':res,'trace':[{'expert':'stats','task':'stats','expr':expr_raw,'result':res}]}
                if name=='transc':
                    low2=expr_raw.lower()
                    if low2.endswith('!'):
                        res=self.experts['transc'].forward('fact', float(expr_raw[:-1]))
                        task='fact'
                    else:
                        task=low2[:low2.find('(')]
                        inner=expr_raw[expr_raw.find('(')+1:expr_raw.rfind(')')]
                        inner_res,_=self._eval_tokens(self._tokenize(self._normalize_expr(inner))) if inner else (float('nan'),[])
                        res=self.experts['transc'].forward(task, float(inner_res))
                    return {'expr':expr_raw,'expert':'transc','result':res,'trace':[{'expert':'transc','task':task,'expr':expr_raw,'result':res}]}

        # arithmetic expression -> routed by router to compressed arith expert
        expr=self._normalize_expr(expr_raw)
        toks=self._tokenize(expr)
        if not toks:
            return {'expr':expr_raw,'expert':None,'result':'unsupported','trace':[]}
        res,trace=self._eval_tokens(toks)
        return {'expr':expr_raw,'expert':'arith(router)','result':res,'trace':trace}

if __name__=='__main__':
    m=ADIComplexMoE()
    tests=[
        'minus 23 + 24 -56 x34 plsu 50 div 5',
        '2^10 + 3*7',
        'sqrt(81)','sin(30)','log(100)','ln(1)','5!',
        '2x+3=11','x^2-5x+6=0',
        'd/dx 3x^3+2x^2+5x+7',
        'int 3x^2+2x+5',
        'mean(1,2,3,4,5)','std(2,4,4,4,5,5,7,9)',
        'det2([[1,2],[3,4]])','matmul([[1,2],[3,4]]*[[2,0],[1,2]])',
        'lim x->2 x^2+3*x'
    ]
    for t in tests:
        r=m.solve(t)
        print(r['expert'],'|',t,'=',r['result'])
    # learning
    m.learn('myconst','42')
    print(m.solve('myconst'))
