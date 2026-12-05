"""From the supplied research project, run python -B Codex_第三篇竞赛对照_1204.py [--root PATH].
Read-only 2 x 2 diagnostic on the two published policies. Python, NumPy, SciPy and Numba.
Each treatment runs in its own interpreter. No model files or archived cells are written.
"""
import argparse
import csv
import gzip
import types
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

def run(root, race, charge):
    codex = root/'讨论区/Codex'
    bundle = codex/'Codex_v5.4_复算资料_20261201'
    review_path = codex.parent/'Claude/Claude_复核_统一模型v5.4_1203.py'
    review = types.ModuleType('archived_public_cost_specification')
    review.__file__ = str(review_path)
    source = review_path.read_text(encoding='utf8')
    assert source.count('    os.chdir(bundle)') == 1
    exec(compile(source.replace('    os.chdir(bundle)','    # Use absolute input paths.'),str(review_path),'exec'),review.__dict__)
    changes = review.VARIANTS['full_public']
    if not race:
        # Equal quality revenue conditional on release timing. Keep the timing premium,
        # 20 units of total rent and every non-market payoff and social account.
        changes.extend([
            ('ledger52','quality=max(0.,max(0.,x-spec.gap*opened)+1.5-.25*total)','quality=1.'),
            ('fastgrid54','np.maximum(0,d+1.5-.25*t)],axis=1),public','np.ones_like(x)],axis=1),public')])
    if charge:
        # A source pays the remaining uncompensated damage to a third account, without
        # altering victims' own contract or expected compensation. Re-optimize quotes.
        changes.append(('ledger52','terms.append(Term(k,(mean_damage-received)*6/32,enterprise,',
                        'terms.append(Term(k,(mean_damage-received)*6/32,enterprise+mean_damage-received,'))
    review.setup(codex,'full_public')
    import solve52 as solver
    import ledger52 as ledger
    from archive54 import tupleize
    from audit_support52 import audit
    from run53 import points
    with (bundle/'结果/封版公共损失逐政策.csv').open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if (r['攻击便利'],r['担责比'],r['责任'],r['灾难系数'])==('2.0','1.0','低','0.0')]
    ids = [('0','基准'),('3','全方式上限')]
    pairs=[]
    for ix,tool in ids:
        row=next(r for r in rows if (r['开放门槛'],r['工具'])==(ix,tool))
        cell=json.loads(gzip.decompress((bundle/'封版复核/full_public/cells'/(row['标识']+'.json.gz')).read_bytes()))
        args={k:(math.inf if v=='inf' else v) for k,v in cell['spec'].items()}
        args.update(attack_ratio=2.,kappa=1.)
        pairs.append((ledger.Spec(**args),tupleize(cell['result']['menu']),row['标识']))
    # Both alternatives use the same union; each solver filters infeasible plans.
    menu=tuple(solver.unique(pairs[0][1]+pairs[1][1]))
    for iteration in range(10):
        results=[solver.solve(sp,sp.cap,extra=menu,max_rounds=40) for sp,_,_ in pairs]
        audits=[audit(tuple(r['menu']),sp,sp.cap,r) if not r['complete'] or r['mixed_found'] else {}
                for (sp,_,_),r in zip(pairs,results)]
        include=tuple(z for a in audits for z in points(a))
        updated=tuple(solver.unique(menu+tuple(z for r in results for z in r['menu'])+include))
        if len(updated)==len(menu):break
        menu=updated
    else:raise RuntimeError('Common menu has not stabilized')
    report=[]
    for (sp,_,key),r,bounds in zip(pairs,results,audits):
        w=min(r['rows'],key=lambda z:z['welfare'])
        assert r['distributions_checked'] and max((b['gain'] for b in bounds.get('mixed',())),default=0)<.002
        assert r['residual'] is None or r['residual']<.002
        report.append(dict(id=key,W=w['welfare'],lower=w['welfare'] if r['complete'] else bounds.get('w1',[None])[0],
                           H=w['harm'],unpaid=w['unpaid'],x=w['capability'],res=r['residual'],paths=r['pure_count'],
                           complete=r['complete'],release_checked=r['distributions_checked'],mixed=r['mixed_found'],
                           mixed_regret=[b['gain'] for b in bounds.get('mixed',())],menu=len(r['menu'])))
    return dict(race=race,charge=charge,union=len(menu),rounds=iteration+1,policies=report,
                gain=report[1]['W']-report[0]['W'])

if __name__=='__main__':
    sys.dont_write_bytecode=True
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('C:/Users/admin/Documents/AI安全研究'))
    ap.add_argument('--case',nargs=2,type=int,metavar=('RACE','CHARGE'))
    args=ap.parse_args()
    if args.case:
        print(json.dumps(run(args.root.resolve(),*args.case),ensure_ascii=True))
    else:
        start=time.perf_counter()
        def worker(case):
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
            cmd=[sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--root',str(args.root.resolve()),'--case',*map(str,case)]
            return subprocess.check_output(cmd,env=env,encoding='utf-8').strip()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for result in pool.map(worker,[(1,0),(0,0),(1,1),(0,1)]):print(result,flush=True)
        print('seconds',round(time.perf_counter()-start,2))
