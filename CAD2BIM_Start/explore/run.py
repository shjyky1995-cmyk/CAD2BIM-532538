"""Entry point, run with Python 3.13. No competition submission or cloud calls."""
import argparse,subprocess,sys
from pathlib import Path
from scan import ROOT,OUT,read
def run(script,*args):
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name(script+'.py')),*args],check=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',action='store_true',help='reuse normalized inputs with the same SHA-256')
    parser.add_argument('--jobs',default='3')
    parser.add_argument('--qa',action='store_true',help='independent sample evaluation and offline viewer')
    args=parser.parse_args()
    if not args.cache:run('scan','--jobs',args.jobs)
    import hashlib
    files=[p for p in OUT.glob('*/*/*.json') if p.stem in ('architecture','structure')]
    if len(files)!=30:raise ValueError('Expected 30 intake profiles in this study')
    for p in files:
        q=read(p)
        if hashlib.sha256((ROOT/q['file']).read_bytes()).hexdigest()!=q['sha256']:raise ValueError('Stale intake: run without --cache')
    run('locate')
    unresolved=[p.parent for p in OUT.glob('*/*/view.json') if read(p)['status']!='located']
    if unresolved:raise ValueError(f'Unresolved views, review before batch fusion: {unresolved}')
    run('evidence')
    run('semantic')
    run('build','--ifc')
    run('align')
    run('fuse')
    if args.qa:
        run('evaluate','--reference')
        run('evaluate','--model','fused.ifc')
        run('checks')
        run('report')

