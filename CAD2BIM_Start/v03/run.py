"""Run only public samples. Export and AI review never receive reference data."""
import argparse,sys,traceback,os
from views import CASES,HOME,DATA,prepare,read,save
from assemble import hypotheses,assemble,postcheck,build
import deepseek_review as ai
def run_case(key,args):
    prepare(key)
    d=HOME/key
    opts=hypotheses(d)
    save(d/'plans.json',opts)
    req=ai.identify(opts,read(d/'details.json'),read(d/'beam_labels.json'))
    pre=ai.review(d,req,args.live,args.model,args.refresh)
    trial,check=assemble(d,opts)
    build.export(trial,d/'trial.ifc')
    qa=postcheck(d,trial,check)
    post=ai.review(d,ai.inspect_model(qa,trial,pre),args.live,args.model,args.refresh)
    review=dict(stage_status=[pre['status'],post['status']],
                priority_queue=sorted([dict(stage=s,**f) for s,resp in [('identify',pre),('inspect',post)] for f in resp['findings']],key=lambda f:-f['priority']))
    save(d/('online' if args.live else 'offline')/'queue.json',review)
    return review
def evaluate_case(key):
    import evaluate,ifcopenshell,ifcopenshell.validate
    d=HOME/key
    logger=ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(ifcopenshell.open(str(d/'trial.ifc')),logger)
    report={'validation_issues':len(logger.statements)}
    save(d/'ifc_validate.json',report)
    if logger.statements:raise ValueError('IFC schema issues')
    save(d/'reference_sections.json',evaluate.sections(DATA/key/'reference.ifc'))
    evaluate.compare(d,d/'trial.ifc')
    m=read(d/'trial_metrics.json')
    if any(m['errors'].values()):raise ValueError('invalid section')
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--case',choices=CASES);ap.add_argument('--qa',action='store_true')
    ap.add_argument('--live',action='store_true');ap.add_argument('--refresh',action='store_true')
    ap.add_argument('--model',choices=['deepseek-flash','deepseek-v4-pro'],default=ai.MODEL)
    args=ap.parse_args()
    if args.live and not ai.secret():ap.error('Set DEEPSEEK_API_KEY in your Windows user environment. No request sent.')
    if args.refresh and not args.live:ap.error('--refresh requires --live')
    cases=[args.case] if args.case else CASES
    run={};failed=False
    for key in cases:
        try:
            q=run_case(key,args)
            run[key]=dict(result='built',ai=q['stage_status'])
            if args.live and q['stage_status']!=['ok','ok']:failed=True
        except Exception as e:
            run[key]=dict(result='failed',error=type(e).__name__);failed=True;traceback.print_exc()
    if args.qa:
        for key in cases:
            if run[key]['result']!='built':continue
            try:
                evaluate_case(key);run[key]['result']='checked'
            except Exception as e:
                run[key].update(result='qa_failed',error=type(e).__name__);failed=True;traceback.print_exc()
    name=('online' if args.live else 'offline')+'_'+(args.case or 'all')
    save(HOME.parent/(name+'.json'),run);print(run,flush=True)
    if not args.case and args.qa and all(s['result']=='checked' for s in run.values()):
        from review_page import render
        render()
    if failed:sys.exit(1)
if __name__=='__main__':main()

