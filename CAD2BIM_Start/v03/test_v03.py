"""Offline regression. Fixtures never call a paid API."""
import tempfile,unittest,json
from unittest.mock import patch
from assemble import *
import deepseek_review as ai
class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.d=Path(self.temp.name)
        self.q=dict(stage='inspect',facts=[dict(id='M1',category='test')])
        self.valid=dict(findings=[dict(id='M1',issue='axis',priority=2,reason='check')])
    def test_no_network_by_default(self):
        with patch.object(ai,'request',side_effect=AssertionError('network')) as m:
            self.assertEqual(ai.review(self.d,self.q)['status'],'not_called')
            m.assert_not_called()
    def test_response_and_cache(self):
        def send(body):
            self.assertEqual(body['model'],'deepseek-flash')
            return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps(self.valid)}}]}
        self.assertEqual(ai.review(self.d,self.q,True,transport=send)['status'],'ok')
        self.assertEqual(ai.review(self.d,self.q,True,transport=lambda x: self.fail())['findings'],self.valid['findings'])
    def test_reject(self):
        for bad in [dict(id='S99'),dict(priority=100),dict(points=[3,4]),dict(issue='change_size')]:
            with self.assertRaises(ValueError):ai.validate({'findings':[dict(self.valid['findings'][0],**bad)]},self.q)
    def test_incomplete(self):
        for v in ['','{}','{','   ']:
            result=ai.review(self.d,self.q,True,transport=lambda body:dict(choices=[dict(finish_reason='stop',message=dict(content=v))]))
            self.assertEqual(result['status'],'unavailable')
    def test_failed_secret_not_echoed(self):
        def fail(body):raise RuntimeError('testsecret')
        result=ai.review(self.d,self.q,True,transport=fail)
        self.assertNotIn('testsecret',str(result))
    def test_details_nested(self):
        raw=dict(records=[['L','COLUMN','CONTINUOUS','AB/7/2',[[1,1],[2,2]]],['L','COLUMN','CONTINUOUS','AC/7/2',[[1,1],[2,2]]]],
                 inserts=[['AB','node','A-Detl-Thin',[0,0]]])
        from views import detail_filter,caption
        filtered,log,_=detail_filter(raw,'architecture')
        self.assertEqual([v[3] for v in filtered['records']],['AC/7/2'])
        self.assertTrue(caption('楼梯大样图'));self.assertFalse(caption('详见楼梯大样图'))
    def test_unsupported_source(self):
        with self.assertRaises(ValueError):select([])
        with self.assertRaises(ValueError):prepare('../preliminary')
    def test_samples(self):
        for k in CASES:
            with self.subTest(sample=k):
                d=HOME/k;t=read(d/'trial.json');m=read(d/'trial_metrics.json')
                self.assertFalse(read(d/'qa.json')['errors'])
                self.assertFalse(read(d/'ifc_validate.json')['validation_issues'])
                cols=[v for v in t['items'] if v['kind']=='column']
                self.assertTrue(cols and all(v['via']=='structure' and v['source'] for v in cols))
                self.assertTrue(all(v['handle'] for v in read(d/'beam_labels.json')))
                for stage in ('identify','inspect'):
                    body=read(d/(stage+'_request.json'))
                    self.assertFalse(any(x in json.dumps(body) for x in ['API_KEY','authorization','reference.ifc','points','source_path']))
                for cls in ('wall','column'):
                    for z in ('300','1000','2300'):
                        self.assertTrue(0<m[cls][z]['iou']<=1)
                        self.assertEqual(m[cls][z]['n_candidate'],sum(v['kind']==cls for v in t['items']))
    def test_column_source_invariant(self):
        d=HOME/'004';o=read(d/'plans.json');cols,used,notes=select(o)
        arch=build.generate(d)['items'];arch=[v for v in arch if v['kind']=='column']
        before=json.dumps(cols)
        for c in arch:c['points']=[[x+1000,y] for x,y in c['points']]
        audit(cols,arch)
        self.assertEqual(json.dumps(cols),before)
        self.assertGreater(len(used),1)
        self.assertTrue(any(n['code']=='axis_disagreement' for n in notes))
if __name__=='__main__':unittest.main(verbosity=2)

