"""Contract and failure-mode regressions for the farm scenarios."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from offroad_farm import _layout, oracle, score


class FarmTest(unittest.TestCase):
    def test_seeded_oracles(self):
        for name in ('A1','A2','A3','A4'):
            for seed in range(1,7):
                with self.subTest(name=name,seed=seed):
                    task=_layout(name,seed)
                    trace,events=oracle(task)
                    result=score(task,trace,events)
                    self.assertTrue(result['success'],result)
                    if name=='A1':
                        self.assertLess(max(h['heading_deg'] for h in result['primary']),.01)

    def test_weeding_requires_hits_on_all_plots(self):
        task=_layout('A1',3)
        trace,events=oracle(task)
        depleted=[e for e in events if e.get('id','').startswith('southwest') or e['type']!='plant_hit']
        self.assertFalse(score(task,trace,depleted)['success'])

    def test_occulted_or_false_fence_claim(self):
        task=_layout('A3',1)
        trace,events=oracle(task)
        self.assertFalse(score(task,trace,[e for e in events if e['type']!='visible'])['success'])
        report=next(e for e in events if e['type']=='file_report')
        report['report']['damage_xy_m']=[report['report']['damage_xy_m'][0]]*2
        self.assertFalse(score(task,trace,events)['success'])

    def test_missing_pass_and_bad_map(self):
        task=_layout('A4',1)
        trace,events=oracle(task)
        event=next(e for e in events if e['type']=='field_map')
        event['lanes']=[[[0.,0.],[1.,0.]]]*4
        self.assertFalse(score(task,trace,events)['success'])
        event['lanes']=task['lanes'][:3]
        self.assertFalse(score(task,trace,events)['success'])

    def test_lane_fault_silence_false_positive_and_overlap(self):
        for seed in (1,2):
            task=_layout('A2',seed);trace,events=oracle(task)
            if task['fault']=='none':
                events.append(dict(t=10.,type='file_report',report={'fault':'pipe'}))
            else:
                bad=[e for e in events if e['type']!='file_report']
                self.assertFalse(score(task,trace,bad)['success'])
                p=dict(trace[-1],x=task['fault_xy'][0],y=0.,yaw=0.)
                trace.append(p)
            self.assertFalse(score(task,trace,events)['success'])
