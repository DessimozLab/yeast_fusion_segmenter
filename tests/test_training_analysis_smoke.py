"""Opt-in real CPU train/eval orchestration on a synthetic software fixture, not biology."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from tests import test_cross_validation as fixtures
from annotation_cycle import load_prepared, write_info


@unittest.skipUnless(os.environ.get('YFS_RUN_TRAINING_SMOKE')=='1', 'opt-in CPU training smoke test')
class TestTrainingAnalysisSmoke(unittest.TestCase):
    def test_cv_and_dropout_cli_end_to_end(self):
        fixture=fixtures.TestCrossValidation()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        root=fixture.parent
        # Seed 42 holds out the sole synthetic dip acquisition; seed 43 keeps it in training.
        (fixture.root/'train/labels/other_b.txt').write_text('5 0.2 0.2 0.8 0.2 0.8 0.8\n')
        info,source,config=load_prepared(fixture.manifest)
        write_info(info,config,source,fixture.manifest,'source')
        hyp=root/'hyp.yaml'
        hyp.write_text('lr0: 0.001\nnbs: 2\nwarmup_epochs: 0\nmosaic: 0\nclose_mosaic: 0\n')
        env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        common=[sys.executable,'train_yolo.py','--dataset',str(fixture.manifest),
                '--model','yolov8n-seg.pt','--epochs','2','--batch-size','2','--img-size','64',
                '--device','cpu','--workers','0','--seed','42','--hyp',str(hyp),
                '--lr-patience','0','--min-lr','0.001','--convergence-patience','1']
        for name,flags in (('cv',['--cross-validate','--compare-focal','--cv-runs','2','--cv-output',str(root/'cv')]),
                           ('sweep',['--dropout-sweep','--dropout-rates','0','0.5','--dropout-runs','2',
                                     '--sweep-output',str(root/'sweep')])):
            with (root/(name+'.log')).open('w') as log:
                process=subprocess.run(common+flags,cwd=str(Path(__file__).resolve().parents[1]),
                                       env=env,stdout=log,stderr=subprocess.STDOUT,timeout=240)
            if process.returncode:
                self.fail((root/(name+'.log')).read_text()[-18000:])
            summary=json.loads((root/name/'summary.json').read_text())
            self.assertTrue(summary['metrics'])
            self.assertTrue((root/name/'report.md').is_file())
        cv=json.loads((root/'cv/summary.json').read_text())
        for pair in cv['runs']:
            for name in ('bce','focal'):
                report=pair[name]
                self.assertEqual(len(report['training']['convergence']['history']),2)
                self.assertEqual(report['training']['classification_loss']['name'],name)
                self.assertIn('per_class_metrics',report['test'])
        dip=next(row for row in cv['per_class'] if row['split']=='val' and row['class_id']==5 and
                 row['stratum']=='all' and row['metric']=='mask/mAP50_95')
        self.assertEqual(dip['n_pairs'],1)
        self.assertEqual(dip['missing_evaluation_runs'],1)
        self.assertEqual(dip['unseen_training_evaluable_runs'],1)
        self.assertIsNone(dip['delta_std'])
        sweep=json.loads((root/'sweep/summary.json').read_text())
        for rate in sweep['rates']:
            for report in rate['summary']['runs']:
                self.assertEqual(report['training']['feature_dropout']['rate'],rate['dropout_rate'])


if __name__=='__main__':
    unittest.main()
