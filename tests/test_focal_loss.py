"""Focal classification parity, soft-target behavior, and missing-class paired CV."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from focal_analysis import paired_statistics, summarize_comparison, validate_pair
from segmentation_loss import FocalClassificationLoss
from train_yolo import ConvergingSegmentationTrainer, parse_args


class TestFocalClassification(unittest.TestCase):
    def test_gamma_zero_without_alpha_is_exact_bce_in_value_and_gradient(self):
        logits=torch.linspace(-4,4,28,dtype=torch.float64).reshape(2,2,7).requires_grad_()
        targets=torch.linspace(0,1,28,dtype=torch.float64).reshape_as(logits)
        expected=F.binary_cross_entropy_with_logits(logits,targets,reduction='none')
        actual=FocalClassificationLoss(gamma=0)(logits,targets)
        self.assertEqual(actual.shape,targets.shape)
        self.assertTrue(torch.equal(actual,expected))
        normalizer=targets.sum().clamp_min(1)
        first=torch.autograd.grad(expected.sum()/normalizer,logits,retain_graph=True)[0]
        second=torch.autograd.grad(actual.sum()/normalizer,logits)[0]
        self.assertTrue(torch.equal(first,second))

    def test_soft_targets_and_seven_class_alpha_match_elementwise_formula(self):
        logits=torch.linspace(-2,2,14).reshape(2,7).requires_grad_()
        targets=torch.linspace(.05,.95,14).reshape_as(logits)
        alpha=[.1,.2,.3,.4,.5,.6,.7]
        probability=logits.sigmoid()
        correct=targets*probability+(1-targets)*(1-probability)
        weight=targets*torch.tensor(alpha)+(1-targets)*(1-torch.tensor(alpha))
        expected=F.binary_cross_entropy_with_logits(logits,targets,reduction='none')*(1-correct).pow(2)*weight
        actual=FocalClassificationLoss(2,alpha)(logits,targets)
        torch.testing.assert_close(actual,expected)
        self.assertFalse(torch.equal(actual,FocalClassificationLoss(2,alpha)(logits,targets.round())))
        actual.sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_extreme_logits_and_fractional_gamma_have_finite_gradients(self):
        for dtype in (torch.float32,torch.float16):
            logits=torch.tensor([-1000.,1000.,-1000.,1000.],dtype=dtype,requires_grad=True)
            targets=torch.tensor([0.,1.,1.,0.],dtype=dtype)
            loss=FocalClassificationLoss(.5,[.25])(logits,targets).sum()
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(logits.grad).all())

    def test_invalid_parameters_are_rejected(self):
        for gamma,alpha in ((-1,None),(float('nan'),None),(2,[.1,.2]),(2,[1.1]),(2,[float('inf')])):
            with self.assertRaises(ValueError):
                FocalClassificationLoss(gamma,alpha)

    def test_cli_baseline_and_paired_mode(self):
        args=parse_args(['--dataset','fixture.json'])
        self.assertFalse(args.focal_loss)
        self.assertEqual(args.focal_gamma,2)
        self.assertIsNone(args.focal_alpha)
        args=parse_args(['--dataset','fixture.json','--cross-validate','--compare-focal',
                         '--focal-alpha','.1','.2','.3','.4','.5','.6','.7'])
        self.assertTrue(args.compare_focal)
        self.assertEqual(args.cv_runs,10)
        for flags in (['--compare-focal'],['--compare-focal','--cross-validate','--focal-loss'],
                      ['--focal-gamma','nan'],['--focal-alpha','.25'],
                      ['--focal-loss','--focal-alpha','.1','.2'],['--focal-loss','--evaluate']):
            with self.assertRaises(SystemExit):
                parse_args(['--dataset','fixture.json']+flags)

    def test_training_and_ema_receive_identical_persisted_focal_settings(self):
        trainer=object.__new__(ConvergingSegmentationTrainer)
        trainer.model=torch.nn.Linear(2,2)
        trainer.ema=SimpleNamespace(ema=torch.nn.Linear(2,2))
        trainer.classification_loss={'focal_loss':True,'focal_gamma':2.,'focal_alpha':[.25]}
        with tempfile.TemporaryDirectory() as tmp:
            trainer.save_dir=Path(tmp)
            with patch('ultralytics.models.yolo.segment.SegmentationTrainer._setup_train'), \
                    patch('segmentation_loss.CheckpointedSegmentationLoss') as factory:
                trainer._setup_train()
            self.assertEqual(factory.call_count,2)
            self.assertEqual(factory.call_args_list[0].kwargs,trainer.classification_loss)
            self.assertEqual(factory.call_args_list[1].kwargs,trainer.classification_loss)
            self.assertEqual(json.loads((trainer.save_dir/'classification_loss.json').read_text()),trainer.classification_loss)


def comparison_fixture():
    pairs=[]
    for index in range(3):
        seed=42+index
        support=[5,0,0,0,0,0 if index==0 else 4,0]
        pair={'run':index+1,'seed':seed}
        for arm in ('bce','focal'):
            arguments={'model':'yolov8n-seg.pt','seed':seed,'batch':1,'imgsz':64,
                       'mask_ratio':1,'project':arm,'name':'checkpoint'}
            common={'dataset_manifest_sha256':str(seed),'effective_arguments':arguments,
                    'checkpoint_sha256':arm+str(seed),'versions':{'torch':'fixture'}}
            report={'run':index+1,'seed':seed,'training':dict(copy.deepcopy(common),
                classification_loss={'name':arm,'gamma':2 if arm=='focal' else 0,'alpha':None},
                training_class_support=support,initial_checkpoint_sha256='stock',
                feature_dropout={'rate':0},mask_loss={'anchor_chunk_size':8},
                convergence={'settings':{'patience':10},'converged':True})}
            for split in ('val','test'):
                delta=(index+1)*.1 if arm=='focal' else 0
                metrics={f'metrics/{key}({kind})':.2+delta for kind in ('B','M')
                         for key in ('precision','recall','mAP50','mAP50-95')}
                rows=[]
                for class_id in range(7):
                    count=1 if class_id==0 else (0 if index==1 or split=='test' else 2) if class_id==5 else 0
                    value=.2+delta
                    values={key:value for key in ('precision','recall','mAP50','mAP50_95')}
                    # Stray zeros for absent classes must not become evidence of evaluability.
                    rows.append({'class_id':class_id,'labelled_instances':count,
                                 'box':values if count else dict.fromkeys(values,0.),
                                 'mask':values if count else dict.fromkeys(values,0.)})
                evaluation=dict(copy.deepcopy(common),eval_split=split,metrics=metrics,per_class_metrics=rows)
                evaluation['effective_arguments']['model']=arm+'-trained.pt'
                report[split]=evaluation
            pair[arm]=report
        pairs.append(pair)
    return pairs


class TestPairedFocalComparison(unittest.TestCase):
    def test_missing_class_pairs_and_unseen_training_strata(self):
        with tempfile.TemporaryDirectory() as tmp:
            result=summarize_comparison(comparison_fixture(),tmp)
            def row(class_id,split='val',stratum='all'):
                return next(row for row in result['per_class'] if row['class_id']==class_id and
                            row['split']==split and row['stratum']==stratum and row['metric']=='mask/mAP50_95')
            dip=row(5)
            self.assertEqual(dip['n_pairs'],2)
            self.assertEqual(dip['missing_evaluation_runs'],1)
            self.assertEqual(dip['unseen_training_evaluable_runs'],1)
            self.assertAlmostEqual(dip['delta_mean'],.2)
            self.assertAlmostEqual(dip['delta_std'],(.02)**.5)
            self.assertEqual(row(5,stratum='seen_in_training')['n_pairs'],1)
            self.assertEqual(row(5,stratum='unseen_in_training')['n_pairs'],1)
            self.assertIsNone(row(5,stratum='seen_in_training')['delta_std'])
            self.assertEqual(row(5,'test')['n_pairs'],0)
            self.assertIsNone(row(5,'test')['delta_mean'])
            self.assertIsNone(row(6)['bce_mean'])
            for name in ('summary.json','metrics.csv','per_class_effects.csv','focal_effect.png','report.md'):
                self.assertTrue((Path(tmp)/name).is_file())

    def test_mismatched_protocol_or_provenance_is_rejected(self):
        for field,value in (('seed',99),):
            pair=comparison_fixture()[0]
            pair['focal'][field]=value
            with self.assertRaises(ValueError):
                validate_pair(pair)
        pair=comparison_fixture()[0]
        pair['focal']['training']['effective_arguments']['batch']=2
        with self.assertRaisesRegex(ValueError,'protocols differ'):
            validate_pair(pair)
        pair=comparison_fixture()[0]
        pair['focal']['test']['checkpoint_sha256']='unrelated'
        with self.assertRaisesRegex(ValueError,'trained checkpoint'):
            validate_pair(pair)
        pair=comparison_fixture()[0]
        pair['focal']['run']=99
        with self.assertRaisesRegex(ValueError,'run identities'):
            validate_pair(pair)

    def test_unknown_class_support_is_not_silently_accepted(self):
        pair=comparison_fixture()[0]
        del pair['focal']['val']['per_class_metrics'][5]['labelled_instances']
        with self.assertRaisesRegex(ValueError,'evaluation class counts'):
            validate_pair(pair)

    def test_zero_effect_is_valid_and_undefined_effect_stays_null(self):
        self.assertEqual(paired_statistics([(0.,0.),(0.,0.)])['n_pairs'],2)
        self.assertEqual(paired_statistics([(0.,0.),(0.,0.)])['delta_mean'],0)
        self.assertIsNone(paired_statistics([])['delta_mean'])
        self.assertIsNone(paired_statistics([(.1,.2)])['delta_std'])


if __name__=='__main__':
    unittest.main()
