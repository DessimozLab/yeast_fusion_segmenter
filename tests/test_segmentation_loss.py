"""Memory-bounded mask loss must preserve stock values and gradients."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from ultralytics.utils.loss import v8SegmentationLoss

from segmentation_loss import CheckpointedSegmentationLoss
from train_yolo import ConvergingSegmentationTrainer


class TestCheckpointedSegmentationLoss(unittest.TestCase):
    def compare(self, overlap, gradients):
        torch.manual_seed(42)
        foreground=torch.ones(2,19,dtype=torch.bool)
        foreground[1]=False
        indices=torch.arange(19).repeat(2,1)%3
        boxes=torch.tensor([2.,3.,13.,10.]).repeat(2,19,1)
        proto=torch.randn(2,4,12,16,requires_grad=gradients)
        coeff=torch.randn(2,19,4,requires_grad=gradients)
        proto_copy=proto.detach().clone().requires_grad_(gradients)
        coeff_copy=coeff.detach().clone().requires_grad_(gradients)
        mask_map=torch.randint(0,4,(2,12,16)).float()
        batch_idx=torch.tensor([0,0,0,1,1,1])
        masks=mask_map if overlap else torch.stack([mask_map[i//3]==(i%3+1) for i in range(6)]).float()
        original=object.__new__(v8SegmentationLoss); original.overlap=overlap
        chunked=object.__new__(CheckpointedSegmentationLoss); chunked.overlap=overlap
        args=(foreground,masks,indices,boxes,batch_idx)
        size=torch.tensor([12.,16.])
        if gradients:
            expected=original.calculate_segmentation_loss(*args,proto,coeff,size)
            actual=chunked.calculate_segmentation_loss(*args,proto_copy,coeff_copy,size)
            expected.backward(); actual.backward()
            torch.testing.assert_close(actual,expected)
            torch.testing.assert_close(proto.grad,proto_copy.grad)
            torch.testing.assert_close(coeff.grad,coeff_copy.grad)
            self.assertIsNotNone(proto_copy.grad[1])
        else:
            with torch.no_grad():
                expected=original.calculate_segmentation_loss(*args,proto,coeff,size)
                actual=chunked.calculate_segmentation_loss(*args,proto_copy,coeff_copy,size)
            torch.testing.assert_close(actual,expected)

    def test_overlapping_masks_loss_and_gradients(self):
        self.compare(True,True)

    def test_nonoverlapping_masks_loss_and_gradients(self):
        self.compare(False,True)

    def test_validation_without_gradients(self):
        self.compare(True,False)

    def test_training_loss_helper_is_excluded_from_checkpoint_and_restored(self):
        trainer=object.__new__(ConvergingSegmentationTrainer)
        model=torch.nn.Linear(2,2)
        criterion=object.__new__(CheckpointedSegmentationLoss)
        model.criterion=criterion
        trainer.ema=SimpleNamespace(ema=model)
        def save():
            self.assertFalse(hasattr(model,'criterion'))
        with patch('ultralytics.models.yolo.segment.SegmentationTrainer.save_model',side_effect=save):
            trainer.save_model()
        self.assertIs(model.criterion,criterion)
        with patch('ultralytics.models.yolo.segment.SegmentationTrainer.save_model',side_effect=OSError('injected')):
            with self.assertRaises(OSError):
                trainer.save_model()
        self.assertIs(model.criterion,criterion)


if __name__=='__main__':
    unittest.main()
