"""Full-field preparation and explicit, auditable training downsampling."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import h5py
import numpy as np
from PIL import Image

from annotation_cycle import digest, load_prepared, validate_contract
from build_dataset import main as build_dataset, parse_args as build_args, build_prepare_argv
from prepare_yolo_data import mask_to_contour_file
from train_yolo import parse_args, resolve_data_path, resolve_resolution, train_model


class TestNativeResolution(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.parent=Path(temporary.name)
        self.raw=self.parent/'raw'
        images=self.raw/'other/images/tiff'; images.mkdir(parents=True)
        annotations=self.raw/'other/annotations'; annotations.mkdir(parents=True)
        pixels=np.arange(1104*1408,dtype=np.uint16).reshape(1104,1408)
        Image.fromarray(pixels).save(images/'field__bf.tiff')
        mask=np.zeros((1104,1408),dtype=np.uint16)
        mask[1060:1090,1330:1370]=6001
        self.annotation=annotations/'field__mask.h5'
        with h5py.File(self.annotation,'w') as handle:
            handle.create_group('FOV0').create_dataset('T0',data=mask)

    def build(self,name='native',extra=()):
        info=self.parent/(name+'.json')
        build_dataset(['--name',name,'--raw-root',str(self.raw),
                       '--output-dir',str(self.parent/name),'--dataset-info',str(info),
                       '--val-split','0','--test-split','0',*extra])
        return info

    def test_full_field_and_edge_annotation_survive_default_build(self):
        original=digest(self.annotation)
        info,root,_=load_prepared(self.build())
        validate_contract(info,root,require_version=True)
        self.assertEqual(info['preprocessing']['crop_size'],None)
        self.assertFalse(info['preprocessing']['spatial_downsampling'])
        image=root/'train/images/other_field.png'
        with Image.open(image) as frame:
            self.assertEqual(frame.size,(1408,1104))
        label=(root/'train/labels/other_field.txt').read_text().split()
        self.assertEqual(label[0],'6')
        self.assertGreater(min(map(float,label[1::2])),.9)
        self.assertGreater(min(map(float,label[2::2])),.95)
        self.assertLessEqual(max(map(float,label[1:])),1)
        self.assertEqual(digest(self.annotation),original)

    def test_direct_contour_conversion_no_longer_has_hidden_1024_crop(self):
        with h5py.File(self.annotation) as handle:
            mask=handle['FOV0/T0'][()]
        output=self.parent/'contours.txt'
        mask_to_contour_file(mask,output)
        self.assertTrue(output.read_text().startswith('6 '))

    def test_explicit_legacy_crop_still_works_and_cannot_resume_native(self):
        self.build()
        image=self.parent/'native/train/images/other_field.png'
        expected=digest(image)
        with self.assertRaisesRegex(ValueError,'changed preprocessing'):
            self.build(extra=('--resume','--crop-size','1024'))
        self.assertEqual(digest(image),expected)
        info,root,_=load_prepared(self.build('cropped',('--crop-size','1024')))
        images=list(root.rglob('other_field.png'))
        self.assertEqual(len(images),1)
        with Image.open(images[0]) as frame:
            self.assertEqual(frame.size,(1024,1024))
        self.assertEqual(info['preprocessing']['crop_size'],1024)

    def test_resolution_automatic_and_small_size_requires_opt_in(self):
        path=self.build()
        args=parse_args(['--dataset',str(path),'--annotated-only'])
        policy=resolve_resolution(args,resolve_data_path(args))
        self.assertEqual(args.img_size,1408)
        self.assertFalse(policy['allow_downsampling'])
        self.assertEqual(args.mask_ratio,1)
        small=parse_args(['--dataset',str(path),'--img-size','1024'])
        with self.assertRaisesRegex(ValueError,'would downsample'):
            resolve_resolution(small,resolve_data_path(small))
        small=parse_args(['--dataset',str(path),'--downsample','--img-size','1024','--mask-ratio','4'])
        self.assertTrue(resolve_resolution(small,resolve_data_path(small))['allow_downsampling'])
        self.assertEqual(small.img_size,1024)

    def test_stride_rounding_does_not_undershoot_native_size(self):
        path=self.build()
        args=parse_args(['--dataset',str(path),'--img-size','1401'])
        resolve_resolution(args,resolve_data_path(args))
        self.assertEqual(args.img_size,1408)

    def test_builder_does_not_silently_request_a_crop(self):
        command,_,_=build_prepare_argv(build_args(['--name','native']))
        self.assertNotIn('--crop-size',command)

    def test_mask_downsampling_requires_explicit_permission(self):
        with self.assertRaises(SystemExit):
            parse_args(['--dataset','fixture.json','--mask-ratio','4'])

    def test_training_defaults_preserve_field_and_spatial_augmentation_is_explicit(self):
        path=self.build()
        fake=MagicMock()
        fake.trainer.save_dir=self.parent/'fake-training'
        weights=fake.trainer.save_dir/'weights'
        weights.mkdir(parents=True)
        (weights/'best.pt').write_bytes(b'test-only-checkpoint')
        for name,flags,rotation,scale in (('native',[],0,0),
                                         ('spatial',['--spatial-augmentation'],180,.1),
                                         ('zoom',['--zoom-augmentation'],180,.5)):
            args=parse_args(['--dataset',str(path),'--epochs','1','--device','cpu',
                             '--output',str(self.parent/(name+'.pt')),*flags])
            with patch('train_yolo.YOLO',return_value=fake), patch('train_yolo.write_run_report'):
                train_model(args)
            options=fake.train.call_args.kwargs
            self.assertEqual(options['imgsz'],1408)
            self.assertEqual(options['mask_ratio'],1)
            self.assertEqual(options['degrees'],rotation)
            self.assertEqual(options['scale'],scale)
            self.assertEqual(options['flipud'],.5)
            self.assertTrue(options['deterministic'])


if __name__=='__main__':
    unittest.main()
