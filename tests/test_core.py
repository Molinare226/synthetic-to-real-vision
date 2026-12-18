import unittest
from collections import defaultdict
from pathlib import Path
import torch
from PIL import Image
from segment_ocr.models import CHARSET,decode
from segment_ocr.data import load_records,preprocess,reading_crop
from segment_ocr.metrics import edit_distance,box_iou

class CoreTests(unittest.TestCase):
    def test_ctc_blank_separates_repeated_digits(self):
        # 1, 1 collapses; 1, blank, 1 preserves the repeated digit.
        one=CHARSET.index('1')+1;dot=CHARSET.index('.')+1
        sequence=[one,one,0,one,dot,0]
        probs=torch.full((1,len(sequence),len(CHARSET)+1),-100.)
        for i,k in enumerate(sequence):probs[0,i,k]=0
        self.assertEqual(decode(probs,torch.tensor([len(sequence)])),['11.'])
    @unittest.skipUnless((Path(__file__).resolve().parents[1]/'data/processed/manifest.json').is_file(), 'Prepare the electricity dataset to run split checks')
    def test_group_and_reading_and_duplicate_isolation(self):
        for key in ['group_id','reading','sha256','pixel_sha256']:
            seen=defaultdict(set)
            for r in load_records():seen[r[key]].add(r['split'])
            self.assertTrue(all(len(v)==1 for v in seen.values()),key)
    @unittest.skipUnless((Path(__file__).resolve().parents[1]/'data/processed/manifest.json').is_file(), 'Prepare the electricity dataset to run label checks')
    def test_ctc_alignment_for_every_label(self):
        for r in load_records():
            needed=len(r['reading'])+sum(a==b for a,b in zip(r['reading'],r['reading'][1:]))
            self.assertLessEqual(needed,24)
    def test_crop_clips_to_image(self):
        im=Image.new('RGB',(100,50))
        crop=reading_crop(im,[0,0,100,50])
        self.assertEqual(crop.size,im.size)
        tensor,length=preprocess(crop)
        self.assertEqual(tuple(tensor.shape),(3,64,384));self.assertEqual(length,24)
    def test_metrics_count_decimal_and_leading_zero(self):
        self.assertEqual(edit_distance('001.2','01.2'),1)
        self.assertEqual(edit_distance('123.4','1234'),1)
        self.assertEqual(box_iou([0,0,10,10],[0,0,10,10]),1.)
        self.assertEqual(box_iou([0,0,10,10],[20,20,30,30]),0.)

if __name__=='__main__':unittest.main()
