"""Apply the experimental Phase 4C.5 hierarchy to one photo."""
import argparse
import json
from pathlib import Path

from PIL import Image

from experiments.phase4c4.annotations import load
from experiments.phase4c4.pipeline import Filter
from experiments.phase4c4.regions import RegionDetector
from experiments.phase4c5.pipeline import CropHierarchy, CropPolicy, ObservedReader


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("image","screen","reading","digits","preprocessing"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--digit-policy",type=Path)
    parser.add_argument("--unit",choices=("mg/dL","mmol/L"),default="mg/dL")
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    resize=CropPolicy(**load(args.preprocessing)["policy"])
    filter_policy=load(args.digit_policy) if args.digit_policy else {"iou_threshold":.30,"confidence":.28,"digit_aware":False}
    policy=Filter(**{k:filter_policy[k] for k in ("iou_threshold","confidence","digit_aware")})
    screen=RegionDetector(args.screen,"screen",device=args.device)
    region=RegionDetector(args.reading,"reading",device=args.device)
    reader=ObservedReader(args.digits,policy,device=args.device)
    resize.configure(reader.model)
    pipeline=CropHierarchy(screen,region,reader,resize)
    with Image.open(args.image) as photo:
        result=pipeline.run(photo,args.unit)
    result["digit_forward_count"]=len(reader.passes)
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
