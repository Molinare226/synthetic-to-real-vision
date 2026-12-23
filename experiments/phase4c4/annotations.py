"""Freeze the existing Phase 4C.3 images and prepare geometric localisation labels."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from PIL import Image,ImageDraw,ImageFont

ROOT=Path("artifacts/phase4c3")
TILE=180
STRIDE=185
ROW=202


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")


def save_csv(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def bbox_valid(box,w,h):
    return 0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h


def contains(outer,inner):
    return outer[0]<=inner[0] and outer[1]<=inner[1] and outer[2]>=inner[2] and outer[3]>=inner[3]


def envelope(boxes):
    return [min(x[0] for x in boxes),min(x[1] for x in boxes),max(x[2] for x in boxes),max(x[3] for x in boxes)]


def contact(root,records,annotation=None):
    out=root/"local_only"
    out.mkdir(parents=True,exist_ok=True)
    font=ImageFont.load_default(size=13)
    for split in ("train","val"):
        recs=[r for r in records if r["split"]==split]
        for offset in range(0,len(recs),12):
            canvas=Image.new("RGB",(4*STRIDE,3*ROW),"#e3ebe7")
            d=ImageDraw.Draw(canvas)
            for i,r in enumerate(recs[offset:offset+12]):
                x,y=i%4*STRIDE,i//4*ROW
                with Image.open(r["file"]) as src:
                    photo=src.convert("RGB").resize((TILE,TILE),Image.Resampling.LANCZOS)
                canvas.paste(photo,(x,y))
                for p in range(20,TILE,20):
                    d.line((x+p,y,x+p,y+3),fill="yellow")
                    d.line((x,y+p,x+3,y+p),fill="yellow")
                if annotation and r["id"] in annotation:
                    s,t=annotation[r["id"]]
                    d.rectangle((x+s[0],y+s[1],x+s[2],y+s[3]),outline="#58ff9b",width=1)
                    truth=[x+t[0]*TILE/r["width"],y+t[1]*TILE/r["height"],
                           x+t[2]*TILE/r["width"],y+t[3]*TILE/r["height"]]
                    d.rectangle(truth,outline="#50b3ff",width=1)
                d.text((x+5,y+TILE+1),r["id"]+"  "+r["label"],fill="#20302d",font=font)
            canvas.save(out/f"{'verified' if annotation else 'mark'}_{split}_{offset//12+1:02}.jpg",quality=95)


def bind(out,marks):
    real=load(ROOT/"REAL_SELECTED.json")
    manual={r["id"]:[float(r[k]) for k in ("x1","y1","x2","y2")] for r in rows(marks)}
    if set(manual)!={r["id"] for r in real}:
        raise ValueError("Manual labels must cover the fixed source roster")
    ready=[]
    overlay={}
    errors=[]
    for r in real:
        if digest(Path(r["file"]))!=r["sha256"]:
            raise ValueError(f"Real hash mismatch {r['id']}")
        width,height=r["width"],r["height"]
        x1,y1,x2,y2=manual[r["id"]]
        screen=[math.floor(x1*width/TILE),math.floor(y1*height/TILE),
                math.ceil(x2*width/TILE),math.ceil(y2*height/TILE)]
        reading=envelope([o["xyxy"] for o in r["objects"]])
        overlay[r["id"]]=(manual[r["id"]],reading)
        if not bbox_valid(screen,width,height) or not contains(screen,reading):
            errors.append((r["id"],manual[r["id"]],[round(x*TILE/(width if i%2==0 else height),1) for i,x in enumerate(reading)]))
        ready.append(dict(**r,screen_xyxy=screen,reading_xyxy=reading,screen_polygon=None,
                          annotation_status="manual inner LCD box and visually verified primary digit envelope"))
    contact(out,real,overlay)
    if errors:
        raise ValueError(f"Review real annotations where digit envelope exceeds the screen: {errors}")
    synth_rows=load(ROOT/"dataset/SYNTHETIC_TRAIN_ROWS.json")
    ledger={r["id"]:r for r in rows(ROOT/"dataset/SYNTHETIC_DATASET_MANIFEST.csv")}
    if len(ledger)!=732 or len(synth_rows)!=732:
        raise ValueError("Synthetic dataset count changed")
    for r in synth_rows:
        source=ROOT/"dataset"/r["path"]
        if digest(source)!=r["sha256"]:
            raise ValueError(f"Synthetic image hash mismatch {r['id']}")
        info=load(ROOT/"dataset"/ledger[r["id"]]["annotation"])
        screen,reading=info["screen_bbox"],info["reading_bbox"]
        if not bbox_valid(screen,r["width"],r["height"]) or not contains(screen,reading):
            raise ValueError(f"Invalid synthetic geometry {r['id']}")
        ready.append(dict(**r,file=source.as_posix(),screen_xyxy=screen,reading_xyxy=reading,
                          screen_polygon=info["screen_polygon"],
                          annotation_status="reused verified Phase 4C.3 annotation"))
    counts={split:sum(r["origin"]==origin and r["split"]==part for r in ready) for split,origin,part in
            (("synthetic_train","synthetic","train"),("real_train","real","train"),("real_val","real","val"))}
    if counts!=dict(synthetic_train=732,real_train=43,real_val=24):
        raise ValueError(f"Dataset roster changed {counts}")
    train_groups={r["source_group"] for r in ready if r["split"]=="train"}
    val_groups={r["source_group"] for r in ready if r["split"]=="val"}
    if train_groups & val_groups:
        raise ValueError("Cross-split source-group overlap")
    save(out/"ANNOTATIONS_LOCAL.json",ready)
    basic=[dict(id=r["id"],origin=r["origin"],split=r["split"],source_group=r["source_group"],sha256=r["sha256"],
                width=r["width"],height=r["height"],status=r["annotation_status"]) for r in ready]
    save_csv(out/"SCREEN_ANNOTATION_MANIFEST.csv",[dict(**m,xyxy=json.dumps(r["screen_xyxy"]),
                 polygon=json.dumps(r["screen_polygon"])) for m,r in zip(basic,ready)])
    save_csv(out/"READING_REGION_ANNOTATION_MANIFEST.csv",[dict(**m,xyxy=json.dumps(r["reading_xyxy"]),
                 screen_crop_xyxy=json.dumps([r["reading_xyxy"][i]-r["screen_xyxy"][i%2] for i in range(4)]))
                  for m,r in zip(basic,ready)])
    print(counts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("contact","bind"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--marks",type=Path)
    a=p.parse_args()
    if a.action=="contact":
        contact(a.root,load(ROOT/"REAL_SELECTED.json"))
    else:
        bind(a.root,a.marks)
