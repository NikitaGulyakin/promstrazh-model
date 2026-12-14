"""Reproduce the fixed-threshold check on the COCO test archive."""
import argparse
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image
from infer import PromStrazh

LABELS = {'hardhat', 'safety vest', 'no-hardhat', 'no-safety vest', 'no-mask', 'mask', 'person', 'gloves', 'safety shoes', 'excavators', 'wheel loader', 'dump truck'}

def overlap(a,b):
    common = max(0, min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area_a = (a[2]-a[0])*(a[3]-a[1])
    area_b = (b[2]-b[0])*(b[3]-b[1])
    return common/max(area_a+area_b-common,1e-12)

def evaluate(archive):
    model = PromStrazh()
    counts = defaultdict(Counter)
    with zipfile.ZipFile(archive) as z:
        data=json.loads(z.read('_annotations.coco.json'))
        names={c['id']:c['name'] for c in data['categories']}
        truth=defaultdict(list)
        for obj in data['annotations']:
            assert not obj.get('iscrowd',0)
            name=names[obj['category_id']]
            if name in LABELS:
                truth[obj['image_id'],name].append(obj['bbox'])
        for info in data['images']:
            w,h=info['width'],info['height']
            remaining=defaultdict(list)
            for name in LABELS:
                for x,y,bw,bh in truth[info['id'],name]:
                    remaining[name].append([x/w,y/h,(x+bw)/w,(y+bh)/h])
            with Image.open(io.BytesIO(z.read(info['file_name']))) as im:
                assert im.size==(w,h)
                for hit in model.predict(im):
                    name=hit['label'].lower()
                    if name=='excavator': name='excavators'
                    if name not in LABELS:
                        continue
                    boxes=remaining[name]
                    matches=[overlap(hit['xyxy'],b) for b in boxes]
                    if matches and max(matches)>=0.5:
                        boxes.pop(matches.index(max(matches)))
                        counts[name]['tp']+=1
                    else:
                        counts[name]['fp']+=1
            for name in LABELS:
                counts[name]['fn']+=len(remaining[name])
    result={}
    for name in sorted(counts):
        c=counts[name]; tp,fp,fn=c['tp'],c['fp'],c['fn']
        result[name]=dict(reference=tp+fn,tp=tp,fp=fp,fn=fn,precision=round(tp/(tp+fp),3) if tp+fp else None,recall=round(tp/(tp+fn),3) if tp+fn else None)
    return dict(images=len(data['images']),confidence=0.5,match_iou=0.5,classes=result)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    print(json.dumps(evaluate(parser.parse_args().archive),indent=2))
