"""Multi-detector CPU inference for industrial images. Python 3.12."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as rt
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
ALIASES = {'vest': 'safety vest', 'no-vest': 'no-safety vest', 'no_harness': 'no-harness'}
CLASSES = {
    'fall-detected':'Возможное падение', 'gloves':'Перчатки', 'goggles':'Защитные очки',
    'hardhat':'Каска','ladder':'Лестница','mask':'Маска','no-gloves':'Нет перчаток',
    'no-goggles':'Нет защитных очков','no-hardhat':'Нет каски','no-mask':'Нет маски',
    'no-safety vest':'Нет жилета','person':'Человек','safety cone':'Сигнальный конус',
    'safety vest':'Сигнальный жилет','machinery':'Техника','vehicle':'Транспортное средство',
    'safety shoes':'Защитная обувь','excavator':'Экскаватор','wheel loader':'Фронтальный погрузчик',
    'dump truck':'Самосвал','no-harness':'Признак отсутствия страховочной привязи',
}

def ious(box, others):
    intersection=np.maximum(0,np.minimum(box[2:],others[:,2:])-np.maximum(box[:2],others[:,:2])).prod(axis=1)
    areas=np.maximum(0,others[:,2:]-others[:,:2]).prod(axis=1)
    area=np.maximum(0,box[2:]-box[:2]).prod()
    return intersection/np.maximum(1e-8,area+areas-intersection)

class Component:
    def __init__(self,key,path,expected):
        self.key=key
        with path.open('rb') as src:
            if hashlib.file_digest(src,'sha256').hexdigest()!=expected:
                raise ValueError(f'Unexpected model hash: {key}')
        opts=rt.SessionOptions()
        opts.intra_op_num_threads=2
        opts.inter_op_num_threads=1
        self.session=rt.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
        input_spec=self.session.get_inputs()[0]
        self.input=input_spec.name
        self.size=input_spec.shape[-1]
        raw=ast.literal_eval(self.session.get_modelmeta().custom_metadata_map['names'])
        self.names={i:ALIASES.get(s.lower(),s.lower()) for i,s in raw.items()}
        if set(self.names.values())-CLASSES.keys():
            raise ValueError(f'Unknown label in {key}')

    def predict(self,image,threshold):
        size=self.size
        scale=size/max(image.size)
        sw,sh=(size,size) if self.key=='ppe' else tuple(max(1,round(n*scale)) for n in image.size)
        dx,dy=(size-sw)//2,(size-sh)//2
        buf=Image.new('RGB',(size,size),(114,114,114))
        buf.paste(image.resize((sw,sh),Image.Resampling.BILINEAR),(dx,dy))
        tensor=np.asarray(buf,dtype=np.float32).transpose(2,0,1)[None]/255
        raw=self.session.run(None,{self.input:np.ascontiguousarray(tensor)})[0][0].T
        labels=raw[:,4:].argmax(axis=1)
        scores=raw[np.arange(len(labels)),4+labels]
        corners=np.column_stack((raw[:,:2]-raw[:,2:4]/2,raw[:,:2]+raw[:,2:4]/2))
        corners=np.clip((corners-[dx,dy,dx,dy])/[sw,sh,sw,sh],0,1)
        results=[]
        for cls in np.unique(labels[scores>=threshold]):
            ids=np.flatnonzero((labels==cls)&(scores>=threshold)&(corners[:,2]>corners[:,0])&(corners[:,3]>corners[:,1]))
            ids=ids[np.argsort(-scores[ids],kind='stable')]
            while ids.size:
                best,rest=ids[0],ids[1:]
                results.append((self.names[int(cls)],float(scores[best]),corners[best],self.key))
                ids=rest[ious(corners[best],corners[rest])<=0.45]
        return results

class PromStrazh:
    def __init__(self,directory=ROOT/'weights'):
        manifest=json.loads((ROOT/'weights.json').read_text())
        self.models=[Component(k,directory/(k+'.onnx'),v['sha256']) for k,v in manifest.items()]
        assert set().union(*(set(m.names.values()) for m in self.models))==CLASSES.keys()

    def predict(self,image,threshold=0.5):
        if not 0.05<=threshold<=1: raise ValueError('threshold must be between 0.05 and 1')
        rgb=ImageOps.exif_transpose(image).convert('RGB')
        grouped={}
        for model in self.models:
            for label,score,box,source in model.predict(rgb,threshold):
                grouped.setdefault(label,[]).append((score,box,source))
        results=[]
        for label,hits in grouped.items():
            hits.sort(key=lambda hit:-hit[0])
            while hits:
                score,box,source=hits[0]
                boxes=np.asarray([h[1] for h in hits])
                overlaps=ious(box,boxes)
                same=overlaps>=0.45
                # Some heads surround the face; others also surround the neck.
                if label in {'hardhat','no-hardhat'}:
                    intersection=np.maximum(0,np.minimum(box[2:],boxes[:,2:])-np.maximum(box[:2],boxes[:,:2])).prod(axis=1)
                    smaller=np.minimum((box[2:]-box[:2]).prod(),(boxes[:,2:]-boxes[:,:2]).prod(axis=1))
                    aligned=np.abs((boxes[:,0]+boxes[:,2]-box[0]-box[2])/2)<0.25*(box[2]-box[0])
                    cross_model=np.asarray([h[2]!=source for h in hits])
                    same |= cross_model & aligned & (overlaps>=0.25) & (intersection>=0.85*smaller)
                matches=[h for h,match in zip(hits,same) if match]
                results.append(dict(label=label,title=CLASSES[label],confidence=round(score,5),
                                    xyxy=box.round(6).tolist(),source=source,
                                    sources=sorted({h[2] for h in matches})))
                hits=[h for h,match in zip(hits,same) if not match]
        return sorted(results,key=lambda hit:-hit['confidence'])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='ПромСтраж AI: расширенная конфигурация без интерфейса')
    parser.add_argument('image',type=Path)
    parser.add_argument('--threshold',type=float,default=0.50)
    args=parser.parse_args()
    with Image.open(args.image) as image:
        print(json.dumps(PromStrazh().predict(image,args.threshold),ensure_ascii=False,indent=2))
