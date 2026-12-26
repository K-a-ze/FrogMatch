from compare import geometry,rerank
from coco_pair import vector,tower
import torch
import torch.nn.functional as F
checkpoint=torch.load("coco_pair.pt",map_location="cpu",weights_only=True)
human=tower(31)
frog=tower(checkpoint["embeddings"].shape[1])
human.load_state_dict(checkpoint["pose"])
frog.load_state_dict(checkpoint["frog"])
human.eval()
frog.eval()
prototypes=F.normalize(frog(checkpoint["embeddings"])).detach()
aliases=['双手举高','手靠近脸','双臂展开','单手举起','叉腰','抱胸','双手胸前','垂手站立']
@torch.inference_mode()
def dual(k,act):
 if min(k[i][2] for i in [5,6,9,10])<.43:return act,'手腕或肩部遮挡，沿用视觉判断'
 z=F.normalize(human(torch.tensor([vector(k)],dtype=torch.float32)))
 sim=(12*z@prototypes.T)[0]
 scores=torch.stack([sim[checkpoint['labels']==i].exp().mean() for i in range(8)])
 val,i=(scores/scores.sum()).max(0)
 pred=aliases[int(i)]
 if act==pred:return act,'与视觉判断一致'
 if val>.80 and (not act or (act in ('双手胸前','垂手站立','单手举起') and pred in ('抱胸','双手举高','双臂展开','叉腰'))):
  return pred,'采用骨骼预测 '+pred
 return act,'骨骼预测 '+pred+'，保留视觉判断'

from fastapi import FastAPI,UploadFile,HTTPException
from fastapi.responses import FileResponse
from pathlib import Path
from PIL import Image,ImageOps
import json,io,threading,os
from ultralytics import YOLO
app=FastAPI()
lock=threading.Lock()
pose=YOLO('yolo11n-pose.pt')
data=dict(enumerate(json.load(open('static.json'))))
# 2001/2 generated from sticker 52. 2003 from Beijing Naiwa University.
data.update({2001:dict(title='双手叉腰 · AI 补图'),2002:dict(title='举手欢呼 · AI 补图'),2003:dict(title='抱头震惊',url='https://xn--1lq90ic7f9iv6f088h.cn/assets/naiwa-memes/surprised.webp')})
data.update({3000+i:dict(x,title=x['title']+' · 动图选帧') for i,x in enumerate(json.load(open('animated.json')))})
full=True
import torch
from transformers import AutoModel,AutoTokenizer
tok=AutoTokenizer.from_pretrained('gte')
enc=AutoModel.from_pretrained('gte').eval()
@torch.inference_mode()
def embed(lines):
 batch=tok(lines,padding=True,truncation=True,max_length=100,return_tensors='pt')
 vec=enc(**batch).last_hidden_state[:,0]
 return torch.nn.functional.normalize(vec).cpu()
rows=[(int(p.stem),json.loads(p.read_text())) for p in sorted(Path('gallery').glob('*.desc')) if p.stat().st_size>2]
bank=torch.cat([embed([d for _,d in rows[i:i+32]]) for i in range(0,len(rows),32)])
if full:
 import describe as vision
 vision.load()
@app.get('/')
def home():return FileResponse('index.html')
@app.get('/frog/{i}')
def frog(i:int):
 p=Path(f'gallery/{i}.jpg')
 if not p.exists():raise HTTPException(404)
 return FileResponse(p)
from ranker import scorer
compatibility=scorer(bank)
def action(k):
 n,l,r,a,b,u,v=k[0],*k[5:11]
 if min(l[2],r[2])<.35:return ''
 d=max(5,abs(l[0]-r[0]))
 hands=[p for p in (u,v) if p[2]>.35]
 if not hands:return ''
 if n[2]>.4:
  if all(p[1]<n[1]-.45*d for p in hands):return '双手举高' if len(hands)==2 else '单手举起'
  if all(abs(p[0]-n[0])<.65*d and abs(p[1]-n[1])<.55*d for p in hands):
   return ('抱头' if abs(u[0]-v[0])>.65*d else '捂脸') if len(hands)==2 else '托腮'
 if min(p[1] for p in hands)<l[1]-.2*d:return '单手举起'
 if len(hands)==2:
  if abs(u[0]-v[0])>2*d:return '双臂展开'
  if (u[0]-v[0])*(l[0]-r[0])<0:return '抱胸'
  if abs(u[0]-v[0])<.65*d:return '双手胸前'
  if min(u[1],v[1])>l[1]+1.45*d:return '垂手站立'
 return ''
# Reviewed shortlist: ordered by how closely the arms and torso align.
import re,math
groups={
 '双臂展开':[92,135,228],'双手举高':[92,137,135],
 '单手举起':[881,13,197,196,198],'双手撑地':[140,178,143],
 '抱头':[1116,1,23],'捂脸':[1116,1,53],'托腮':[1,23,56],
 '手靠近脸':[1,53,56,23],'抱胸':[52,136,9],
 '叉腰':[23,56,129],'双手胸前':[54,51,52,226],
 '垂手站立':[139,7,128],'点赞':[129,5,13],'敬礼':[53,23,56],
 '拿手机':[56,51,5],'趴下':[304,140,178]}
exact={'抱头':2003,'双手举高':2002,'叉腰':2001}
manual={2001:'两手叉腰，手肘向外',2002:'双手握拳高举过头',2003:'双手抱住头顶，张嘴震惊',92:'双臂向两侧舒展',135:'双手向两侧张开',228:'双臂斜向伸展',1116:'一只手遮住脸和额头',53:'抬手敬礼',881:'抬手向上伸',140:'双手撑地蹲伏',178:'双手撑地',1:'双手托腮',23:'单手靠头，另一手叉腰',56:'一手拿电话，一手叉腰',304:'身体前倾趴下',137:'双手举物',197:'单手抬起',196:'单手抬起',198:'单手抬起',52:'双臂交叉抱胸',136:'双臂交叉抱胸',139:'两臂自然下垂',54:'双手放在身前',51:'双手放在腹前',129:'单手点赞'}
for line in Path("actions.txt").read_text(encoding="utf-8-sig").splitlines():
 if not line.strip():continue
 category,*items=line.split('|')
 for item in items:
  key,caption=item.split(' ',1)
  key=int(key)
  if not Path(f'gallery/{key}.desc').exists():continue
  manual[key]=caption
  groups.setdefault(category,[]).append(key)
groups.update({'比心':[934,936,921],'双手举高':[2002,508,611,728,1249,92,137],'抱头':[2003,928,794,982,1116],'托腮':[1,722,937,23],'敬礼':[53,454,1173],'捂脸':[1116,1465,1486]})
groups['叉腰']=[2001,23,56]
groups['喝水'].append(800)
groups['大笑'].append(932)
for line in Path('curated.txt').read_text(encoding='utf-8-sig').splitlines():
 if not line.strip():continue
 cat,*items=line.split('|')
 for item in items:
  key,cap=item.split(' ',1)
  i=int(key)
  if Path(f'gallery/{i}.desc').exists():
   manual[i]=cap
   groups.setdefault(cat,[]).append(i)
for cat,keys in groups.items():
 groups[cat]=list(dict.fromkeys(keys))
eligible={i for ids in groups.values() for i in ids}
vectors={}
for i in sorted(eligible):
 vectors[i]=manual.get(i,data[i]['title'])
keys=list(vectors)
cache={k:v for start in range(0,len(keys),32) for k,v in zip(keys[start:start+32],embed([vectors[i] for i in keys[start:start+32]]))}
def refine(k,text,old):
 if re.search('双手合十|两掌相对|合掌',text):return '双手合十'
 if re.search('弯腰|俯身',text) and not old and '撑地' not in text:return '弯腰'

 for pattern,category in [('比心|爱心手势','比心'),('喝水|喝饮|喝茶|喝酒|喝咖啡','喝水'),('握拳|拳击|出拳','握拳'),('奔跑|跑步','跑步'),('躺在|平躺|仰卧|侧躺','躺下'),('蹲下|蹲着|蹲在','蹲下')]:
  if re.search(pattern,text) and not re.search('抱头|头后|脑后|撑地|举过头',text):return category
 for pattern,key in [('双手.{0,3}(高举|举过头|举高)','双手举高'),('撑地|支撑在地|撑在地','双手撑地'),('抱头|头后|脑后|双手.{0,4}头顶|双手.{0,3}头部两侧','抱头'),('捂脸|遮住脸','捂脸'),('托腮|托着下巴','托腮'),('抱胸|交叉.{0,3}胸','抱胸'),('点赞|竖起大拇指','点赞'),('敬礼','敬礼'),('叉腰','叉腰'),('手机|电话','拿手机'),('双臂.{0,3}(伸展|张开|展开|平举)','双臂展开'),('趴在','趴下')]:
  if re.search(pattern,text):return key
 n,l,r,a,b,u,v=k[0],*k[5:11]
 if min(l[2],r[2])<.4:return ''
 d=max(math.dist(l[:2],r[:2]),math.dist(n[:2],l[:2])*.85,6)
 h=[p for p in (u,v) if p[2]>.42]
 if not h:return '坐下' if '坐' in text else ''
 yy=(l[1]+r[1])/2
 if len(h)==2:
  if n[2]>.4 and all(math.dist(p[:2],n[:2])<.95*d and p[1]<n[1] for p in h) and abs(a[0]-b[0])>1.1*d:return '抱头'
  if max(u[1],v[1])<n[1]-.45*d:return '双手举高'
  if abs(u[0]-v[0])>2.15*d and max(abs(p[1]-yy) for p in h)<1.05*d:return '双臂展开'
  if min(a[2],b[2])>.45 and abs(a[0]-b[0])>1.45*d and all(.6*d<p[1]-yy<1.8*d for p in h):return '叉腰'
 near=[p for p in h if math.dist(p[:2],n[:2])<.98*d]
 if near and n[2]>.4:
  if len(near)==2 and abs(u[0]-v[0])<.6*d:return '托腮' if min(u[1],v[1])>n[1] else '捂脸'
  return '手靠近脸'
 if not old and '坐' in text:return '坐下'
 if not old and '大笑' in text:return '大笑'
 return old
@app.post('/match')
def match(file:UploadFile,mode:str='smart'):
 raw=file.file.read(10485761)
 if len(raw)>10485760:raise HTTPException(413,'图片请控制在 10 MB 以内')
 try:
  im=Image.open(io.BytesIO(raw))
  if im.width*im.height>18000000:raise ValueError
  im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((1280,1280))
 except Exception:raise HTTPException(400,'请上传有效图片，最多 1800 万像素')
 with lock:
  res=pose(im,device='cpu',conf=.52,verbose=False)[0]
  if not len(res.boxes) and mode in ('smart','direct','paired','coco'):res=pose(im,device='cpu',conf=.32,imgsz=960,verbose=False)[0]
  if not len(res.boxes):raise HTTPException(422,'没有检测到清晰人物，请露出肩膀和双手')
  idx=int(res.boxes.xywh[:,2:].prod(1).argmax())
  k=res.keypoints.data[idx].cpu().tolist()
  if sum(p[2]>.4 for p in k)<5:raise HTTPException(422,'请退后一点，让身体进入画面')
  act=action(k)
  person=im.crop(res.boxes.xyxy[idx].cpu().tolist())
  tags=vision.describe(person) if full and mode!='pose' else []
 if mode in ('smart','direct','paired','coco'):act=refine(k,tags,act)
 analysis={}
 if mode in ('direct','paired','coco'):act,info=geometry(k,act,tags)
 if mode=='coco':act,note=dual(k,act)
 if mode=='visual':act=''
 if not act and not tags:raise HTTPException(422,'手部位置不清晰，请换个姿势重试')
 query=embed([tags or act,act or tags])
 sims=query@bank.T
 score=sims[0]*.68+sims[1]*.32
 if mode=='fusion':
  bonus=compatibility(query)
  score=.88*score+.12*(.75*bonus[0]+.25*bonus[1])
 ranked=[]
 if mode in ('smart','direct','paired','coco'):
  ids=groups.get(act,[])
  if ids:
   # Keep action compatibility dominant, allow the caption to break ties.
   features=torch.stack([cache[i] for i in ids])
   sim=features@query[0]
   ids=sorted(ids,key=lambda j:float(sim[ids.index(j)])-.012*min(3,ids.index(j)),reverse=True)
  if act in exact:ids=[exact[act]]+[i for i in ids if i!=exact[act]]
  if mode in ('direct','paired','coco'):
   if not ids:ids=[rows[i][0] for i in score.argsort(descending=True).tolist() if rows[i][0] in eligible][:18]
   with lock:
    try:ids,analysis=rerank(person,act,info,tags,ids,query,cache,manual,data,groups,exact,"direct" if mode=="coco" else mode)
    except (RuntimeError,ValueError,OSError) as e:
     print('comparison fallback',type(e).__name__,flush=True)
     analysis={'fallback':True}
  if mode=='coco':analysis['dual']=note
  for pos,j in enumerate(ids):
   if not Path(f'gallery/{j}.jpg').exists():continue
   desc=manual.get(j,data[j]['title'])
   ranked.append(dict(id=j,title=data[j]['title'],tags=[desc],score=None))
   if len(ranked)==18:break
  if ranked:return dict(points=[[x/im.width,y/im.height,c] for x,y,c in k],people=len(res.boxes),action=act,tags=[tags],results=ranked[:3],alternatives=ranked[3:],analysis=analysis,full=True,approx=act in ['双手撑地','手靠近脸'])

 for i in score.argsort(descending=True).tolist():
  j,desc=rows[i]
  if mode in ('smart','direct','paired','coco') and j not in eligible:continue
  if any(r["tags"][0]==desc or float(bank[i]@bank[r["_idx"]])>.985 for r in ranked):continue
  ranked.append(dict(_idx=i,id=j,title=data[j]['title'],tags=[desc],score=round(float(score[i])*100,1)))
  if len(ranked)==3:break
 for r in ranked:r.pop("_idx")
 return dict(points=[[x/im.width,y/im.height,c] for x,y,c in k],people=len(res.boxes),action=act,tags=[tags] if tags else [],results=ranked,full=full)

