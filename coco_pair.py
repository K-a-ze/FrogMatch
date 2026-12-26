import json,math,torch,random
from pathlib import Path
from torch import nn
from torch.nn import functional as F
from motion import pose_info
groups={'双手举高':[2002,508,611,728,1249],'抱头或托腮':[1,2003,928,3116,722],'双臂展开':[92,135,228,3051,3063],'单手举起':[881,13,197,198,931],'叉腰候选':[2001,23,56],'交叉手臂候选':[52,136,9,1408,1411],'双手靠拢':[54,51,3021,934,3114],'双手下垂':[139,7,128,485,752]}
def vector(k):
 cx,cy=[(k[5][i]+k[6][i])/2 for i in (0,1)]
 d=max(10,math.dist(k[5][:2],k[6][:2]))
 z=[]
 for i in (0,5,6,7,8,9,10,11,12):
  x,y,v=k[i]
  z.extend([(x-cx)/d,(y-cy)/d,1] if v>.42 else [0,0,0])
 z.extend([x if x is not None else -.5 for x in pose_info(k)['arms']])
 return [max(-3,min(3,x)) for x in z]
def get(split):
 rows={}
 for l in open('humans/verified.tsv'):
  s,f,n,c,*_=l.split('\t')
  if s==split:rows[f]=(int(n),c)
 X=[];Y=[]
 for l in open('humans/'+split+'.jsonl'):
  r=json.loads(l);name=Path(r['file_name']).name
  if name not in rows:print('missing',name);continue
  n,c=rows[name]
  if c not in groups:continue
  a=r['keypoints'][n]['keypoints']
  k=[[a[i],a[i+1],float(a[i+2]==2)] for i in range(0,51,3)]
  X.append(vector(k));Y.append(list(groups).index(c))
 print(split,len(X),torch.tensor(Y).bincount(minlength=8).tolist())
 return torch.tensor(X,dtype=torch.float32),torch.tensor(Y)
def tower(d):
 return nn.Sequential(nn.Linear(d,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.1),nn.Linear(96,48))
def train():
 from transformers import AutoModel,AutoTokenizer
 torch.manual_seed(42);torch.set_num_threads(4)
 X,Y=get('train');V,T=get('valid')
 ids=[];labels=[];texts=[]
 for j,ls in enumerate(groups.values()):
  for i in ls:
   p=Path(f'gallery/{i}.desc')
   if p.exists():ids.append(i);labels.append(j);texts.append(json.loads(p.read_text()))
 tok=AutoTokenizer.from_pretrained('gte')
 enc=AutoModel.from_pretrained('gte').eval()
 with torch.no_grad():g=F.normalize(enc(**tok(texts,padding=True,return_tensors='pt')).last_hidden_state[:,0])
 del enc
 xnet=tower(31);gnet=tower(g.shape[1])
 opt=torch.optim.AdamW([*xnet.parameters(),*gnet.parameters()],lr=.0015)
 y=torch.tensor(labels)
 def score(x):
  s=F.normalize(xnet(x))@F.normalize(gnet(g)).T*12
  return torch.stack([s[:,y==j].logsumexp(1)-math.log(int((y==j).sum())) for j in range(8)],1)
 def evaluate(x,t):
  xnet.eval();gnet.eval()
  with torch.no_grad():
   top=score(x).topk(3,1).indices
   acc=(top[:,0]==t).float()
   return [round(float(v),4) for v in (acc.mean(),(top==t[:,None]).any(1).float().mean(),torch.stack([acc[t==i].mean() for i in t.unique()]).mean())]
 perm=torch.randperm(len(Y));dev=perm[:len(Y)//10];tr=perm[len(dev):]
 best=-1
 for ep in range(1,61):
  xnet.train();gnet.train()
  for b in tr[torch.randperm(len(tr))].split(512):
   loss=F.cross_entropy(score(X[b]),Y[b],weight=Y[tr].bincount().float().rsqrt())
   opt.zero_grad();loss.backward();opt.step()
  metric=evaluate(X[dev],Y[dev])
  if metric[2]>best:
   best=metric[2];torch.save(dict(epoch=ep,pose=xnet.state_dict(),frog=gnet.state_dict(),ids=ids,labels=y,embeddings=g,classes=list(groups)), 'coco_pair.pt')
  if ep%10==0:print(ep,'dev',metric)
 ck=torch.load('coco_pair.pt',weights_only=True)
 xnet.load_state_dict(ck['pose']);gnet.load_state_dict(ck['frog'])
 print('best',ck['epoch'],'train/dev/valid',len(tr),len(dev),len(T),'frogs',len(ids),'valid top1 top3 macro',evaluate(V,T),'majority',float((T==Y[tr].mode().values).float().mean()))
if __name__=='__main__':train()
