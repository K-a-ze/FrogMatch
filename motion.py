import torch,math,json,re
from torch import nn
from pathlib import Path
# Normalized arm extension, wrist height, elbow angle, wrist-to-face distance.
templates={
'双臂展开':(1,.5,1,1),'双手举高':(.6,1,.94,.73),'单手举起':(.55,.75,.65,.55),
'抱头':(.29,.78,.35,.17),'捂脸':(.12,.68,.27,.08),'手靠近脸':(.28,.62,.3,.27),
'托腮':(.15,.58,.25,.12),'抱胸':(.29,.38,.32,.46),'叉腰':(.44,.19,.5,.8),
'双手胸前':(.18,.36,.44,.47),'垂手站立':(.43,0,1,1),'双手撑地':(.47,0,.98,1),
'敬礼':(.46,.68,.4,.39),'双手合十':(.06,.43,.4,.38),'拿手机':(.29,.5,.39,.38)}
def pose_info(k):
 def ok(*ids):return all(k[i][2]>.42 for i in ids)
 def d(i,j):return math.dist(k[i][:2],k[j][:2])
 def angle(i,j,h):
  if not ok(i,j,h):return None
  t=(d(i,j)**2+d(j,h)**2-d(i,h)**2)/max(.01,2*d(i,j)*d(j,h))
  return round(math.degrees(math.acos(max(-1,min(1,t)))))
 def clamp(x):return max(0,min(1,x))
 elbows=[angle(5,7,9),angle(6,8,10)]
 knees=[angle(11,13,15),angle(12,14,16)]
 f=[None]*4
 if ok(5,6,9,10):
  span=max(d(5,6),1)
  scale=max(span,(d(5,7)+d(7,9)+d(6,8)+d(8,10))/3.4 if ok(7,8) else 1)
  f=[clamp(d(9,10)/(3.4*scale)),clamp(.5+(k[5][1]+k[6][1]-k[9][1]-k[10][1])/(6*scale)),sum(elbows)/360 if None not in elbows else None,clamp((d(0,9)+d(0,10))/(4*scale)) if ok(0) else None]
 return dict(elbows=elbows,knees=knees,arms=f,visible=sum(p[2]>.42 for p in k))
def features(info,category,semantic):
 t=templates.get(category)
 dif=[abs(a-b) if a!=None else .28 for a,b in zip(info['arms'],t)] if t else [.28]*4
 return [float(semantic),*dif,sum(dif)/4]
def model():return nn.Sequential(nn.Linear(6,12),nn.Tanh(),nn.Linear(12,1))
def fit(x,y):
 torch.manual_seed(33)
 m=model();opt=torch.optim.AdamW(m.parameters(),lr=.012)
 for _ in range(65):
  logits=m(x).flatten()
  loss=nn.functional.binary_cross_entropy_with_logits(logits,y,pos_weight=(1-y).sum()/y.sum())
  opt.zero_grad();loss.backward();opt.step()
 return m.eval()
def mood(s):
 for pattern,name in [('笑|开心|喜悦|愉快','开心'),('愤怒|生气|怒视','生气'),('哭|伤心|难过','难过'),('惊讶|震惊|惊恐','惊讶'),('严肃|认真|专注','专注'),('平静|自然表情','平静')]:
  if re.search(pattern,s):return name
 return '不确定'
def train(embed,cache):
 # Reviewed positives and distractors. Group by source, never by pair.
 truth=[{92,135,228},{1,53,1469},{2003,3116,928},{140,178,3067},{2002,508,611}]
 categories=['双臂展开','手靠近脸','抱头','双手撑地','双手举高']
 pairs=json.loads(Path('pose_pairs.json').read_text())
 extra={'抱胸':[52,136,9],'垂手站立':[139,7,128],'双手胸前':[54,51,226]}
 pool=[(i,c) for c,g in [*zip(categories,truth),*extra.items()] for i in sorted(g)]
 X=[];Y=[]
 for ((w,h),points,text),good in zip(pairs,truth):
  info=pose_info([[x*w,y*h,c] for x,y,c in points])
  q=embed([text])[0]
  X.append([features(info,c,q@cache[i]) for i,c in pool]);Y.append([int(i in good) for i,c in pool])
 x=torch.tensor(X);y=torch.tensor(Y,dtype=torch.float)
 hits=[0,0]
 for i in range(len(x)):
  mask=torch.arange(len(x))!=i
  m=fit(x[mask].flatten(0,1),y[mask].flatten())
  for j,s in enumerate((x[i,:,0],m(x[i]).flatten())):hits[j]+=int(y[i,s.argmax()])
 print('pairs',y.numel(),'LOO semantic, trained',hits,flush=True)
 m=fit(x.flatten(0,1),y.flatten())
 torch.save(dict(state=m.state_dict(),hits=hits),'motion.pt')
if __name__=='__main__':
 from matchapp import embed,cache
 train(embed,cache)
