import describe as v
from PIL import Image
import torch,re
from motion import pose_info,mood,features,templates,model
from pathlib import Path
net=model()
if Path('motion.pt').exists():
 net.load_state_dict(torch.load('motion.pt',map_location='cpu',weights_only=True)['state'])
net.eval()
@torch.inference_mode()
def compare(person,ids):
 # Feed original pixels and candidate pixels in one multimodal turn.
 imgs=[person.convert('RGB')]
 for i in ids:
  with Image.open(f'gallery/{i}.jpg') as x:imgs.append(x.convert('RGB'))
 items=[]
 for n in range(len(imgs)):
  items.extend([dict(type='text',text='真人参考图' if not n else f'候选{n}'),dict(type='image')])
 items.append(dict(type='text',text='比较第一张真人与每张候选图的姿势。优先手相对头和胸的位置、肘部弯曲和身体方向，表情其次。忽略文字、背景、衣服和颜色。只输出从最像到最不像的候选编号，用英文逗号分隔，每个编号一次。'))
 prompt=v.proc.apply_chat_template([dict(role='user',content=items)],tokenize=False,add_generation_prompt=True)
 x=v.proc(text=[prompt],images=imgs,padding=True,return_tensors='pt').to('cuda')
 y=v.net.generate(**x,max_new_tokens=22,do_sample=False)
 s=v.proc.decode(y[0,x.input_ids.shape[1]:],skip_special_tokens=True)
 order=list(dict.fromkeys(int(n)-1 for n in re.findall(r'\d+',s) if 1<=int(n)<=len(ids)))
 if len(order)<2:return []
 return [ids[n] for n in order]
def geometry(k,act,text):
 p=pose_info(k)
 a=p['arms']
 # Reject foreshortened and occluded arms when deriving a new class.
 if None not in a and act not in ['抱头','双手撑地','趴下','躺下','拿手机','比心','敬礼']:
  spread,height,straight,face=a
  if straight>.84 and spread>.82 and abs(height-.5)<.17:act='双臂展开'
  elif height>.88 and straight>.72 and spread<.85:act='双手举高'
  elif straight>.84 and height<.095 and spread<.68 and act in ['','单手举起','垂手站立']:act='垂手站立'
  elif straight<.5 and face<.26 and re.search('下巴|腮',text):act='托腮'
 if not act and None not in p['knees'] and max(p['knees'])<83:act='蹲下'
 return act,p
@torch.inference_mode()
def rerank(person,act,info,text,ids,query,cache,manual,data,groups,exact,mode):
 if not ids:return [],{}
 ids=list(dict.fromkeys(ids))
 trusted=ids[:]
 # Permit neighboring actions to compete for uncertain predictions.
 adjacent={'手靠近脸':['托腮','敬礼','捂脸'],'双手胸前':['抱胸','双手合十'],'单手举起':['敬礼','双手举高'],'捂脸':['抱头','托腮'],'双臂展开':['双手举高']}
 for c in adjacent.get(act,[]):ids.extend(groups[c][:2])
 ids=list(dict.fromkeys(ids))
 cats={i:act if i in trusted else next((c for c in groups if i in groups[c]),act) for i in ids}
 sem={i:float(cache[i]@query[0]) for i in ids}
 def value(i):
  f=features(info,cats[i],sem[i])
  if mode=='paired':return float(net(torch.tensor(f)).sigmoid())*.35+.65*f[0]
  return .67*f[0]+.18*float(cache[i]@query[1])-.12*f[-1]+.035*(i in trusted)
 vals={i:value(i) for i in ids}
 choices=list(dict.fromkeys(trusted[:3]+sorted(ids,key=vals.get,reverse=True)))[:v.LIMIT]
 order=compare(person,choices) if mode=='direct' else []
 reverse=compare(person,choices[::-1]) if order else []
 feeling=mood(text)
 for i in choices:
  if order and reverse:
   for run in [order,reverse]:
    if i in run:vals[i]+=.05*(.5-run.index(i)/max(1,len(run)-1))
  if feeling!='不确定' and feeling==mood(manual.get(i,'')+data[i]['title']):vals[i]+=.018
  if i==exact.get(act):vals[i]+=.16
  if i==trusted[0]:vals[i]+=.028
 ids.sort(key=vals.get,reverse=True)
 return ids,dict(elbows=info['elbows'],knees=info['knees'],mood=feeling,compared=len(choices) if order else 0,passes=int(bool(order))+int(bool(reverse)),visible=info['visible'])
