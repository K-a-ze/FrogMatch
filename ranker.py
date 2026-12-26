"""Train a small action classifier on weakly labeled caption embeddings."""
import re,json,torch
from torch import nn
from pathlib import Path
patterns={
'抱胸':'抱胸|抱在胸|交叉.{0,4}胸|环抱胸',
'举手':'举高|高举|举起|举过|上举|举到|挥手',
'手靠脸':'捂脸|托腮|下巴|脸颊|脸上|捂住脸|嘴边|耳边',
'垂手':'下垂|垂下|自然垂|垂手|身体两侧',
'拿物':'握着|拿着|手持|捧着|手机|端着|手拿',
'胸前':'胸前|胸口|双手合十|腹部|肚子',
'展开':'张开双臂|双臂展开|向两侧|平举|伸开|双手张开'}
def label(s):
 return next((i for i,p in enumerate(patterns.values()) if re.search(p,s)),-1)
def network(d):
 return nn.Sequential(nn.Linear(d,64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,len(patterns)))
def train(x,text):
 torch.manual_seed(42)
 torch.set_num_threads(2)
 y=torch.tensor([label(t) for t in text])
 trainids=[];testids=[]
 for j in range(len(patterns)):
  ids=torch.where(y==j)[0]
  ids=ids[torch.randperm(len(ids))]
  split=len(ids)//5
  testids.extend(ids[:split].tolist());trainids.extend(ids[split:].tolist())
 mean=x[trainids].mean(0)
 z=(x-mean)*25
 model=network(x.shape[1])
 opt=torch.optim.AdamW(model.parameters(),lr=.003)
 for _ in range(50):
  loss=nn.functional.cross_entropy(model(z[trainids]),y[trainids])
  opt.zero_grad();loss.backward();opt.step()
 model.eval()
 pred=model(z[testids]).argmax(1)
 result=dict(train=len(trainids),test=len(testids),correct=int((pred==y[testids]).sum()),majority=int(y[testids].bincount().max()),epochs=50,seed=42,classes=list(patterns),counts=y[y>=0].bincount().tolist(),target='weak caption labels only')
 print(result)
 torch.save(dict(mean=mean,state=model.state_dict(),metrics=result),'action.pt')
def scorer(bank):
 ck=torch.load('action.pt',weights_only=True,map_location='cpu')
 model=network(bank.shape[1]);model.load_state_dict(ck['state']);model.eval()
 def probs(x):return model((x-ck['mean'])*25).softmax(1).detach()
 db=probs(bank)
 def score(q):
  p=probs(q)
  return (p@db.T).sqrt()
 return score
if __name__=='__main__':
 from transformers import AutoModel,AutoTokenizer
 tok=AutoTokenizer.from_pretrained('gte')
 enc=AutoModel.from_pretrained('gte').eval().cuda()
 text=sorted(set(json.loads(p.read_text()) for p in Path('gallery').glob('*.desc')))
 with torch.no_grad():
  x=torch.cat([enc(**tok(text[i:i+32],padding=True,truncation=True,max_length=100,return_tensors='pt').to('cuda')).last_hidden_state[:,0] for i in range(0,len(text),32)])
  x=nn.functional.normalize(x).cpu()
 train(x,text)
