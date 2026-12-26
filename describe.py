import torch,json,pathlib
from transformers import Qwen2_5_VLForConditionalGeneration,AutoProcessor
from PIL import Image
labels='双手举高 单手举起 双臂展开 抱头 捂脸 托腮 抱胸 叉腰 双手胸前 手放嘴边 手摸肚子 垂手站立 坐下 趴下 躺下 跑跳 指向 点赞 拿物 低头 歪头 大笑 哭泣 生气 惊讶 平静'.split()
LIMIT=4
def load():
 from transformers import BitsAndBytesConfig
 dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
 options=dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_compute_dtype=dtype,bnb_4bit_quant_type='nf4',llm_int8_skip_modules=['visual','lm_head']))
 print('Qwen NF4 | 4 candidates',flush=True)
 size=128
 global net,proc
 proc=AutoProcessor.from_pretrained('qwen',min_pixels=min(128,size)*28*28,max_pixels=size*28*28)
 net=Qwen2_5_VLForConditionalGeneration.from_pretrained('qwen',dtype=dtype,device_map={'':0},**options).eval()
@torch.inference_mode()
def describe(im):
 text='图中主体在做什么动作？用一句简短中文描述双手位置、姿势和表情。不要推测，不要写外貌、背景和文字。'
 msg=[dict(role='user',content=[dict(type='image'),dict(type='text',text=text)])]
 x=proc(text=[proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)],images=[im],return_tensors='pt').to('cuda')
 out=net.generate(**x,max_new_tokens=60,do_sample=False)
 s=proc.decode(out[0,x.input_ids.shape[1]:],skip_special_tokens=True)
 return s.strip()
if __name__=='__main__':
 load()
 for p in sorted(pathlib.Path('gallery').glob('*.jpg'),key=lambda p:int(p.stem))[:400]:
  dst=p.with_suffix('.desc')
  if not dst.exists():
   tags=describe(Image.open(p))
   dst.write_text(json.dumps(tags,ensure_ascii=False))
   print(p,tags,flush=True)
