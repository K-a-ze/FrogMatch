import os,sys,socket,threading,webbrowser
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ.update(HF_HUB_OFFLINE='1',YOLO_OFFLINE='true')
def main():
    import bitsandbytes, torch, torchvision, uvicorn, fastapi, multipart, cv2, accelerate
    from ultralytics import YOLO
    from transformers import Qwen2_5_VLForConditionalGeneration,AutoProcessor
    if not torch.cuda.is_available():
        sys.exit('未检测到可用的 NVIDIA GPU，请检查驱动并重新安装环境。')
    print(torch.cuda.get_device_name(), torch.cuda.mem_get_info())
    torch.ones(2,device='cuda').sum().item()
    for f in ('action.pt','motion.pt','coco_pair.pt','yolo11n-pose.pt','gte/pytorch_model.bin','qwen/model-00001-of-00002.safetensors','qwen/model-00002-of-00002.safetensors','index.html'):
        if not Path(f).is_file():sys.exit('缺少文件 '+f)
    if '--check' in sys.argv:return
    print('正在加载奶蛙图库与模型，请保留此窗口。',flush=True)
    from matchapp import app
    with socket.socket() as sock:
        for port in range(7860,7900):
            try:sock.bind(('127.0.0.1',port))
            except OSError:continue
            break
        else:sys.exit('端口已占用')
        url=f'http://127.0.0.1:{port}/'
        server=uvicorn.Server(uvicorn.Config(app,log_level='info'))
        def show():
            import time
            while not server.started:time.sleep(.2)
            print(url,flush=True)
            webbrowser.open(url)
        threading.Thread(target=show,daemon=True).start()
        server.run(sockets=[sock])
if __name__=='__main__':main()
