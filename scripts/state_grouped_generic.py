"""StateHaze-1K 分档评测（通用版：按 --model_module 动态加载各对比方法的模型）
用法：cd <方法项目根目录> && python scripts/state_grouped_generic.py --model_module <M> --test_model <权重> --gpu 1
指标与 MSFNet 的 /tmp/state_test_grouped.py 逐字节同源：Y通道(24.966/128.553/65.481+16) + border8 + 高斯SSIM
"""
import os, sys, argparse
import torch
import torch.nn.functional as F
import numpy as np
import importlib
sys.path.insert(0, os.getcwd())

parser = argparse.ArgumentParser()
parser.add_argument("--model_module", required=True, help="models/ 下的模块名，如 CSNet")
parser.add_argument("--test_model", required=True)
parser.add_argument("--dataroot", default="/home/gaojiadan/AAA-Dataset")
parser.add_argument("--task_name", default="StateHaze-1K")
parser.add_argument("--gpu", type=int, default=0)
args = parser.parse_args()

device = torch.device(f"cuda:{args.gpu}")
mod = importlib.import_module("models." + args.model_module)
model = mod.build_net(["test", args.task_name]).to(device)
sd = torch.load(args.test_model, map_location=device)
model.load_state_dict(sd["model"] if "model" in sd else sd)
model.eval()

import cv2
def bgr2ycbcr_y(img):
    img = img.astype(np.float32)/255.
    out = np.dot(img, [24.966,128.553,65.481]) + 16.0
    return out

def calc_psnr(img1, img2, border):
    img1 = img1[border:-border, border:-border]; img2 = img2[border:-border, border:-border]
    mse = np.mean((img1-img2)**2)
    return 20.*np.log10(255./np.sqrt(mse))

def calc_ssim(img1, img2, border):
    C1=(0.01*255)**2; C2=(0.03*255)**2
    img1 = img1[border:-border, border:-border].astype(np.float64)
    img2 = img2[border:-border, border:-border].astype(np.float64)
    k = cv2.getGaussianKernel(11,1.5); w = np.outer(k,k.transpose())
    mu1=cv2.filter2D(img1,-1,w)[5:-5,5:-5]; mu2=cv2.filter2D(img2,-1,w)[5:-5,5:-5]
    s1=cv2.filter2D(img1**2,-1,w)[5:-5,5:-5]-mu1**2
    s2=cv2.filter2D(img2**2,-1,w)[5:-5,5:-5]-mu2**2
    s12=cv2.filter2D(img1*img2,-1,w)[5:-5,5:-5]-mu1*mu2
    m=((2*mu1*mu2+C1)*(2*s12+C2))/((mu1**2+mu2**2+C1)*(s1+s2+C2))
    return m.mean()

groups = {"thin":[[],[]], "moderate":[[],[]], "thick":[[],[]]}
from data import test_dataloader
loader = test_dataloader(args.dataroot, args.task_name, batch_size=1, num_workers=2)
with torch.no_grad():
    for inp, label, name in loader:
        x = inp.to(device)
        h, w = x.shape[2], x.shape[3]
        H, W = ((h+7)//8)*8, ((w+7)//8)*8
        x = F.pad(x, (0, W-w, 0, H-h), "reflect")
        pred = model(x)[2][:,:,:h,:w]
        pred = torch.clamp(pred, 0, 1).squeeze(0).cpu().numpy()  # CHW RGB 0-1
        label = label.squeeze(0).numpy()
        n = name[0] if isinstance(name, (list,tuple)) else name
        pred_bgr = (pred.transpose(1,2,0)[:,:,::-1]*255).round()
        lab_bgr  = (label.transpose(1,2,0)[:,:,::-1]*255).round()
        py = bgr2ycbcr_y(pred_bgr); ly = bgr2ycbcr_y(lab_bgr)
        p = calc_psnr(ly, py, 8); s = calc_ssim(ly, py, 8)
        key = "thin" if "thin" in n.lower() else ("moderate" if "moderate" in n.lower() else "thick")
        groups[key][0].append(p); groups[key][1].append(s)
        print(f"{n}: PSNR {p:.2f} SSIM {s:.4f}")

print("="*60)
allp=[]; alls=[]
for k,(ps,ss) in groups.items():
    print(f"{k:9s} (n={len(ps)}): PSNR {np.mean(ps):.4f} dB | SSIM {np.mean(ss):.4f}")
    allp+=ps; alls+=ss
print("average  (n=%d): PSNR %.4f dB | SSIM %.4f" % (len(allp), np.mean(allp), np.mean(alls)))
