import torch
from data import valid_dataloader
from utils import Adder
import os
from skimage.metrics import peak_signal_noise_ratio
import torch.nn.functional as f


def _valid(model, args, ep, return_loss=False):
    """
    验证函数
    Args:
        model: 模型
        args: 参数
        ep: epoch数
        return_loss: 是否返回损失值（默认False保持向后兼容）
    Returns:
        如果return_loss=False: 返回 psnr
        如果return_loss=True: 返回 (psnr, content_loss, fft_loss)
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_set = valid_dataloader(args.dataroot, args.task_name, batch_size=1, num_workers=0)
    model.eval()
    psnr_adder = Adder()
    
    # 添加损失累加器
    if return_loss:
        criterion = torch.nn.L1Loss()
        content_loss_adder = Adder()
        fft_loss_adder = Adder()

    with torch.no_grad():
        print('Start Evaluation')
        factor = 8
        for idx, data in enumerate(data_set):
            input_img, label_img, _ = data
            input_img = input_img.to(device)

            h, w = input_img.shape[2], input_img.shape[3]
            H, W = ((h+factor)//factor)*factor, ((w+factor)//factor)*factor
            padh = H-h if h%factor!=0 else 0
            padw = W-w if w%factor!=0 else 0
            input_img = f.pad(input_img, (0, padw, 0, padh), 'reflect')

            result_epoch_dir = os.path.join(args.result_dir, '%d' % (ep))
            os.makedirs(result_epoch_dir, exist_ok=True)

            # 获取所有尺度的预测
            pred_all = model(input_img)
            pred = pred_all[2][:,:,:h,:w]

            pred_clip = torch.clamp(pred, 0, 1)
            p_numpy = pred_clip.squeeze(0).cpu().numpy()
            label_numpy = label_img.squeeze(0).cpu().numpy()

            psnr = peak_signal_noise_ratio(p_numpy, label_numpy, data_range=1)
            psnr_adder(psnr)
            
            # 计算损失（如果需要）
            if return_loss:
                label_img_gpu = label_img.to(device)
                label_img2 = f.interpolate(label_img_gpu, scale_factor=0.5, mode='bilinear')
                label_img4 = f.interpolate(label_img_gpu, scale_factor=0.25, mode='bilinear')
                
                # 调整预测尺寸
                pred_img4 = pred_all[0][:,:,:label_img4.shape[2],:label_img4.shape[3]]
                pred_img2 = pred_all[1][:,:,:label_img2.shape[2],:label_img2.shape[3]]
                pred_img1 = pred_all[2][:,:,:h,:w]
                
                # 空间域损失
                l1 = criterion(pred_img4, label_img4)
                l2 = criterion(pred_img2, label_img2)
                l3 = criterion(pred_img1, label_img_gpu[:,:,:h,:w])
                loss_content = l1 + l2 + l3
                
                # 频域损失
                label_fft1 = torch.fft.fft2(label_img4, dim=(-2,-1))
                label_fft1 = torch.stack((label_fft1.real, label_fft1.imag), -1)
                pred_fft1 = torch.fft.fft2(pred_img4, dim=(-2,-1))
                pred_fft1 = torch.stack((pred_fft1.real, pred_fft1.imag), -1)
                
                label_fft2 = torch.fft.fft2(label_img2, dim=(-2,-1))
                label_fft2 = torch.stack((label_fft2.real, label_fft2.imag), -1)
                pred_fft2 = torch.fft.fft2(pred_img2, dim=(-2,-1))
                pred_fft2 = torch.stack((pred_fft2.real, pred_fft2.imag), -1)
                
                label_fft3 = torch.fft.fft2(label_img_gpu[:,:,:h,:w], dim=(-2,-1))
                label_fft3 = torch.stack((label_fft3.real, label_fft3.imag), -1)
                pred_fft3 = torch.fft.fft2(pred_img1, dim=(-2,-1))
                pred_fft3 = torch.stack((pred_fft3.real, pred_fft3.imag), -1)
                
                f1 = criterion(pred_fft1, label_fft1)
                f2 = criterion(pred_fft2, label_fft2)
                f3 = criterion(pred_fft3, label_fft3)
                loss_fft = f1 + f2 + f3
                
                content_loss_adder(loss_content.item())
                fft_loss_adder(loss_fft.item())
            
            print('\r%03d'%idx, end=' ')

    print('\n')
    model.train()
    
    if return_loss:
        return psnr_adder.average(), content_loss_adder.average(), fft_loss_adder.average()
    else:
        return psnr_adder.average()
