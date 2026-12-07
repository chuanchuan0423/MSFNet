
import os
import torch
import cv2
import numpy as np
from torchvision.transforms import functional as F
from utils import Adder
from data import test_dataloader
import torch.nn.functional as f


# ============================================================================
# 标准指标计算函数（与 calculate_metrics_basicsr.py 保持一致）
# ============================================================================

def _convert_input_type_range(img):
    """转换输入类型和范围"""
    img_type = img.dtype
    img = img.astype(np.float32)
    if img_type == np.float32 or img_type == np.float64:
        pass
    elif img_type == np.uint8:
        img /= 255.
    else:
        raise TypeError(f'The img type should be np.float32, np.float64 or np.uint8, but got {img_type}')
    return img


def _convert_output_type_range(img, dst_type):
    """转换输出类型和范围"""
    if dst_type not in (np.uint8, np.float32, np.float64):
        raise TypeError(f'The dst_type should be np.float32, np.float64 or np.uint8, but got {dst_type}')
    if dst_type == np.uint8:
        img = img.round()
    else:
        img /= 255.
    return img.astype(dst_type)


def bgr2ycbcr(img, y_only=False):
    """BGR转YCbCr色彩空间"""
    img_type = img.dtype
    img = _convert_input_type_range(img)
    if y_only:
        out_img = np.dot(img, [24.966, 128.553, 65.481]) + 16.0
    else:
        out_img = np.matmul(img, [[24.966, 112.0, -18.214], [128.553, -74.203, -93.786],
                            [65.481, -37.797, 112.0]]) + [16, 128, 128]
    out_img = _convert_output_type_range(out_img, img_type)
    return out_img


def reorder_image(img, input_order='HWC'):
    """重排图像维度"""
    if input_order not in ['HWC', 'CHW']:
        raise ValueError(f'Wrong input_order {input_order}. Supported input_orders are "HWC" and "CHW"')
    if len(img.shape) == 2:
        img = img[..., None]
    if input_order == 'CHW':
        img = img.transpose(1, 2, 0)
    img = img.astype(np.float64)
    return img


def calculate_psnr(img1, img2, crop_border, input_order='HWC', test_y_channel=True):
    """
    计算PSNR（标准方法）
    Args:
        img1, img2: 输入图像
        crop_border: 边界裁剪像素数
        input_order: 'HWC' 或 'CHW'
        test_y_channel: 是否只在Y通道计算
    """
    assert img1.shape == img2.shape, f'Image shapes are different: {img1.shape}, {img2.shape}.'
    
    img1 = reorder_image(img1, input_order=input_order)
    img2 = reorder_image(img2, input_order=input_order)

    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]

    if test_y_channel and img1.ndim == 3 and img1.shape[2] == 3:
        # img1 = bgr2ycbcr(img1, y_only=True)
        # img2 = bgr2ycbcr(img2, y_only=True)
        img1 = bgr2ycbcr(img1 / 255., y_only=True) * 255.
        img2 = bgr2ycbcr(img2 / 255., y_only=True) * 255.

    mse = np.mean((img1 - img2)**2)
    if mse == 0:
        return float('inf')
    return 20. * np.log10(255. / np.sqrt(mse))


def _ssim(img1, img2):
    """单通道SSIM计算"""
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


def calculate_ssim(img1, img2, crop_border, input_order='HWC', test_y_channel=True):
    """
    计算SSIM（标准方法）
    Args:
        img1, img2: 输入图像
        crop_border: 边界裁剪像素数
        input_order: 'HWC' 或 'CHW'
        test_y_channel: 是否只在Y通道计算
    """
    assert img1.shape == img2.shape, f'Image shapes are different: {img1.shape}, {img2.shape}.'
    
    img1 = reorder_image(img1, input_order=input_order)
    img2 = reorder_image(img2, input_order=input_order)

    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]

    if test_y_channel and img1.ndim == 3 and img1.shape[2] == 3:
        # img1 = bgr2ycbcr(img1, y_only=True)
        # img2 = bgr2ycbcr(img2, y_only=True)
        img1 = bgr2ycbcr(img1 / 255., y_only=True) * 255.
        img2 = bgr2ycbcr(img2 / 255., y_only=True) * 255.

    # 处理不同维度的情况
    if img1.ndim == 2:
        # 灰度图或Y通道，直接计算
        return _ssim(img1, img2)
    else:
        # 多通道图像，逐通道计算
        ssims = []
        for i in range(img1.shape[2]):
            ssims.append(_ssim(img1[..., i], img2[..., i]))
        return np.array(ssims).mean()


# ============================================================================
# 评估函数
# ============================================================================

def _eval(model, args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state_dict = torch.load(args.test_model, map_location=device)
    model.load_state_dict(state_dict['model'])
    dataloader = test_dataloader(args.dataroot, args.task_name, batch_size=1, num_workers=0)
    torch.cuda.empty_cache()
    model.eval()
    factor = 8
    
    # 添加损失函数和累加器
    criterion = torch.nn.L1Loss()
    
    with torch.no_grad():
        psnr_adder = Adder()
        ssim_adder = Adder()
        content_loss_adder = Adder()
        fft_loss_adder = Adder()

        for iter_idx, data in enumerate(dataloader):
            input_img, label_img, name = data
            input_img = input_img.to(device)

            h, w = input_img.shape[2], input_img.shape[3]
            H, W = ((h+factor)//factor)*factor, ((w+factor)//factor)*factor
            padh = H-h if h%factor!=0 else 0
            padw = W-w if w%factor!=0 else 0
            input_img = f.pad(input_img, (0, padw, 0, padh), 'reflect')

            # 获取所有三个尺度的预测
            pred_all = model(input_img)
            pred = pred_all[2][:,:,:h,:w]

            pred_clip = torch.clamp(pred, 0, 1)

            # 转换为numpy格式 (CHW -> HWC, [0,1] -> [0,255])
            pred_numpy = pred_clip.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 255.0
            label_numpy = label_img.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 255.0
            
            # 注意：OpenCV使用BGR格式，但由于我们的数据是RGB，需要转换
            # 为了与calculate_metrics_basicsr.py保持一致（它读取的是BGR图像）
            pred_numpy_bgr = cv2.cvtColor(pred_numpy.astype(np.float32), cv2.COLOR_RGB2BGR)
            label_numpy_bgr = cv2.cvtColor(label_numpy.astype(np.float32), cv2.COLOR_RGB2BGR)

            # 计算多尺度损失（与训练保持一致）
            label_img_gpu = label_img.to(device)
            label_img2 = f.interpolate(label_img_gpu, scale_factor=0.5, mode='bilinear')
            label_img4 = f.interpolate(label_img_gpu, scale_factor=0.25, mode='bilinear')
            
            # 调整预测尺寸以匹配标签
            pred_img4 = pred_all[0][:,:,:label_img4.shape[2],:label_img4.shape[3]]
            pred_img2 = pred_all[1][:,:,:label_img2.shape[2],:label_img2.shape[3]]
            pred_img1 = pred_all[2][:,:,:h,:w]
            
            # 空间域损失（Content Loss）
            l1 = criterion(pred_img4, label_img4)
            l2 = criterion(pred_img2, label_img2)
            l3 = criterion(pred_img1, label_img_gpu[:,:,:h,:w])
            loss_content = l1 + l2 + l3
            
            # 频域损失（FFT Loss）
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
            
            # 累加损失
            content_loss_adder(loss_content.item())
            fft_loss_adder(loss_fft.item())

            if args.save_image:
                print("*"*30,os.path.join(args.result_dir, name[0]))
                save_name = os.path.join(args.result_dir, name[0])
                pred_save = pred_clip.clone()
                pred_save += 0.5 / 255
                pred_pil = F.to_pil_image(pred_save.squeeze(0).cpu(), 'RGB')
                pred_pil.save(save_name)

            pred_numpy_bgr = np.clip(pred_numpy_bgr + 0.5, 0, 255).astype(np.uint8)
            label_numpy_bgr = np.clip(label_numpy_bgr + 0.5, 0, 255).astype(np.uint8)

            # 使用标准方法计算PSNR和SSIM（crop_border=8, Y通道）
            crop_border = getattr(args, 'crop_border', 8)  # 默认裁剪8像素
            psnr = calculate_psnr(pred_numpy_bgr, label_numpy_bgr, crop_border=crop_border, 
                                 input_order='HWC', test_y_channel=True)
            ssim_val = calculate_ssim(pred_numpy_bgr, label_numpy_bgr, crop_border=crop_border,
                                     input_order='HWC', test_y_channel=True)
            
            psnr_adder(psnr)
            ssim_adder(ssim_val)

            print('%d iter PSNR: %.2f SSIM: %.4f | Content Loss: %.6f FFT Loss: %.6f' % 
                  (iter_idx + 1, psnr, ssim_val, loss_content.item(), loss_fft.item()))

        print('==========================================================')
        print('测试结果统计:')
        print('The average PSNR is %.2f dB' % (psnr_adder.average()))
        print('The average SSIM is %.4f' % (ssim_adder.average()))
        print('The average Content Loss is %.6f' % (content_loss_adder.average()))
        print('The average FFT Loss is %.6f' % (fft_loss_adder.average()))
        print('Total Loss (weight=0.1): %.6f' % (content_loss_adder.average() + 0.1 * fft_loss_adder.average()))
        print('==========================================================')

