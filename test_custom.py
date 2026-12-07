"""
自定义数据集测试脚本
支持使用 Best.pkl 或其他模型在多个测试集上测试
"""
import os
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from models.MSFNet import build_net
# from data.data_load_custom import test_dataloader_custom
from data.data_load_custom import test_dataloader_custom
from tqdm import tqdm

# 导入PSNR/SSIM计算函数（与eval.py保持一致）
import cv2
from pytorch_msssim import ssim as pytorch_ssim


def _convert_input_type_range(img):
    """Convert the type and range of the input image."""
    img_type = img.dtype
    img = img.astype(np.float32)
    if img_type == np.float32:
        pass
    elif img_type == np.float64:  # 允许 float64
        pass
    elif img_type == np.uint8:
        img /= 255.
    else:
        raise TypeError(f'The img type should be np.float32, np.float64 or np.uint8, but got {img_type}')
    return img


def _convert_output_type_range(img, dst_type):
    """Convert the type and range of the output image."""
    if dst_type not in (np.uint8, np.float32, np.float64):
        raise TypeError(f'The dst_type should be np.float32, np.float64 or np.uint8, but got {dst_type}')
    if dst_type == np.uint8:
        img = img.round()
    else:
        img /= 255.
    return img.astype(dst_type)


def bgr2ycbcr(img, y_only=False):
    """Convert BGR image to YCbCr."""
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
    """Reorder images to 'HWC' order."""
    if input_order not in ['HWC', 'CHW']:
        raise ValueError(f"Wrong input_order {input_order}. Supported input_orders are 'HWC' and 'CHW'")
    if len(img.shape) == 2:
        img = img[..., None]
    if input_order == 'CHW':
        img = img.transpose(1, 2, 0)
    return img


def _ssim(img1, img2):
    """Calculate SSIM for one channel images."""
    c1 = (0.01 * 255)**2
    c2 = (0.03 * 255)**2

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

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return ssim_map.mean()


def calculate_psnr(img1, img2, crop_border=0, input_order='HWC', test_y_channel=False):
    """Calculate PSNR."""
    assert img1.shape == img2.shape, f'Image shapes are different: {img1.shape}, {img2.shape}.'
    if input_order not in ['HWC', 'CHW']:
        raise ValueError(f'Wrong input_order {input_order}. Supported input_orders are "HWC" and "CHW"')
    img1 = reorder_image(img1, input_order=input_order)
    img2 = reorder_image(img2, input_order=input_order)
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]

    if test_y_channel:
        img1 = bgr2ycbcr(img1, y_only=True)
        img2 = bgr2ycbcr(img2, y_only=True)

    mse = np.mean((img1 - img2)**2)
    if mse == 0:
        return float('inf')
    return 20. * np.log10(255. / np.sqrt(mse))


def calculate_ssim(img1, img2, crop_border=0, input_order='HWC', test_y_channel=False):
    """Calculate SSIM."""
    assert img1.shape == img2.shape, f'Image shapes are different: {img1.shape}, {img2.shape}.'
    if input_order not in ['HWC', 'CHW']:
        raise ValueError(f'Wrong input_order {input_order}. Supported input_orders are "HWC" and "CHW"')
    img1 = reorder_image(img1, input_order=input_order)
    img2 = reorder_image(img2, input_order=input_order)
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]

    if test_y_channel:
        img1 = bgr2ycbcr(img1, y_only=True)
        img2 = bgr2ycbcr(img2, y_only=True)

    # 检查是否为单通道（灰度图）
    if len(img1.shape) == 2:
        return _ssim(img1, img2)
    
    ssims = []
    for i in range(img1.shape[2]):
        ssims.append(_ssim(img1[..., i], img2[..., i]))
    return np.array(ssims).mean()


def test_single_dataset(model, dataroot, test_dataset, device, crop_border=8, save_images=False, result_dir=None):
    """
    在单个测试集上测试模型
    
    Args:
        model: 模型
        dataroot: 数据集根目录
        test_dataset: 测试集名称
        device: 设备
        crop_border: 裁剪边界
        save_images: 是否保存图片
        result_dir: 结果保存目录
    
    Returns:
        avg_psnr, avg_ssim
    """
    model.eval()
    
    # 加载数据
    dataloader = test_dataloader_custom(dataroot, test_dataset, batch_size=1, num_workers=0)
    
    psnr_list = []
    ssim_list = []
    
    # 如果需要保存图片
    if save_images and result_dir:
        save_dir = os.path.join(result_dir, test_dataset)
        os.makedirs(save_dir, exist_ok=True)
    
    print(f"\n测试集: {test_dataset} ({len(dataloader)} 张图片)")
    print("-" * 60)
    
    with torch.no_grad():
        for idx, (input_img, label_img, name) in enumerate(tqdm(dataloader, desc=f"Testing {test_dataset}")):
            input_img = input_img.to(device)
            label_img = label_img.to(device)
            
            # 处理图片尺寸（padding到8的倍数）
            h, w = input_img.shape[2], input_img.shape[3]
            factor = 8
            H = ((h + factor) // factor) * factor
            W = ((w + factor) // factor) * factor
            padh = H - h if h % factor != 0 else 0
            padw = W - w if w % factor != 0 else 0
            input_img = F.pad(input_img, (0, padw, 0, padh), 'reflect')
            
            # 模型预测
            pred = model(input_img)
            
            # 取最后一个输出（全分辨率）
            if isinstance(pred, list):
                pred = pred[2]
            
            # 裁剪回原始尺寸
            pred = pred[:, :, :h, :w]
            pred_clip = torch.clamp(pred, 0, 1)
            
            # 转换为numpy (CHW -> HWC, [0,1] -> [0,255])
            pred_numpy = pred_clip.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 255.0
            label_numpy = label_img.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 255.0
            
            # RGB to BGR (与eval.py保持一致，因为数据加载器返回RGB，但计算指标需要BGR)
            pred_numpy_bgr = cv2.cvtColor(pred_numpy.astype(np.float32), cv2.COLOR_RGB2BGR)
            label_numpy_bgr = cv2.cvtColor(label_numpy.astype(np.float32), cv2.COLOR_RGB2BGR)
            
            # 计算PSNR和SSIM
            psnr = calculate_psnr(pred_numpy_bgr, label_numpy_bgr, crop_border=crop_border, 
                                 input_order='HWC', test_y_channel=True)
            ssim_val = calculate_ssim(pred_numpy_bgr, label_numpy_bgr, crop_border=crop_border, 
                                     input_order='HWC', test_y_channel=True)
            
            psnr_list.append(psnr)
            ssim_list.append(ssim_val)
            
            # 保存图片
            if save_images and result_dir:
                save_path = os.path.join(save_dir, name[0])
                # 保存BGR格式图片（与eval.py保持一致）
                cv2.imwrite(save_path, pred_numpy_bgr.astype(np.uint8))
    
    avg_psnr = np.mean(psnr_list)
    avg_ssim = np.mean(ssim_list)
    
    print(f"结果: PSNR = {avg_psnr:.2f} dB, SSIM = {avg_ssim:.4f}")
    
    return avg_psnr, avg_ssim


def main():
    parser = argparse.ArgumentParser(description='自定义数据集测试脚本')
    
    # 基础参数
    parser.add_argument('--test_model', type=str, required=True, help='模型路径')
    parser.add_argument('--dataroot', type=str, required=True, help='数据集根目录')
    parser.add_argument('--test_datasets', type=str, required=True, 
                       help='测试集名称，多个用逗号分隔，例如: Rain100H,Rain100L,Test100')
    
    # 可选参数
    parser.add_argument('--crop_border', type=int, default=8, help='PSNR/SSIM计算时的边界裁剪')
    parser.add_argument('--save_images', action='store_true', help='是否保存预测图片')
    parser.add_argument('--result_dir', type=str, default='test_results', help='结果保存目录')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID')
    
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 解析测试集列表
    test_datasets = [name.strip() for name in args.test_datasets.split(',')]
    print(f"测试集: {test_datasets}")
    
    # 加载模型
    print(f"\n加载模型: {args.test_model}")
    mode = ['test', test_datasets[0]]  # 使用第一个测试集名称作为mode
    model = build_net(mode).to(device)
    
    state_dict = torch.load(args.test_model, map_location=device)
    if 'model' in state_dict:
        model.load_state_dict(state_dict['model'])
    else:
        model.load_state_dict(state_dict)
    
    print("模型加载成功！")
    
    # 在每个测试集上测试
    print("\n" + "="*80)
    print("开始测试")
    print("="*80)
    
    results = {}
    for test_dataset in test_datasets:
        psnr, ssim = test_single_dataset(
            model, args.dataroot, test_dataset, device,
            crop_border=args.crop_border,
            save_images=args.save_images,
            result_dir=args.result_dir if args.save_images else None
        )
        results[test_dataset] = {'psnr': psnr, 'ssim': ssim}
    
    # 打印总结
    print("\n" + "="*80)
    print("测试完成 - 结果汇总")
    print("="*80)
    for test_dataset, metrics in results.items():
        print(f"{test_dataset:15s}: PSNR = {metrics['psnr']:6.2f} dB, SSIM = {metrics['ssim']:.4f}")
    
    # 计算平均值
    avg_psnr = np.mean([m['psnr'] for m in results.values()])
    avg_ssim = np.mean([m['ssim'] for m in results.values()])
    print("-" * 80)
    print(f"{'平均':15s}: PSNR = {avg_psnr:6.2f} dB, SSIM = {avg_ssim:.4f}")
    print("="*80)
    
    if args.save_images:
        print(f"\n预测图片已保存至: {args.result_dir}")


if __name__ == '__main__':
    main()
