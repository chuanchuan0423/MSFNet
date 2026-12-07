import os
import torch
import argparse
import shutil
from torch.backends import cudnn
from models.MSFNet import build_net
from eval import _eval
from train import _train


def main(args):
    cudnn.benchmark = True
    
    # 设置GPU设备
    if args.gpu_ids:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_ids
        print(f'Using GPU: {args.gpu_ids}')
    
    # 统一创建所有需要的目录
    os.makedirs(args.model_save_dir, exist_ok=True)
    os.makedirs(args.result_dir, exist_ok=True)
    
    mode = [args.mode, args.task_name]
    model = build_net(mode)

    if torch.cuda.is_available():
        model.cuda()
        
    if args.mode == 'train':
        _train(model, args)
    elif args.mode == 'test':
        _eval(model, args)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # Directories
    parser.add_argument('--model_name', default='MSFNet', type=str)
    parser.add_argument('--dataroot', type=str, default='/home/gaojiadan/AAA-Dataset')
    parser.add_argument('--task_name', type=str, default='raincityscape', choices=['raincityscape', 'raincityscape_pp', 'rainhaze_synscapes', 'RESIDE-6K', 'Foggy-Cityscapes', 'StateHaze-1K', 'Haze1k_moderate', 'Haze1k_thin', 'Haze1k_thick'])
    
    # GPU
    parser.add_argument('--gpu_ids', type=str, default='', help='GPU ids, e.g. "0" or "0,1,2"')

    parser.add_argument('--mode', default='train', choices=['train', 'test'], type=str)
    # Train
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--num_epoch', type=int, default=300)
    parser.add_argument('--print_freq', type=int, default=100)
    parser.add_argument('--num_worker', type=int, default=8)
    parser.add_argument('--save_freq', type=int, default=10)
    parser.add_argument('--valid_freq', type=int, default=10)
    parser.add_argument('--resume', type=str, default='')
    parser.add_argument('--spatial_w', type=float, default=1.0)
    parser.add_argument('--fft_w', type=float, default=0.1)
    parser.add_argument('--save_tag', type=str, default='')

    # Test
    parser.add_argument('--test_model', type=str, default='')
    parser.add_argument('--save_image', type=bool, default=False, choices=[True, False])

    args = parser.parse_args()
    args.model_save_dir = os.path.join('results/', args.model_name, 'Training-Results/', args.task_name + (('_' + args.save_tag) if args.save_tag else ''))
    if args.mode == 'train':
        args.result_dir = os.path.join('results/', args.model_name, 'images', args.task_name)
    elif args.mode == 'test':
        args.result_dir = os.path.join('saved_images/', args.task_name)
    
    # 训练模式下备份代码文件(使用跨平台的shutil)
    if args.mode == 'train':
        os.makedirs(args.model_save_dir, exist_ok=True)
        for src_file in ['models/layers.py', 'models/MSFNet.py', 'train.py', 'main.py']:
            if os.path.exists(src_file):
                shutil.copy(src_file, args.model_save_dir)
    
    print(args)
    main(args)
