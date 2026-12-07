"""
支持一个训练集对应多个测试集的主程序
"""
import os
import torch
import argparse
from torch.backends import cudnn
from models.MSFNet import build_net
from train_multi_test import _train


def main(args):
    cudnn.benchmark = True

    if not os.path.exists('results/'):
        os.makedirs(args.model_save_dir)
    if not os.path.exists('results/' + args.model_name + '/'):
        os.makedirs('results/' + args.model_name + '/')
    if not os.path.exists(args.result_dir):
        os.makedirs(args.result_dir)
    
    mode = ['train', args.train_dataset]  # 使用训练数据集名称
    model = build_net(mode)

    if torch.cuda.is_available():
        model.cuda()
    
    _train(model, args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='一个训练集对应多个测试集的训练脚本')

    # 模型和目录
    parser.add_argument('--model_name', default='MSFNet', type=str,
                        help='模型名称')
    parser.add_argument('--dataroot', type=str, required=True,
                        help='数据集根目录')
    
    # 数据集配置（关键修改）
    parser.add_argument('--train_dataset', type=str, required=True,
                        help='训练数据集名称（例如: train_dataset）')
    parser.add_argument('--test_datasets', type=str, required=True,
                        help='测试数据集名称列表，逗号分隔（例如: test1,test2,test3,test4,test5）')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=8,
                        help='批大小')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='学习率')
    parser.add_argument('--weight_decay', type=float, default=0,
                        help='权重衰减')
    parser.add_argument('--num_epoch', type=int, default=300,
                        help='训练轮数')
    parser.add_argument('--print_freq', type=int, default=100,
                        help='打印频率')
    parser.add_argument('--num_worker', type=int, default=8,
                        help='数据加载线程数')
    parser.add_argument('--save_freq', type=int, default=10,
                        help='模型保存频率')
    parser.add_argument('--valid_freq', type=int, default=10,
                        help='验证频率')
    parser.add_argument('--resume', type=str, default='',
                        help='恢复训练的checkpoint路径')
    parser.add_argument('--fft_weight', type=float, default=0.1,
                        help='FFT损失的权重系数')
    
    # GPU配置
    parser.add_argument('--gpu', type=str, default='0',
                        help='使用的GPU ID')

    args = parser.parse_args()
    
    # 设置GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    
    # 解析测试数据集列表
    args.test_datasets = [name.strip() for name in args.test_datasets.split(',')]
    
    # 根据超参数构建文件夹名称
    # 格式: {dataset}_bs{batch_size}_lr{learning_rate}_w{fft_weight}
    # 例如: Rain13K_bs8_lr1e-4_w0.1
    folder_name_parts = [args.train_dataset]
    
    # 添加 batch_size（如果不是默认值8）
    if args.batch_size != 8:
        folder_name_parts.append(f"bs{args.batch_size}")
    
    # 添加 learning_rate（如果不是默认值1e-4）
    if args.learning_rate != 1e-4:
        # 格式化学习率，例如 2e-4, 5e-5
        lr_str = f"{args.learning_rate:.0e}".replace('-0', '-')  # 2e-04 -> 2e-4
        folder_name_parts.append(f"lr{lr_str}")
    
    # 添加 fft_weight（如果不是默认值0.1）
    if args.fft_weight != 0.1:
        folder_name_parts.append(f"w{args.fft_weight}")
    
    # 组合文件夹名称
    train_name_with_config = "_".join(folder_name_parts)
    
    # 设置保存路径
    args.model_save_dir = os.path.join('results/', args.model_name, 'Training-Results/', train_name_with_config)
    args.result_dir = os.path.join('results/', args.model_name, 'images', train_name_with_config)
    
    if not os.path.exists(args.model_save_dir):
        os.makedirs(args.model_save_dir)
    
    # 复制代码文件到保存目录
    try:
        import shutil
        shutil.copy('models/layers.py', args.model_save_dir)
        shutil.copy('models/MSFNet.py', args.model_save_dir)
        shutil.copy('train_multi_test.py', args.model_save_dir)
        shutil.copy('main_multi_test.py', args.model_save_dir)
    except Exception as e:
        print(f"Warning: Failed to copy files: {e}")
    
    print("="*80)
    print("训练配置:")
    print("="*80)
    print(f"模型: {args.model_name}")
    print(f"训练数据集: {args.train_dataset}")
    print(f"测试数据集: {', '.join(args.test_datasets)}")
    print(f"批大小: {args.batch_size}")
    print(f"学习率: {args.learning_rate}")
    print(f"训练轮数: {args.num_epoch}")
    print(f"FFT权重: {args.fft_weight}")
    print(f"保存目录: {args.model_save_dir}")
    print("="*80 + "\n")
    
    main(args)
