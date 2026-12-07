"""
支持一个训练集对应多个测试集的训练脚本
"""
import os
import torch
from data.data_load_custom import train_dataloader_custom, valid_dataloader_custom
from utils import Adder, Timer
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F
from warmup_scheduler import GradualWarmupScheduler


def _valid_multi_test(model, args, ep, test_datasets):
    """
    在多个测试集上进行验证
    
    Args:
        model: 模型
        args: 参数
        ep: epoch数
        test_datasets: 测试集名称列表，例如 ['test1', 'test2', 'test3', 'test4', 'test5']
    
    Returns:
        dict: {test_name: psnr_value}
    """
    from skimage.metrics import peak_signal_noise_ratio
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    factor = 8
    
    results = {}
    
    for test_name in test_datasets:
        print(f"  验证测试集: {test_name}")
        data_set = valid_dataloader_custom(args.dataroot, test_name, batch_size=1, num_workers=0)
        psnr_adder = Adder()
        
        with torch.no_grad():
            for idx, data in enumerate(data_set):
                input_img, label_img, _ = data
                input_img = input_img.to(device)

                h, w = input_img.shape[2], input_img.shape[3]
                H, W = ((h+factor)//factor)*factor, ((w+factor)//factor)*factor
                padh = H-h if h%factor!=0 else 0
                padw = W-w if w%factor!=0 else 0
                input_img = F.pad(input_img, (0, padw, 0, padh), 'reflect')

                # 创建结果保存目录
                result_dir = os.path.join(args.result_dir, test_name, '%d' % ep)
                if not os.path.exists(result_dir):
                    os.makedirs(result_dir, exist_ok=True)

                pred = model(input_img)[2]
                pred = pred[:,:,:h,:w]

                pred_clip = torch.clamp(pred, 0, 1)
                p_numpy = pred_clip.squeeze(0).cpu().numpy()
                label_numpy = label_img.squeeze(0).cpu().numpy()

                psnr = peak_signal_noise_ratio(p_numpy, label_numpy, data_range=1)
                psnr_adder(psnr)
                print('\r    %03d' % idx, end=' ')
            
            print()
        
        avg_psnr = psnr_adder.average()
        results[test_name] = avg_psnr
        print(f"  {test_name}: PSNR = {avg_psnr:.2f} dB")
    
    model.train()
    return results


def _train(model, args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train()  # 确保模型处于训练模式
    criterion = torch.nn.L1Loss()

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.999), eps=1e-8)
    
    # 使用自定义训练数据加载器
    dataloader = train_dataloader_custom(args.dataroot, args.train_dataset, args.batch_size, args.num_worker)
    max_iter = len(dataloader)

    warmup_epochs=3
    scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epoch-warmup_epochs, eta_min=1e-6)
    scheduler = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=warmup_epochs, after_scheduler=scheduler_cosine)
    
    epoch = 1
    if args.resume:
        state = torch.load(args.resume, map_location=device)
        epoch = state['epoch']
        
        # 加载模型和优化器状态
        optimizer.load_state_dict(state['optimizer'])
        model.load_state_dict(state['model'])
        
        # 恢复学习率调度器状态
        if 'scheduler' in state:
            scheduler.load_state_dict(state['scheduler'])
            print(f'✓ Resume from epoch {epoch}, LR: {scheduler.get_lr()[0]:.10f} (scheduler restored)')
        else:
            # 如果没有保存scheduler，手动调整到正确的epoch
            print(f'⚠️ Old checkpoint, manually restoring scheduler...')
            for _ in range(epoch):
                scheduler.step()
            print(f'✓ Resume from epoch {epoch}, LR: {scheduler.get_lr()[0]:.10f} (scheduler manually restored)')
        
        epoch += 1
    else:
        # 初始训练时，需要调用一次 step() 来初始化 warmup scheduler
        scheduler.step()

    writer = SummaryWriter()
    epoch_pixel_adder = Adder()
    epoch_fft_adder = Adder()
    iter_pixel_adder = Adder()
    iter_fft_adder = Adder()
    epoch_timer = Timer('m')
    iter_timer = Timer('m')
    
    # 为每个测试集记录最佳PSNR
    best_psnr = {test_name: -1 for test_name in args.test_datasets}
    
    # 记录平均最佳PSNR
    best_avg_psnr = -1
    best_avg_epoch = -1
    
    # 创建训练日志文件
    log_path = os.path.join(args.model_save_dir, 'training_log.txt')
    log_file = open(log_path, 'a')
    
    # 获取FFT权重
    fft_weight = getattr(args, 'fft_weight', 0.1)
    
    # 记录训练配置
    log_file.write("="*80 + "\n")
    log_file.write(f"训练开始时间: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}\n")
    log_file.write(f"训练数据集: {args.train_dataset}\n")
    log_file.write(f"测试数据集: {', '.join(args.test_datasets)}\n")
    log_file.write(f"批大小: {args.batch_size}\n")
    log_file.write(f"学习率: {args.learning_rate}\n")
    log_file.write(f"训练轮数: {args.num_epoch}\n")
    log_file.write(f"FFT损失权重: {fft_weight}\n")
    log_file.write("="*80 + "\n\n")
    log_file.flush()

    for epoch_idx in range(epoch, args.num_epoch + 1):

        epoch_timer.tic()
        iter_timer.tic()
        for iter_idx, batch_data in enumerate(dataloader):

            input_img, label_img = batch_data
            input_img = input_img.to(device)
            label_img = label_img.to(device)

            optimizer.zero_grad()
            pred_img = model(input_img)
            label_img2 = F.interpolate(label_img, scale_factor=0.5, mode='bilinear')
            label_img4 = F.interpolate(label_img, scale_factor=0.25, mode='bilinear')
            l1 = criterion(pred_img[0], label_img4)
            l2 = criterion(pred_img[1], label_img2)
            l3 = criterion(pred_img[2], label_img)
            loss_content = l1+l2+l3

            label_fft1 = torch.fft.fft2(label_img4, dim=(-2,-1))
            label_fft1 = torch.stack((label_fft1.real, label_fft1.imag), -1)

            pred_fft1 = torch.fft.fft2(pred_img[0], dim=(-2,-1))
            pred_fft1 = torch.stack((pred_fft1.real, pred_fft1.imag), -1)

            label_fft2 = torch.fft.fft2(label_img2, dim=(-2,-1))
            label_fft2 = torch.stack((label_fft2.real, label_fft2.imag), -1)

            pred_fft2 = torch.fft.fft2(pred_img[1], dim=(-2,-1))
            pred_fft2 = torch.stack((pred_fft2.real, pred_fft2.imag), -1)

            label_fft3 = torch.fft.fft2(label_img, dim=(-2,-1))
            label_fft3 = torch.stack((label_fft3.real, label_fft3.imag), -1)

            pred_fft3 = torch.fft.fft2(pred_img[2], dim=(-2,-1))
            pred_fft3 = torch.stack((pred_fft3.real, pred_fft3.imag), -1)

            f1 = criterion(pred_fft1, label_fft1)
            f2 = criterion(pred_fft2, label_fft2)
            f3 = criterion(pred_fft3, label_fft3)
            loss_fft = f1+f2+f3

            # 使用可配置的FFT权重
            loss = loss_content + fft_weight * loss_fft
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.01)
            optimizer.step()

            iter_pixel_adder(loss_content.item())
            iter_fft_adder(loss_fft.item())

            epoch_pixel_adder(loss_content.item())
            epoch_fft_adder(loss_fft.item())

            if (iter_idx + 1) % args.print_freq == 0:
                print("Time: %7.4f Epoch: %03d Iter: %4d/%4d LR: %.10f Loss content: %7.4f Loss fft: %7.4f" % (
                    iter_timer.toc(), epoch_idx, iter_idx + 1, max_iter, scheduler.get_lr()[0], iter_pixel_adder.average(),
                    iter_fft_adder.average()))
                writer.add_scalar('Pixel Loss', iter_pixel_adder.average(), iter_idx + (epoch_idx-1)* max_iter)
                writer.add_scalar('FFT Loss', iter_fft_adder.average(), iter_idx + (epoch_idx - 1) * max_iter)
                
                iter_timer.tic()
                iter_pixel_adder.reset()
                iter_fft_adder.reset()
                
        # 保存最新模型（包含scheduler状态以支持断点续训）
        overwrite_name = os.path.join(args.model_save_dir, 'model.pkl')
        torch.save({'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'epoch': epoch_idx,
                    'batch_size': args.batch_size,
                    'learning_rate': args.learning_rate,
                    'num_epoch': args.num_epoch,
                    'fft_weight': fft_weight}, overwrite_name)

        if epoch_idx % args.save_freq == 0:
            save_name = os.path.join(args.model_save_dir, 'model_%d.pkl' % epoch_idx)
            torch.save({'model': model.state_dict()}, save_name)
        
        # 打印和记录epoch信息
        epoch_msg = "EPOCH: %02d\nElapsed time: %4.2f Epoch Pixel Loss: %7.4f Epoch FFT Loss: %7.4f" % (
            epoch_idx, epoch_timer.toc(), epoch_pixel_adder.average(), epoch_fft_adder.average())
        print(epoch_msg)
        log_file.write(epoch_msg + '\n')
        
        epoch_fft_adder.reset()
        epoch_pixel_adder.reset()
        scheduler.step()
        
        # 在多个测试集上验证
        if epoch_idx % args.valid_freq == 0:
            print(f"\n{'='*80}")
            print(f"Epoch {epoch_idx} - 在 {len(args.test_datasets)} 个测试集上验证")
            print(f"{'='*80}")
            
            val_results = _valid_multi_test(model, args, epoch_idx, args.test_datasets)
            
            # 记录每个测试集的结果
            log_file.write(f"\n{epoch_idx:03d} epoch - 多测试集验证结果:\n")
            for test_name, psnr in val_results.items():
                log_file.write(f"  {test_name}: {psnr:.2f} dB\n")
                writer.add_scalar(f'PSNR/{test_name}', psnr, epoch_idx)
                
                # 更新最佳模型
                if psnr >= best_psnr[test_name]:
                    best_psnr[test_name] = psnr
                    # 为每个测试集保存最佳模型
                    best_model_path = os.path.join(args.model_save_dir, f'Best_{test_name}.pkl')
                    torch.save({'model': model.state_dict()}, best_model_path)
                    best_msg = f"  ✓ {test_name} 最佳模型已保存! PSNR: {psnr:.2f} dB"
                    print(best_msg)
                    log_file.write(best_msg + '\n')
            
            # 计算平均PSNR
            avg_psnr = sum(val_results.values()) / len(val_results)
            avg_msg = f"  平均PSNR: {avg_psnr:.2f} dB"
            print(avg_msg)
            log_file.write(avg_msg + '\n')
            writer.add_scalar('PSNR/Average', avg_psnr, epoch_idx)
            
            # 保存平均PSNR最佳模型
            if avg_psnr >= best_avg_psnr:
                best_avg_psnr = avg_psnr
                best_avg_epoch = epoch_idx
                best_avg_path = os.path.join(args.model_save_dir, 'Best.pkl')
                torch.save({'model': model.state_dict()}, best_avg_path)
                best_avg_msg = f"  ✓ 平均最佳模型已保存! 平均PSNR: {avg_psnr:.2f} dB"
                print(best_avg_msg)
                log_file.write(best_avg_msg + '\n')
            
            print(f"{'='*80}\n")
        
        log_file.flush()
    
    # 保存最终模型
    save_name = os.path.join(args.model_save_dir, 'Final.pkl')
    torch.save({'model': model.state_dict()}, save_name)
    
    # 记录训练完成信息
    log_file.write("\n" + "="*80 + "\n")
    log_file.write("训练完成！\n")
    log_file.write("各测试集最佳PSNR:\n")
    for test_name, psnr in best_psnr.items():
        log_file.write(f"  {test_name}: {psnr:.2f} dB\n")
    avg_best_psnr = sum(best_psnr.values()) / len(best_psnr)
    log_file.write(f"平均最佳PSNR: {avg_best_psnr:.2f} dB (Epoch {best_avg_epoch})\n")
    log_file.write(f"平均最佳模型保存至: {os.path.join(args.model_save_dir, 'Best.pkl')}\n")
    log_file.write(f"最终模型保存至: {save_name}\n")
    log_file.write("="*80 + "\n")
    log_file.close()
    writer.close()
