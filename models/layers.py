import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange
import matplotlib.pyplot as plt


# Borrowed from ''Improving image restoration by revisiting global information aggregation''
# --------------------------------------------------------------------------------
train_size = (1,3,256,256)
class AvgPool2d(nn.Module):
    def __init__(self, kernel_size=None, base_size=None, auto_pad=True, fast_imp=False):
        super().__init__()
        self.kernel_size = kernel_size
        self.base_size = base_size
        self.auto_pad = auto_pad

        # only used for fast implementation
        self.fast_imp = fast_imp
        self.rs = [5,4,3,2,1]
        self.max_r1 = self.rs[0]
        self.max_r2 = self.rs[0]
    def extra_repr(self) -> str:
        return 'kernel_size={}, base_size={}, stride={}, fast_imp={}'.format(
            self.kernel_size, self.base_size, self.kernel_size, self.fast_imp
        )
           
    def forward(self, x):
        if self.kernel_size is None and self.base_size:
            if isinstance(self.base_size, int):
                self.base_size = (self.base_size, self.base_size)
            self.kernel_size = list(self.base_size)
            self.kernel_size[0] = x.shape[2]*self.base_size[0]//train_size[-2]
            self.kernel_size[1] = x.shape[3]*self.base_size[1]//train_size[-1]
            
            # only used for fast implementation
            self.max_r1 = max(1, self.rs[0]*x.shape[2]//train_size[-2])
            self.max_r2 = max(1, self.rs[0]*x.shape[3]//train_size[-1])

        if self.fast_imp:   # Non-equivalent implementation but faster
            h, w = x.shape[2:]
            if self.kernel_size[0]>=h and self.kernel_size[1]>=w:
                out = F.adaptive_avg_pool2d(x,1)
            else:
                r1 = [r for r in self.rs if h%r==0][0]
                r2 = [r for r in self.rs if w%r==0][0]
                r1 = min(self.max_r1, r1)
                r2 = min(self.max_r2, r2)
                s = x[:,:,::r1, ::r2].cumsum(dim=-1).cumsum(dim=-2)
                n, c, h, w = s.shape
                k1, k2 = min(h-1, self.kernel_size[0]//r1), min(w-1, self.kernel_size[1]//r2)
                out = (s[:,:,:-k1,:-k2]-s[:,:,:-k1,k2:]-s[:,:,k1:,:-k2]+s[:,:,k1:,k2:])/(k1*k2)
                out = torch.nn.functional.interpolate(out, scale_factor=(r1,r2))
        else:
            n, c, h, w = x.shape
            s = x.cumsum(dim=-1).cumsum(dim=-2)
            s = torch.nn.functional.pad(s, (1,0,1,0)) # pad 0 for convenience
            k1, k2 = min(h, self.kernel_size[0]), min(w, self.kernel_size[1])
            s1, s2, s3, s4 = s[:,:,:-k1,:-k2],s[:,:,:-k1,k2:], s[:,:,k1:,:-k2], s[:,:,k1:,k2:]
            out = s4+s1-s2-s3
            out = out / (k1*k2)
    
        if self.auto_pad:
            n, c, h, w = x.shape
            _h, _w = out.shape[2:]
            pad2d = ((w - _w)//2, (w - _w + 1)//2, (h - _h) // 2, (h - _h + 1) // 2)
            out = torch.nn.functional.pad(out, pad2d, mode='replicate')
        
        return out
# --------------------------------------------------------------------------------


class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, norm=False, relu=True, transpose=False):
        super(BasicConv, self).__init__()
        if bias and norm:
            bias = False

        padding = kernel_size // 2
        layers = list()
        if transpose:
            padding = kernel_size // 2 - 1
            layers.append(nn.ConvTranspose2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        else:
            layers.append(
                nn.Conv2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        if norm:
            layers.append(nn.BatchNorm2d(out_channel))
        if relu:
            layers.append(nn.GELU())
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


class Gap(nn.Module):
    def __init__(self, in_channel, mode) -> None:
        super().__init__()

        self.fscale_d = nn.Parameter(torch.zeros(in_channel), requires_grad=True)
        self.fscale_h = nn.Parameter(torch.zeros(in_channel), requires_grad=True)
        # 根据 mode 选择合适的池化策略
        if mode[0] == 'train':
            self.gap = nn.AdaptiveAvgPool2d((1,1))
        elif mode[0] == 'test':
            # 根据任务类型选择合适的 base_size
            if mode[1] == 'raincityscape' or mode[1] == 'raincityscape_pp':
                self.gap = AvgPool2d(base_size=512)  # RainCityScape 图片较大
            elif mode[1] == 'rainhaze_synscapes':
                self.gap = AvgPool2d(base_size=400)  # RainHaze 中等尺寸
            else:
                self.gap = nn.AdaptiveAvgPool2d((1,1))

    def forward(self, x):
        x_d = self.gap(x)
        x_h = (x - x_d) * (self.fscale_h[None, :, None, None] + 1.)
        x_d = x_d * self.fscale_d[None, :, None, None]
        return x_d + x_h


class ResBlock(nn.Module):
    def __init__(self, in_channel, out_channel, mode, filter=False, dropout_rate=0.0, use_attention=True, use_deeppool=False):
        super(ResBlock, self).__init__()
        self.conv1 = BasicConv(in_channel, out_channel, kernel_size=3, stride=1, relu=True)
        self.conv2 = BasicConv(out_channel, out_channel, kernel_size=3, stride=1, relu=False)
        self.filter = filter
        self.use_deeppool = use_deeppool
        
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()

        # [创新点] 2025-10-02: 融合 IRNeXt 的 DeepPoolLayer 到 MSFNet ResBlock
        # 动机: 在 Decoder 阶段增强多尺度雨纹去除能力，提升细节恢复质量
        # 参考: IRNeXt (CVPR2023) - DeepPoolLayer 通过多尺度池化捕获不同尺度的降质信息
        # 改动: 当 use_deeppool=True 时，在 conv1 和 conv2 之间插入 DeepPoolLayer
        if use_deeppool:
            self.deeppool = DeepPoolLayer(out_channel, out_channel, mode)
        else:
            self.deeppool = None

        # [创新点优化] 2025-10-03: 参考 SFNet-Optimized，强制所有 ResBlock 都使用频率分离池化
        # 动机: SFNet-Optimized 效果更好的核心原因 - 每个 ResBlock 都在做频率域建模
        # 改动: 将 localap 和 global_ap 改为无条件初始化（不再依赖 filter 参数）
        # 影响: 所有 ResBlock 都会进行局部+全局的频率分离处理，大幅增强特征表达能力
        self.dyna = dynamic_filter(in_channel // 2, mode) if filter else nn.Identity()
        self.dyna_2 = dynamic_filter(in_channel // 2, mode, kernel_size=5) if filter else nn.Identity()

        # ⭐ 核心改动：无条件初始化池化模块，传入 mode 参数
        self.localap = Patch_ap(in_channel // 2, mode, patch_size=2)
        self.global_ap = Gap(in_channel // 2, mode)

    def forward(self, x):
        out = self.conv1(x)
        out = self.dropout(out)
       
        # DeepPoolLayer 多尺度特征提取
        if self.use_deeppool:
            out = self.deeppool(out)
       
        # 动态滤波器（仅在 filter=True 时执行）
        if self.filter:
            k3, k5 = torch.chunk(out, 2, dim=1)
            out_k3 = self.dyna(k3)
            out_k5 = self.dyna_2(k5)
            out = torch.cat((out_k3, out_k5), dim=1)
        
        # ⭐ 核心改动：强制执行频率分离池化（无论 filter 是否为 True）
        non_local, local = torch.chunk(out, 2, dim=1)
        non_local = self.global_ap(non_local)
        local = self.localap(local)
        out = torch.cat((non_local, local), dim=1)

        out = self.conv2(out)
        return out + x


class dynamic_filter(nn.Module):
    # [创新点优化] 2025-10-03: 升级为 SFNet-Optimized 的双路径融合版本
    # 动机: SFNet-Optimized 的 dynamic_filter 同时融合 SFNet 和 IRNeXt 两种处理方式
    # SFNet路径: Softmax归一化 + SFconv调制，适合纹理细节
    # IRNeXt路径: Tanh激活 + inside_all参数，适合全局降质
    # 改动: 保留原有接口，内部实现双路径+自适应融合机制
    def __init__(self, inchannels, mode, kernel_size=3, stride=1, group=8, use_attention=False):
        super(dynamic_filter, self).__init__()

        self.stride = stride
        self.kernel_size = kernel_size
        self.group = group

        # SFNet风格的参数
        self.lamb_l = nn.Parameter(torch.zeros(inchannels), requires_grad=True)
        self.lamb_h = nn.Parameter(torch.zeros(inchannels), requires_grad=True)

        # IRNeXt风格的参数
        self.inside_all = nn.Parameter(torch.zeros(inchannels, 1, 1), requires_grad=True)

        self.conv = nn.Conv2d(inchannels, group * kernel_size ** 2, kernel_size=1, stride=1, bias=False)
        self.bn = nn.BatchNorm2d(group * kernel_size ** 2)
        
        # 结合两种激活策略
        self.act_sf = nn.Softmax(dim=-2)  # SFNet风格
        self.act_ir = nn.Tanh()           # IRNeXt风格
        
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')

        self.pad = nn.ReflectionPad2d(kernel_size // 2)
        self.ap = nn.AdaptiveAvgPool2d((1, 1))
        
        # 根据 mode 选择合适的 gap
        if mode[0] == 'train':
            self.gap = nn.AdaptiveAvgPool2d(1)
        elif mode[0] == 'test':
            if mode[1] == 'raincityscape' or mode[1] == 'raincityscape_pp':
                self.gap = AvgPool2d(base_size=512)
            elif mode[1] == 'rainhaze_synscapes':
                self.gap = AvgPool2d(base_size=400)
            else:
                self.gap = nn.AdaptiveAvgPool2d(1)
        
        # SFNet的调制模块
        self.modulate = SFconv(inchannels, mode)
        
        # 自适应融合权重
        self.fusion_weight = nn.Parameter(torch.tensor(0.5), requires_grad=True)

    def forward(self, x):
        identity_input = x
        low_filter = self.ap(x)
        low_filter = self.conv(low_filter)
        low_filter = self.bn(low_filter)

        n, c, h, w = x.shape
        x_unfold = F.unfold(self.pad(x), kernel_size=self.kernel_size).reshape(
            n, self.group, c // self.group, self.kernel_size ** 2, h * w)

        n, c1, p, q = low_filter.shape
        low_filter = low_filter.reshape(n, c1 // self.kernel_size ** 2, self.kernel_size ** 2, p * q).unsqueeze(2)

        # SFNet风格处理
        sf_filter = self.act_sf(low_filter)
        sf_low_part = torch.sum(x_unfold * sf_filter, dim=3).reshape(n, c, h, w)
        sf_out_high = identity_input - sf_low_part
        sf_result = self.modulate(sf_low_part, sf_out_high)

        # IRNeXt风格处理
        ir_filter = self.act_ir(low_filter)
        ir_low_part = torch.sum(x_unfold * ir_filter, dim=3).reshape(n, c, h, w)
        ir_out_low = ir_low_part * (self.inside_all + 1.) - self.inside_all * self.gap(identity_input)
        ir_out_low = ir_out_low * self.lamb_l[None, :, None, None]
        ir_out_high = identity_input * (self.lamb_h[None, :, None, None] + 1.)
        ir_result = ir_out_low + ir_out_high

        # 自适应融合两种结果
        fusion_weight = torch.sigmoid(self.fusion_weight)
        return fusion_weight * sf_result + (1 - fusion_weight) * ir_result


class SFconv(nn.Module):
    """SFNet风格的频率选择卷积模块 - 自适应融合高低频特征"""
    def __init__(self, features, mode, M=2, r=2, L=32) -> None:
        super().__init__()
        
        d = max(int(features/r), L)
        self.features = features

        self.fc = nn.Conv2d(features, d, 1, 1, 0)
        self.fcs = nn.ModuleList([])
        for i in range(M):
            self.fcs.append(
                nn.Conv2d(d, features, 1, 1, 0)
            )
        self.softmax = nn.Softmax(dim=1)
        self.out = nn.Conv2d(features, features, 1, 1, 0)

        # 根据 mode 选择合适的池化策略
        if mode[0] == 'train':
            self.gap = nn.AdaptiveAvgPool2d(1)
        elif mode[0] == 'test':
            if mode[1] == 'raincityscape' or mode[1] == 'raincityscape_pp':
                self.gap = AvgPool2d(base_size=512)
            elif mode[1] == 'rainhaze_synscapes':
                self.gap = AvgPool2d(base_size=400)
            else:
                self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, low, high):
        emerge = low + high
        emerge = self.gap(emerge)

        fea_z = self.fc(emerge)

        high_att = self.fcs[0](fea_z)
        low_att = self.fcs[1](fea_z)
        
        attention_vectors = torch.cat([high_att, low_att], dim=1)

        attention_vectors = self.softmax(attention_vectors)
        high_att, low_att = torch.chunk(attention_vectors, 2, dim=1)

        fea_high = high * high_att
        fea_low = low * low_att
        
        out = self.out(fea_high + fea_low) 
        return out


class DeepPoolLayer(nn.Module):
    # [创新点优化] 2025-10-03: 参考 SFNet-Optimized 添加多尺度注意力机制
    # 动机: 让网络自动学习不同池化尺度（8x8, 4x4, 2x2）的重要性权重
    # 改动: 添加轻量级注意力模块，为每个尺度的特征分配自适应权重
    # 预期: 提升多尺度特征融合的效率，增强不同尺度雨纹的去除能力
    def __init__(self, k, k_out, mode, use_attention=True):  # 添加 mode 参数
        super(DeepPoolLayer, self).__init__()
        self.pools_sizes = [8, 4, 2]
        self.use_attention = use_attention
        
        pools, convs, dynas = [], [], []
        for i in self.pools_sizes:
            pools.append(nn.AvgPool2d(kernel_size=i, stride=i))
            convs.append(nn.Conv2d(k, k, 3, 1, 1, bias=False))
            dynas.append(dynamic_filter(inchannels=k, mode=mode, kernel_size=3))  # 传入 mode
        
        self.pools = nn.ModuleList(pools)
        self.convs = nn.ModuleList(convs)
        self.dynas = nn.ModuleList(dynas)
        self.relu = nn.GELU()
        self.conv_sum = nn.Conv2d(k, k_out, 3, 1, 1, bias=False)
        
        # ⭐ 添加多尺度注意力机制（轻量级设计）
        if use_attention:
            self.attention = nn.Sequential(
                nn.Conv2d(k, k // 8, 1),
                nn.GELU(),
                nn.Conv2d(k // 8, len(self.pools_sizes), 1),
                nn.Softmax(dim=1)  # 在尺度维度上做softmax，保证权重和为1
            )

    def forward(self, x):
        x_size = x.size()
        resl = x
        
        # 计算多尺度注意力权重
        if self.use_attention:
            att_weights = self.attention(F.adaptive_avg_pool2d(x, 1))  # (B, 3, 1, 1)
        
        features = []
        for i in range(len(self.pools_sizes)):
            if i == 0:
                y = self.dynas[i](self.convs[i](self.pools[i](x)))
            else:
                # 修复尺寸不匹配：y_up上采样到pools[i](x)的精确尺寸
                pooled_x = self.pools[i](x)
                y_up_resized = F.interpolate(y_up, size=pooled_x.shape[2:], mode='bilinear', align_corners=True)
                y = self.dynas[i](self.convs[i](pooled_x + y_up_resized))
            
            # 上采样到原始尺寸
            y_upsampled = F.interpolate(y, x_size[2:], mode='bilinear', align_corners=True)
            
            # 应用注意力权重（如果启用）
            if self.use_attention:
                weight = att_weights[:, i:i+1, :, :]  # (B, 1, 1, 1)
                y_upsampled = y_upsampled * weight
            
            features.append(y_upsampled)
            
            if i != len(self.pools_sizes) - 1:
                y_up = y  # 保存当前层特征，下一层会resize到正确尺寸
        
        # 融合所有尺度的特征
        for feat in features:
            resl = torch.add(resl, feat)

        resl = self.relu(resl)
        resl = self.conv_sum(resl)

        return resl


class Patch_ap(nn.Module):
    def __init__(self, inchannel, mode, patch_size):
        super(Patch_ap, self).__init__()

        # 根据 mode 选择合适的池化策略
        if mode[0] == 'train':
            self.ap = nn.AdaptiveAvgPool2d((1,1))
        elif mode[0] == 'test':
            if mode[1] == 'raincityscape' or mode[1] == 'raincityscape_pp':
                self.ap = AvgPool2d(base_size=512)
            elif mode[1] == 'rainhaze_synscapes':
                self.ap = AvgPool2d(base_size=400)
            else:
                self.ap = nn.AdaptiveAvgPool2d((1,1))

        self.patch_size = patch_size
        self.channel = inchannel * patch_size ** 2
        self.h = nn.Parameter(torch.zeros(self.channel))
        self.l = nn.Parameter(torch.zeros(self.channel))

    def forward(self, x):
        # 确保输入尺寸可以被patch_size整除
        h, w = x.shape[2], x.shape[3]
        pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

        patch_x = rearrange(x, 'b c (p1 w1) (p2 w2) -> b c p1 w1 p2 w2', p1=self.patch_size, p2=self.patch_size)
        patch_x = rearrange(patch_x, ' b c p1 w1 p2 w2 -> b (c p1 p2) w1 w2', p1=self.patch_size, p2=self.patch_size)

        low = self.ap(patch_x)
        high = (patch_x - low) * self.h[None, :, None, None]
        out = high + low * self.l[None, :, None, None]
        out = rearrange(out, 'b (c p1 p2) w1 w2 -> b c (p1 w1) (p2 w2)', p1=self.patch_size, p2=self.patch_size)

        # 如果之前有padding，需要裁剪回原始尺寸
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h, :w]

        return out
