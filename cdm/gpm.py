import re
import torch
import timm

import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm
from scipy.ndimage import gaussian_filter
from utils.util import cal_anomaly_map, log_local, create_logger
from utils.eval_helper import dump, log_metrics, merge_together, performances, save_metrics
from cdm.param import no_trained_para, control_trained_para, contains_any, sub_
from cdm.mha import MultiheadAttention

import os

from cdm.sd_amn import SD_AMN
from ldm.util import log_txt_as_img, exists, instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler
from cdm.vit import *


class CDAD(SD_AMN):
    """
    The implementation of GPM and iSVD
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.project = {}
        self.act = {}
        # 

    def get_activation(self, name):
        def hook(model, input, output):
            if (isinstance(model, nn.Linear)
                    or isinstance(model, nn.modules.linear.NonDynamicallyQuantizableLinear)
                    or isinstance(model, MultiheadAttention)):

                input_channel = input[0].shape[-1]

                mat = input[0].reshape(-1, input_channel).t().cpu()

                if name in self.act.keys():
                    self.act[name] = torch.cat([self.act[name], mat], dim=1)
                else:
                    self.act[name] = mat

            elif isinstance(model, nn.Conv2d):
                batch_size, input_channel, input_map_size, _ = input[0].shape
                padding = model.padding[0]
                kernel_size = model.kernel_size[0]
                stride = model.stride[0]

                mat = F.unfold(input[0], kernel_size=kernel_size, stride=stride, padding=padding).transpose(0, 1).reshape(kernel_size*kernel_size*input_channel, -1).detach().cpu()

                if name in self.act.keys():
                    self.act[name] = torch.cat([self.act[name], mat], dim=1)
                else:
                    self.act[name] = mat

        return hook

    @torch.no_grad()
    def test_step(self, batch, batch_idx):
        if batch_idx % 10 == 0:
            _ = self.log_images_test(batch)

    @torch.no_grad()
    def on_test_batch_end(self, outputs, batch, batch_idx, dataloader_idx):
        if batch_idx % 10 == 0:
            for name, act in self.act.items():
                U, S, Vh = torch.linalg.svd(act.cuda(), full_matrices=False)

                sval_total = (S**2).sum()
                sval_ratio = (S**2) / sval_total
                r = max(torch.sum(torch.cumsum(sval_ratio, dim=0) < 0.99), 1)
                self.act[name] = U[:, :r].cpu()
                
                # # 使用FFT将激活投影到频域
                # act_cuda = act.cuda()
                # act_freq = torch.fft.fft(act_cuda, dim=0)
                
                # # 计算频域功率谱
                # power_spectrum = torch.abs(act_freq) ** 2
                
                # # 计算每个频率分量的能量（在样本维度求和）
                # freq_energy = power_spectrum.sum(dim=1)  # [feature_dim]
                
                # # 计算总功率（0维标量）
                # total_power = freq_energy.sum()  # scalar
                
                # # 计算功率比例
                # power_ratio = freq_energy / total_power  # [feature_dim]
                
                # # 按频率分量的功率大小排序
                # sorted_power_ratio, sorted_indices = torch.sort(power_ratio, descending=True)
                
                # # 计算累积功率比例，保留99%的能量
                # cumulative_power_ratio = torch.cumsum(sorted_power_ratio, dim=0)
                
                # # 找到保留99%能量所需的频率分量数量
                # r = max(torch.sum(cumulative_power_ratio < 0.99).item() + 1, 1)
                
                # # 选择前r个最重要的频率分量
                # selected_indices = sorted_indices[:r]
                
                # # 更优方案：直接构造傅里叶基函数投影矩阵
                # # 避免逆FFT重构的计算冗余和数值误差
                # m = act.shape[0]  # 时间维度长度
                # device = act_cuda.device
                
                # # 构造选中频率分量对应的傅里叶基函数矩阵
                # # 使用余弦基函数处理实数信号
                # fourier_basis = torch.zeros(m, r, device=device, dtype=torch.float32)
                
                # for i, freq_idx in enumerate(selected_indices):
                #     # 构造第freq_idx个频率分量的余弦基函数
                #     # 对于k=0（直流分量），基函数为常数1/sqrt(m)
                #     if freq_idx == 0:
                #         fourier_basis[:, i] = 1.0 / torch.sqrt(torch.tensor(m, dtype=torch.float32))
                #     else:
                #         # 对于k>0，基函数为sqrt(2/m) * cos(2*pi*k*n/m)
                #         n = torch.arange(m, device=device, dtype=torch.float32)
                #         fourier_basis[:, i] = torch.sqrt(torch.tensor(2.0/m)) * torch.cos(2 * torch.pi * freq_idx * n / m)
                
                # # 直接使用傅里叶基函数矩阵作为投影算子
                # # 维度为[m, r]，与原始SVD方法完全兼容
                # self.act[name] = fourier_basis.cpu()
                

    @torch.no_grad()
    def on_test_end(self):
        i=0
        for name, act in self.act.items():
            if not name in self.project.keys():
                self.project[name] = act.cuda()
            else:
                # 将act投影到频域并计算功率P
                act_freq = torch.fft.fft(act.cuda(), dim=0)
                P = torch.abs(act_freq) ** 2  # 功率谱
                
                # 计算原始act的总功率
                act_total_power = P.sum()  # 原始信号的总功率
                
                # 计算残差激活
                act_hat = act.cuda() - self.project[name] @ self.project[name].t() @ act.cuda()
                
                # 将act_hat投影到频域并计算总能量P1
                act_hat_freq = torch.fft.fft(act_hat, dim=0)
                P1 = torch.abs(act_hat_freq) ** 2  # act_hat的功率谱
                
                # 计算act_hat在每个频率点上的功率分布
                freq_power_distribution = P1.sum(dim=1)  # 每个频率点的总功率
                
                # 计算P1的总功率
                act_hat_total_power = P1.sum()
                
                # 计算频率域的能量比例（相对于原始act的总功率）
                freq_power_ratio = freq_power_distribution / act_total_power
                
                # 按照原有的能量选择标准筛选频率分量
                # accumulated_power表示(P总功率 - P1总功率) / P总功率
                accumulated_power = (act_total_power - act_hat_total_power) / act_total_power
                r = 0
                print("begin")
                for ii in range(freq_power_ratio.shape[0]):
                    if accumulated_power < 0.75:  # 使用75%的能量阈值
                        accumulated_power += freq_power_ratio[ii]
                        r += 1
                    else:
                        break
                
                
                
                # 将筛选出的分量整合到投影矩阵中
                self.project[name] = torch.cat([self.project[name], act_hat[:, :r]], dim=1)
            
        torch.save(self.project, f"project/{self.log_name}.pt")

        for value in self.hook_handle.values():
            value.remove()

        self.task_id += 1
        self.max_check = 0.0

    @torch.no_grad()
    def on_test_start(self):

        self.hook_handle = {}
        del self.act
        self.act = {}
        for name, module in self.model.diffusion_model.named_modules():
            if name in self.unet_train_param_name:
                self.hook_handle[name] = module.register_forward_hook(self.get_activation(name))

        for name, module in self.control_model.named_modules():
            if name in self.control_train_param_name:
                self.hook_handle[name] = module.register_forward_hook(self.get_activation(name))


