"""
DFRot Procrustes 旋转矩阵优化（CPU 版，适配 Qwen2.5-3B）

核心思想：DFRot 用正交 Procrustes 变换（SVD 闭式解）迭代优化旋转矩阵，
最小化旋转后激活值的量化误差。这是纯线性代数运算（SVD/QR），不需要梯度反传，
CPU 完全能跑。

用法:
    python3 optimize_procrustes_cpu.py \
        --calibration /workspace/qwen_dfrot/calibration/qwen2.5-3b_rmsnorm.pkl \
        --rotate_mode hadamard \
        --alpha 100 \
        --output_dir /workspace/qwen_dfrot/rotation
"""
import os
import pickle
import argparse
from functools import partial

import numpy as np
import torch
import tqdm


def to_numpy(data):
    return data.detach().cpu().numpy()


def print_log(print_string, log):
    print("{:}".format(print_string))
    log.write('{:}\n'.format(print_string))
    log.flush()


def is_pow2(n):
    return (n & (n - 1) == 0) and (n > 0)


def random_hadamard_matrix(shape, device):
    """生成随机化 Hadamard 矩阵（Sylvester 构造 + 随机符号）"""
    assert is_pow2(shape), f"shape={shape} 不是 2 的幂"
    # Sylvester Hadamard
    H = torch.tensor([[1.0]], device=device)
    while H.shape[0] < shape:
        H = torch.cat([
            torch.cat([H, H], dim=1),
            torch.cat([H, -H], dim=1),
        ], dim=0) / np.sqrt(2)
    # 随机符号翻转
    torch.manual_seed(0)
    D = torch.diag(torch.randint(0, 2, (shape,), device=device).float() * 2 - 1)
    return (D @ H).to(torch.float32)


class ActQuantizer:
    """简单的对称激活量化器（模拟 W4 量化）"""
    def __init__(self):
        self.scale = None
        self.zero_point = None

    def configure(self, n_bits, groupsize=-1, sym=True, clip_ratio=1.0):
        self.n_bits = n_bits
        self.sym = sym
        self.clip_ratio = clip_ratio
        self.qmin = -(2 ** (n_bits - 1))
        self.qmax = 2 ** (n_bits - 1) - 1

    def find_params(self, x):
        if self.sym:
            max_val = x.abs().amax() * self.clip_ratio
            self.scale = max_val / self.qmax
            self.zero_point = 0
        else:
            min_val = x.amin()
            max_val = x.amax()
            self.scale = (max_val - min_val) / (self.qmax - self.qmin)
            self.zero_point = torch.round(-min_val / self.scale)

    def __call__(self, x):
        if self.sym:
            x_q = torch.clamp(torch.round(x / self.scale), self.qmin, self.qmax)
            return x_q * self.scale
        else:
            x_q = torch.clamp(torch.round(x / self.scale) + self.zero_point, self.qmin, self.qmax)
            return (x_q - self.zero_point) * self.scale

    def free(self):
        self.scale = None
        self.zero_point = None


def quant_func(x, n_bits, sym=True, clip_ratio=1.0):
    quantizer = ActQuantizer()
    quantizer.configure(n_bits, groupsize=-1, sym=sym, clip_ratio=clip_ratio)
    quantizer.find_params(x)
    x = quantizer(x)
    quantizer.free()
    return x


def orthogonal_procrustes(A, B):
    """正交 Procrustes 问题：找正交矩阵 R 使 ||A R - B|| 最小
    闭式解：R = U @ Vt，其中 U S Vt = SVD(A^T @ B)
    """
    C = torch.matmul(A.T, B)
    U, _, Vt = torch.linalg.svd(C, full_matrices=True)
    R = torch.matmul(U, Vt)
    return R


@torch.no_grad()
def get_best_rotate_via_procrustes(A_init, log_func, n_bits=4, steps=1000,
                                    show_init=False, clip_ratio=1.0, args=None):
    """通过 Procrustes 迭代优化找最佳旋转矩阵"""
    shape = A_init.shape[-1]
    if show_init:
        # 初始化随机 Hadamard 和随机正交矩阵
        hadamard = random_hadamard_matrix(shape, A_init.device).to(dtype=torch.float32)
        R = torch.randn(shape, shape)
        R_random = torch.linalg.qr(R)[0].to(A_init)
        # 初始量化误差
        init_loss = torch.norm(A_init - quant_func(A_init, n_bits, clip_ratio=clip_ratio))
        log_func(f"Init Quantization Error: {init_loss:.5f}")
        # Hadamard 旋转后的量化误差
        hadamard_x1 = A_init @ hadamard - quant_func(A_init @ hadamard, n_bits, clip_ratio=clip_ratio)
        hadamard_x1_loss = torch.norm(hadamard_x1)
        log_func(f"Hadamard Quantization Error: {hadamard_x1_loss:.5f}")
        # 随机正交旋转后的量化误差
        random_loss = torch.norm(A_init @ R_random - quant_func(A_init @ R_random, n_bits, clip_ratio=clip_ratio))
        log_func(f"Random Quantization Error: {random_loss:.5f}")
        if args.rotate_mode == 'hadamard':
            return hadamard
        elif args.rotate_mode == 'random':
            return R_random
        else:
            raise NotImplementedError

    # Procrustes 优化
    A = A_init
    R_accumulate = torch.eye(shape).to(A_init)
    best_loss = torch.norm(A - quant_func(A, n_bits=n_bits, clip_ratio=clip_ratio)) + 100

    for step in tqdm.tqdm(range(1, steps + 1), desc="(Procrustes) Optimization"):
        A_ = A @ R_accumulate
        B_ = quant_func(A_, n_bits=n_bits, clip_ratio=clip_ratio)
        R = torch.linalg.qr(orthogonal_procrustes(A_, B_))[0]
        loss = torch.norm(A @ R_accumulate @ R - quant_func(A @ R_accumulate @ R, n_bits=n_bits, clip_ratio=clip_ratio))
        log_func(f"Step: {step} Loss: {loss:.5f}")
        if loss <= best_loss and (best_loss - loss) > 0.1:
            best_loss = loss
            R_accumulate = R_accumulate @ R
        else:
            break

    return R_accumulate


def get_data(saved_path):
    """读取校准数据并拼接（支持多样本）"""
    with open(saved_path, 'rb') as f:
        loaded_dict = pickle.load(f)
    # 只取 RMSNorm 输出（跳过 QK/Value），拼接所有样本
    rmsnorm_data = []
    for name, value in loaded_dict.items():
        if "norm" in name:
            for sample in value:  # value 是 list，每个元素是一个样本的激活
                rmsnorm_data.append(sample.squeeze())
    output = np.concatenate(rmsnorm_data, axis=0)
    return output


def main():
    torch.manual_seed(42)
    parser = argparse.ArgumentParser()
    parser.add_argument('--calibration', type=str,
                        default='/workspace/qwen_dfrot/calibration/qwen2.5-3b_rmsnorm.pkl')
    parser.add_argument('--rotate_mode', type=str, default='hadamard',
                        choices=['hadamard', 'random'])
    parser.add_argument('--data_principle', type=str, default='alter', choices=['alter'])
    parser.add_argument('--alpha', type=float, default=100,
                        help='massive activation importance weight')
    parser.add_argument('--output_dir', type=str, default='/workspace/qwen_dfrot/rotation')
    parser.add_argument('--alter_num', type=int, default=100,
                        help='number of alternating optimization rounds')
    parser.add_argument('--n_bits', type=int, default=4)
    args = parser.parse_args()

    device = 'cpu'  # CPU 版本
    model_name = 'Qwen2.5-3B'

    os.makedirs(args.output_dir, exist_ok=True)
    log = open(os.path.join(args.output_dir, f'{model_name}_procrustes.txt'), 'w')
    log_func = partial(print_log, log=log)
    log_func(f"{model_name}")
    log_func(f"rotate_mode={args.rotate_mode}, alpha={args.alpha}, alter_num={args.alter_num}")

    # 加载校准数据
    log_func(f"加载校准数据: {args.calibration}")
    data_collects = get_data(args.calibration)
    shape = data_collects.shape[-1]
    log_func(f"校准数据形状: {data_collects.shape}, hidden_dim={shape}")

    A_init = torch.from_numpy(data_collects).to(device=device, dtype=torch.float32)

    # 获取初始旋转（Hadamard 或随机正交）
    StartR = get_best_rotate_via_procrustes(
        A_init=A_init, n_bits=args.n_bits, log_func=log_func,
        steps=0, show_init=True, clip_ratio=1.0, args=args
    )

    # 交替优化
    _A = A_init @ StartR
    error_A_init = torch.norm(A_init - quant_func(A_init, n_bits=args.n_bits), dim=-1)
    R_random = torch.linalg.qr(torch.randn(shape, shape))[0].to(A_init)
    error_random = torch.norm(A_init @ R_random - quant_func(A_init @ R_random, n_bits=args.n_bits), dim=-1)
    R_optimize = torch.eye(shape).to(device)

    alter_num = args.alter_num
    threshold = 8.5

    for idx in range(alter_num):
        # 对量化误差小的样本（massive activation）加权
        A = torch.where(error_A_init.reshape(-1, 1) < threshold, _A * args.alpha, _A)
        num = torch.sum(error_A_init.reshape(-1, 1) < threshold)
        log_func(f"{idx}-step the data shape is: {A.shape}, weighted samples: {num}")
        log_func(f"Initialize: {torch.norm(A @ R_optimize - quant_func(A @ R_optimize, args.n_bits, True, 1.0)):.5f}")

        procrustes = get_best_rotate_via_procrustes(
            A @ R_optimize, log_func, n_bits=args.n_bits,
            steps=1, clip_ratio=1.0, args=args
        )
        R_optimize = R_optimize @ procrustes
        R_optimize = torch.linalg.qr(R_optimize)[0]

    # 最终旋转矩阵
    R_optimize = StartR @ R_optimize
    log_func(f"Sum of Diag(R @ R.T): {torch.sum(torch.diag(R_optimize @ R_optimize.T)):.5f}")

    loss = torch.norm(A_init @ R_optimize - quant_func(A_init @ R_optimize, n_bits=args.n_bits, clip_ratio=1.0))
    log_func(f"Final Quantization Error: {loss:.5f}")

    # 保存旋转矩阵
    R_optimize = to_numpy(R_optimize)
    save_path = os.path.join(args.output_dir, f"{model_name}-{args.n_bits}.npy")
    np.save(save_path, R_optimize)
    log_func(f"旋转矩阵已保存: {save_path}, shape={R_optimize.shape}")
    log.close()


if __name__ == "__main__":
    main()
