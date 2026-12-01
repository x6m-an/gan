# GAN 与 Diffusion 图像生成实验

这是一个可直接训练、采样和继续实验的 PyTorch 教学项目。项目包含两个互相独立的生成模型：

1. **DCGAN**：生成器把随机噪声一次性映射为图像，判别器判断图像是真实还是伪造。
2. **DDPM + U-Net**：模型学习每个时间步加入的噪声，采样时从纯高斯噪声逐步去噪。项目同时实现更快的 DDIM 采样器。

为了无需联网也能复现，默认数据是程序化生成的 32×32 彩色几何图形。项目也保留了 MNIST 和 CIFAR-10 数据入口。

## 项目结构

```text
image_generation_lab/
├── image_gen_lab/
│   ├── data.py          # 几何图形、MNIST、CIFAR-10 数据
│   ├── gan.py           # DCGAN 生成器与判别器
│   ├── diffusion.py     # U-Net、DDPM 加噪/损失/采样、DDIM
│   └── utils.py         # 图像网格、日志、训练曲线
├── train_gan.py
├── train_diffusion.py
├── generate.py
├── make_comparison.py
├── tests/test_smoke.py
├── runs/
│   ├── gan_shapes/
│   └── diffusion_shapes/
└── requirements.txt
```

## 两种网络的本质区别

| 对比项  | GAN               | Diffusion（DDPM）                  |
| ---- | ----------------- | -------------------------------- |
| 训练方式 | 生成器与判别器对抗优化       | 回归“加入的噪声”，目标为 MSE                |
| 生成过程 | 单次前向：`z → G(z)`   | 多步反向去噪：`x_T → x_{T-1} → … → x_0` |
| 随机性  | 主要来自初始 latent `z` | 初始噪声及每步反向转移噪声                    |
| 优点   | 采样快、图像边缘通常较锐利     | 训练目标稳定、分布覆盖通常更好                  |
| 主要难点 | 模式崩塌、判别器与生成器失衡    | 多步采样较慢、需要较多训练计算                  |

## 已验证结果

项目已在 PyTorch 2.15、CUDA 13.2 和 RTX 4060 Laptop GPU 上完成训练与采样。下图中第一行是目标数据，后两行分别是 GAN 和 DDPM 的生成结果：

![三种图像网格对比](comparison.png)

- DCGAN：训练 5000 步，约 272 秒。最后 500 步平均 `D_loss=0.615`、`G_loss=1.278`。对抗损失本身不要求降到零，应结合样本判断平衡。
- DDPM：累计训练 8000 步，约 14 分钟，U-Net 约 295 万参数。最后 500 步平均噪声预测 MSE 为 0.032。最终图使用 EMA 模型和 100 步 DDIM 采样。
- 两个已训练检查点位于 `runs/*/checkpoint.pt`，可以直接运行 `generate.py`，无需重新训练。

## 1. DCGAN

生成器接收 `z ∈ R^100`，先变换到 `4×4` 特征图，再通过转置卷积逐步上采样到 `32×32×3`。生成器末层使用 `Tanh`，因此训练图像与输出都落在 `[-1,1]`。

判别器是一个卷积二分类器，真实图标签为 1、伪造图标签为 0。核心目标是：

```text
min_G max_D  E[log D(x)] + E[log(1 - D(G(z)))]
```

代码采用非饱和生成器损失 `-log D(G(z))`，并加入 0.95 的真实标签平滑。Adam 参数为 `lr=2e-4, β=(0.5, 0.999)`，这组设置是 DCGAN 的常用稳定配置。

训练：

```powershell
python train_gan.py --max-steps 5000
```

输出位于 `runs/gan_shapes/`：

- `gan_samples.png`：固定 latent 的最终生成结果
- `samples_latest.png`：最后一次采样预览
- `training_curves.png`：生成器与判别器损失
- `checkpoint.pt`：模型、优化器与训练配置

## 2. DDPM Diffusion

前向过程逐步加入高斯噪声。给定干净图像 `x_0`，可以直接跳到任意时间步 `t`：

```text
q(x_t | x_0) = N(x_t; sqrt(ᾱ_t) x_0, (1 - ᾱ_t) I)
α_t = 1 - β_t
ᾱ_t = ∏_{s=1}^t α_s
```

代码使用线性噪声计划：`β` 从 `1e-4` 增长至 `0.02`，共 1000 步。U-Net 输入加噪图 `x_t` 和时间步 `t`，预测加入的噪声 `ε`。训练目标就是：

```text
L_simple = E[ || ε - ε_θ(x_t, t) ||² ]
```

反向采样使用预测噪声计算 `x_{t-1}` 的均值，并在非零时间步加入后验方差噪声。完整 DDPM 需要遍历所有时间步，较慢；`ddim_sample()` 通过跳步实现更快的近似采样。

训练：

```powershell
python train_diffusion.py --max-steps 8000
```

输出位于 `runs/diffusion_shapes/`：

- `diffusion_samples.png`：EMA U-Net 的最终 DDIM 样本
- `samples_latest.png`：训练过程中的预览
- `training_curves.png`：噪声预测损失
- `checkpoint.pt`：普通模型、EMA 模型及优化器

## 单独生成新图像

GAN：

```powershell
python generate.py `
  --model gan `
  --checkpoint runs/gan_shapes/checkpoint.pt `
  --num 64 `
  --output generated_gan.png
```

Diffusion 的快速 DDIM 采样：

```powershell
python generate.py `
  --model diffusion `
  --checkpoint runs/diffusion_shapes/checkpoint.pt `
  --sampler ddim `
  --steps 100 `
  --num 64 `
  --output generated_diffusion.png
```

Diffusion 的完整 1000 步 DDPM 采样：

```powershell
python generate.py `
  --model diffusion `
  --checkpoint runs/diffusion_shapes/checkpoint.pt `
  --sampler ddpm `
  --num 16
```

## 使用真实数据

MNIST 是单通道数据：

```powershell
python train_gan.py `
  --dataset mnist --channels 1 --download --max-steps 5000
```

```powershell
python train_diffusion.py `
  --dataset mnist --channels 1 --download --max-steps 8000
```

CIFAR-10 使用三通道数据。真实数据的分布远复杂于本项目的几何图形，建议增大训练步数、通道数与 U-Net 深度：

```powershell
python train_diffusion.py `
  --dataset cifar10 --channels 3 --download `
  --base-channels 64 --max-steps 50000
```

## 测试

```powershell
python -m unittest discover -s tests -v
```

测试覆盖几何数据范围、GAN 前向与反向传播、U-Net 输出形状、DDPM 损失和 DDIM 采样。

## 实验建议

- 调整 GAN 的 `--latent-dim`、`--base-channels`，观察容量和模式崩塌。
- 比较 Diffusion 的 `--sampler ddim --steps 20/50/100` 与完整 DDPM 的耗时和画质。
- 修改 `SyntheticShapes` 的形状、颜色和噪声，验证模型是否真的学习了数据规律。
- 将 32×32 扩展到 64×64 后增加训练时间；更大的图像需要更深 U-Net、更多通道和注意力。

## 局限与扩展

这是以理解原理为目标的紧凑实现。现代高质量文生图系统通常使用 Latent Diffusion、VAE、文本编码器与交叉注意力，并在大规模图文对上训练。本项目的 U-Net 没有文本条件，因此生成的是训练数据分布中的无条件样本；这里的 DDIM 也是教学型实现，完整 DDIM/PLMS/DPM-Solver 调度器会更复杂。
