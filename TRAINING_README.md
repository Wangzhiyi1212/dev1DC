# Any2Full Training Pipeline

完整的从Depth Anything V2预训练权重训练Any2Full模型的pipeline。

## 目录结构

```
/data1/wzy/ws/proj/Any2Full/
├── train.py                  # 主训练脚本
├── train_datasets.py         # 数据集加载器
├── train_losses.py          # 损失函数
├── run_train.sh             # 训练启动脚本
└── model/ours/              # 模型定义
```

## 数据集准备

数据集已存在于 `/data1/wzy/datasets/`:
- **Hypersim**: 60,000 室内样本
- **VKITTI2**: 10,000 户外样本  
- **TartanAir**: 15,000 室内+户外样本

数据集格式：
- **Hypersim**: RGB (tonemap.jpg) + Depth (HDF5格式，meters)
- **VKITTI2**: RGB (jpg) + Depth (PNG，uint16，cm单位，65535=invalid)
- **TartanAir**: RGB (png) + Depth (npy格式，meters)

## 训练细节

### 模型配置
- **Backbone**: Depth Anything V2 ViT-B (冻结)
- **训练部分**: Scale-aware Prompt Encoder (SAPE)
- **初始权重**: `/data1/wzy/ws/pretrained/pretraind2/depth_anything_v2_vitb.pth`

### 训练参数（论文设定）
- **Total steps**: 224,000
- **Warmup steps**: 10,000
- **Batch size**: 16 (4 per GPU × 4 GPUs)
- **Learning rate**: 5e-5
- **Optimizer**: Adam
- **Scheduler**: Cosine with warmup
- **Max depth**: 80m

### 损失函数
```python
L_total = 0.5*L_ssi + 0.5*L_gm + 0.5*L_anchor + 0.5*L_rssim
```
- **L_ssi**: Scale-Shift Invariant Loss (全局)
- **L_gm**: Gradient Matching Loss (边缘锐度)
- **L_anchor**: Anchor Consistency Loss (稀疏点对齐)
- **L_rssim**: Relative SSIM Loss (结构相似性)

### 深度采样策略
训练时随机选择：
1. **Random Sampling**: 随机采样0.1%-5%的点
2. **Hole Sampling**: 随机1-5个连续缺失区域

## 快速开始

### 1. 环境准备
```bash
conda activate a2f
# 或安装依赖
pip install torch==2.1.0 torchvision==0.16.0 numpy pillow matplotlib scipy opencv-python h5py wandb
```

### 2. 单机多卡训练（推荐）
```bash
bash scripts/train_any2full.sh
```

### 3. 单卡训练（调试）
```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
    --data_root /data1/wzy/datasets \
    --da_ckpt_path /data1/wzy/ws/pretrained/pretraind2/depth_anything_v2_vitb.pth \
    --encoder vitb \
    --batch_size 4 \
    --total_steps 224000 \
    --out_dir experiments/any2full_debug
```

### 4. 自定义训练
```bash
python train.py \
    --data_root /data1/wzy/datasets \
    --hypersim_samples 30000 \
    --vkitti2_samples 5000 \
    --tartanair_samples 10000 \
    --da_ckpt_path /data1/wzy/ws/pretrained/pretraind2/depth_anything_v2_vitb.pth \
    --encoder vitb \
    --batch_size 2 \
    --num_workers 4 \
    --total_steps 100000 \
    --lr 3e-5 \
    --out_dir experiments/custom_train
```

## 训练监控

### WandB（推荐）
```bash
# 启用wandb
python train.py --use_wandb --wandb_project my-any2full
```

### 本地日志
训练日志保存在 `{out_dir}/`:
- `ckpt_*.pth`: EMA 推理权重
- `train_state_*.pth`: 训练恢复状态
- `final.pth`: 最终 EMA 权重

## 验证

训练完成后验证模型：
```bash
python evalScripts/eval_kitti_dc.py \
    --data_root /data1/wzy/datasets/kitti_dc/depth_selection/val_selection_cropped \
    --checkpoint experiments/any2full_vitb_*/final.pth \
    --encoder vitb \
    --out_dir eval_results/my_model
```

## 预期结果

### 训练时长
- 4×RTX 3090: ~70小时
- 1×RTX 3090: ~280小时

### 内存占用
- ViT-B: ~18GB per GPU (batch_size=4)
- ViT-L: ~22GB per GPU (batch_size=2)

### 性能基准（KITTI DC val）
- **Target**: RMSE < 800mm, REL < 3%

## 故障排查

### OOM错误
```bash
# 减小batch size
python train.py --batch_size 2
```

### 数据集路径错误
检查软链接：
```bash
ls -la /data1/wzy/datasets/
# 应该看到 hypersim -> /data1/chr/datasets/hypersim
```

### 权重加载错误
确认DAV2-B权重存在：
```bash
ls -lh /data1/wzy/ws/pretrained/pretraind2/depth_anything_v2_vitb.pth
# 应该显示 ~800MB
```

## 模型导出

训练完成后转换为推理格式：
```bash
python -c "
import torch
ckpt = torch.load('experiments/any2full_vitb_*/final_model.pth')
torch.save(ckpt, 'pretrained/Any2Full_vitb_custom.pth.tar')
print('Model exported successfully!')
"
```

## 参考

论文训练设置：
- 60K Hypersim + 10K VKITTI2 + 15K TartanAir
- 224K steps, 10K warmup, cosine decay
- Batch 16, LR 5e-5, Adam optimizer
- 冻结DA backbone，仅训练SAPE
