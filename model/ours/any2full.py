import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import time
from model.ours.config import model_configs
from model.ours.logger import Log
import os
from pathlib import Path
from model.ours.depth_anything_v2.dpt import DPTHead
from model.ours.prompt_dinov2 import DINOv2 as PromptDINOv2
from model.ours.ramp_modules import DifferentiableMetricAlignment, DensityAwareFRP


class Any2Full(nn.Module):
    

    def __init__(self,
                 encoder='vitl', da_ckpt_path='checkpoints/promptda_vitl.ckpt', args=None):
        super().__init__()
        self.args=args
        self.patch_size = 14  # patch size of the pretrained DINOv2 model
        self.use_bn = False
        self.use_clstoken = False
        
        self.output_act = 'None'

        model_config = model_configs[encoder]

        self.encoder = encoder
        self.model_config = model_config
        self.intermediate_layer_idx = {
            'vits': [2, 5, 8, 11],
            'vitb': [2, 5, 8, 11], 
            'vitl': [4, 11, 17, 23], 
            'vitg': [9, 19, 29, 39]
        }

        self.pretrained = PromptDINOv2(
            model_name=encoder,
            blocks_to_take_list=self.intermediate_layer_idx[encoder],
        )
        
        dim = self.pretrained.blocks[0].attn.qkv.in_features
        self.pretrained_prompt_depth_fusion=nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim*2, dim),
                nn.GELU(),
                nn.Linear(dim, dim)
            ) for i in range(len(self.intermediate_layer_idx[encoder])-1)
        ])
        
        self.pretrained_prompt_depth_scale=nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim)
            ) for i in range(len(self.intermediate_layer_idx[encoder])-1)
        ])
        
        
        self.infer_time=0

                    
                    
        self.depth_head = DPTHead(
                                  in_channels=dim,
                                  features=model_config['features'],
                                  out_channels=model_config['out_channels'],
                                  use_bn=self.use_bn,
                                  use_clstoken=self.use_clstoken)

        self.use_da_frp = bool(int(self._arg('use_da_frp', 0)))
        self.use_dma = bool(int(self._arg('use_dma', 0))) or self.use_da_frp
        if self.use_da_frp and self.args is not None:
            self.args.use_dma = 1
        if self.use_dma:
            self.metric_align = DifferentiableMetricAlignment(
                eps=float(self._arg('dma_eps', 1e-6)),
                min_points=int(self._arg('dma_min_points', 2)),
            )
        if self.use_da_frp:
            self.da_frp = DensityAwareFRP(
                iters=int(self._arg('frp_iters', 2)),
                lam=float(self._arg('frp_lam', 0.2)),
                mu=float(self._arg('frp_mu', 0.05)),
                tau=float(self._arg('frp_tau', 2.0)),
                gamma_max=float(self._arg('frp_gamma_max', 0.25)),
                residual_clip=float(self._arg('frp_residual_clip', 0.05)),
            )
        
        if da_ckpt_path is not None:
            self.load_pretrainedDA(da_ckpt_path)
            if getattr(self.args, 'prompt_identity_init', True):
                self.init_prompt_fusion_identity()
            self.configure_trainable_parameters()
       

    
    def init_prompt_fusion_identity(self):
        """
        Start the newly initialized decoder FiLM heads as an identity residual.

        This keeps the frozen Depth Anything v2 path intact at step 0:
        fused = (1 + 0) * mde_feat + 0.
        """
        for head in list(self.pretrained_prompt_depth_scale) + list(self.pretrained_prompt_depth_fusion):
            last = head[-1]
            if isinstance(last, nn.Linear):
                nn.init.zeros_(last.weight)
                if last.bias is not None:
                    nn.init.zeros_(last.bias)

    def configure_trainable_parameters(self):
        mode = self._arg('prompt_train_mode', 'auto')
        train_inner = bool(int(self._arg('train_inner_prompt_depth', 1)))
        if mode == 'auto':
            mode = 'sape_full' if train_inner else 'film'

        print("Monodcular Depth Model-Encoder FREEZE !!")
        for _, var in self.pretrained.named_parameters():
            var.requires_grad = False

        if mode == 'sape_full':
            for name, var in self.pretrained.named_parameters():
                if 'prompt_depth' in name or 'prompt_detph_norm' in name:
                    var.requires_grad = True
        elif mode == 'sape_le':
            for name, var in self.pretrained.named_parameters():
                if name.startswith('prompt_depth_embedding') or name.startswith('prompt_detph_norm'):
                    var.requires_grad = True
        elif mode == 'film':
            pass
        else:
            raise ValueError(f'Unknown prompt_train_mode: {mode}')

        for var in self.pretrained_prompt_depth_scale.parameters():
            var.requires_grad = True
        for var in self.pretrained_prompt_depth_fusion.parameters():
            var.requires_grad = True

        for module_name in ['metric_align', 'da_frp']:
            if hasattr(self, module_name):
                for var in getattr(self, module_name).parameters():
                    var.requires_grad = True

        print("Monodcular Depth Model-Decoder FREEZE !!")
        for _, var in self.depth_head.named_parameters():
            var.requires_grad = False

    def _arg(self, name, default):
        return getattr(self.args, name, default) if self.args is not None else default

    def _prompt_runtime_limits(self):
        warmup_steps = int(self._arg('prompt_warmup_steps', 0) or 0)
        current_step = int(self._arg('current_step', warmup_steps) or 0)
        warmup_factor = 1.0 if warmup_steps <= 0 else min(1.0, current_step / max(1, warmup_steps))

        scale_limit = float(self._arg('prompt_scale_limit', 1.0))
        fusion_limit = float(self._arg('prompt_fusion_scale', 1.0))
        final_scale_limit = self._arg('prompt_scale_final_limit', None)
        final_fusion_limit = self._arg('prompt_fusion_final_scale', None)
        if final_scale_limit is None:
            final_scale_limit = scale_limit
        if final_fusion_limit is None:
            final_fusion_limit = fusion_limit

        ramp_start = int(self._arg('prompt_capacity_ramp_start', -1))
        if ramp_start < 0:
            ramp_start = warmup_steps
        ramp_steps = int(self._arg('prompt_capacity_ramp_steps', 0) or 0)
        if ramp_steps > 0 and current_step > ramp_start:
            ramp_t = min(1.0, (current_step - ramp_start) / max(1, ramp_steps))
            scale_limit = scale_limit + (float(final_scale_limit) - scale_limit) * ramp_t
            fusion_limit = fusion_limit + (float(final_fusion_limit) - fusion_limit) * ramp_t
        elif ramp_steps == 0 and current_step >= ramp_start:
            scale_limit = float(final_scale_limit)
            fusion_limit = float(final_fusion_limit)

        residual_mode = self._arg('prompt_residual_mode', 'raw')
        if residual_mode != 'bounded':
            return residual_mode, 1.0, 1.0, 1.0
        return residual_mode, warmup_factor, scale_limit * warmup_factor, fusion_limit * warmup_factor


    def load_any2full_state_dict(self, state: dict):
        cleaned = {k.replace('module.', ''): v for k, v in state.items()}
        self.load_state_dict(cleaned, strict=True)

    def load_pretrainedDA(self, da_ckpt_path):
        if os.path.exists(da_ckpt_path):
            Log.info(f'Loading pretrained DepthAnything checkpoint from {da_ckpt_path}')
            checkpoint = torch.load(da_ckpt_path, map_location='cpu')
            missing, unexpected = self.load_state_dict(checkpoint, strict=False)
            print(f"Loaded DA-V2 weights: {len(checkpoint)} keys, "
                  f"missing={len(missing)} unexpected={len(unexpected)}")
            if missing:
                print(f"  Missing (first 5): {missing[:5]}")
            del checkpoint
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            Log.warn(f'Checkpoint {da_ckpt_path} not found')
    

    def forward(self, x, prompt_depth=None):
        start_time=time.time()
        resize_mode='resize'
        if prompt_depth is None:
            prompt_depth=x['dep']
            rgb=x['rgb']
        else:
            prompt_depth=prompt_depth
            rgb=x
        if resize_mode =='pad':
            rgb, pad = self.pad_to_multiple(rgb,mode='replicate')
            prompt_depth, pad = self.pad_to_multiple(prompt_depth,mode='constant')
        elif resize_mode == 'resize':
            rgb, diff = self.resize_to_multiple(rgb, mode='bicubic')
            prompt_depth, diff = self.resize_to_multiple(prompt_depth,mode='nearest')

        raw_sparse_depth = prompt_depth
        min_depth = float(self._arg('min_depth', 1e-6))
        raw_sparse_mask = (
            torch.isfinite(raw_sparse_depth)
            & (raw_sparse_depth > min_depth)
        ).float()
        
        # Treat prompt depth as disparity
        prompt_disparity= self.disparity_to_depth(prompt_depth)
        
        # Normalize input
        bias,scale=self.get_depth_bias_scale(prompt_disparity)
        prompt_disparity=(prompt_disparity-bias.view(-1, 1, 1, 1).detach())/(scale.view(-1, 1, 1, 1).detach())
        
        
        assert torch.isfinite(prompt_disparity).all(), "Input contains nan or inf"


        _residual_mode, _warmup_factor, _eff_scale, _eff_fusion = self._prompt_runtime_limits()

        features= self.pretrained.get_intermediate_layers(rgb,prompt_disparity,self.intermediate_layer_idx[self.encoder], return_class_token=True)
        fused_features=[]
        _scale_mags, _fusion_mags, _mde_mags = [], [], []
        _scale_sats, _fusion_sats = [], []
        for i, x in enumerate(features):
            if i==0:
                fused_x=x[0]
            else:
                prompt_v = x[-1][0]
                mde_feat = x[0]
                scale_v = self.pretrained_prompt_depth_scale[i-1](prompt_v)
                fusion_v = self.pretrained_prompt_depth_fusion[i-1](torch.cat((mde_feat, prompt_v), dim=-1))
                if _residual_mode == 'bounded':
                    mde_mag = mde_feat.detach().abs().mean().clamp_min(1e-6)
                    if _eff_scale > 0:
                        scale_v = torch.tanh(scale_v / _eff_scale) * _eff_scale
                    else:
                        scale_v = torch.zeros_like(scale_v)
                    fusion_bound = _eff_fusion * mde_mag
                    if fusion_bound > 0:
                        fusion_v = torch.tanh(fusion_v / fusion_bound) * fusion_bound
                    else:
                        fusion_v = torch.zeros_like(fusion_v)
                    _scale_sats.append((scale_v.detach().abs() >= _eff_scale * 0.95).float().mean())
                    _fusion_sats.append((fusion_v.detach().abs() >= fusion_bound * 0.95).float().mean())
                fused_x = (scale_v + 1) * mde_feat + fusion_v
                _scale_mags.append(scale_v.detach().abs().mean())
                _fusion_mags.append(fusion_v.detach().abs().mean())
                _mde_mags.append(mde_feat.detach().abs().mean())
            if self.use_clstoken:
                fused_features.append([fused_x,x[1]])
            else:
                fused_features.append([fused_x])
        if _mde_mags:
            _scale_mag = torch.stack(_scale_mags).mean()
            _fusion_mag = torch.stack(_fusion_mags).mean()
            _mde_mag = torch.stack(_mde_mags).mean().clamp_min(1e-6)
        else:
            _scale_mag = rgb.new_tensor(0.0)
            _fusion_mag = rgb.new_tensor(0.0)
            _mde_mag = rgb.new_tensor(1.0)
        _scale_sat = torch.stack(_scale_sats).mean() if _scale_sats else rgb.new_tensor(0.0)
        _fusion_sat = torch.stack(_fusion_sats).mean() if _fusion_sats else rgb.new_tensor(0.0)
            
        
        h, w = rgb.shape[-2:]
        patch_h, patch_w = h // self.patch_size, w // self.patch_size
        disparity_ori = None
        disparity_pre= self.depth_head(fused_features, patch_h, patch_w , return_feat=False)
       
        
        self.infer_time=self.infer_time+time.time()-start_time
        p_align = None
        p_final = None
        sparse_disp = None
        sparse_mask_out = raw_sparse_mask
        align_info = {}
        frp_info = {}
        if self.use_dma:
            p_align, sparse_disp, align_info = self.metric_align(
                pred_disp=disparity_pre,
                sparse_depth=raw_sparse_depth,
                sparse_mask=raw_sparse_mask,
            )
            min_metric_disp = 1.0 / float(self._arg('max_depth', 80.0))
            if self.use_da_frp:
                p_final, frp_info = self.da_frp(
                    p_align=p_align,
                    sparse_disp=sparse_disp,
                    sparse_mask=raw_sparse_mask,
                    max_depth=float(self._arg('max_depth', 80.0)),
                )
            else:
                p_final = p_align.clamp_min(min_metric_disp)
            depth = self.disparity_to_depth(p_final)
            depth = torch.clamp(
                depth,
                min=float(self._arg('min_depth', 1e-6)),
                max=float(self._arg('max_depth', 80.0)),
            )
        elif not self.training and self.args.init_scailing:
            # Inference: least-squares alignment with sparse measurements (Sec 3.1)
            depth=self.disparity_to_depth(torch.clamp(self.init_scailing(disparity_pre,self.disparity_to_depth(prompt_depth)),min=1/self.args.max_depth))
            depth= torch.clamp(depth, min=self.args.min_depth, max=self.args.max_depth)
        else:
            # Training: global scale+shift alignment (no least-squares, saves compute)
            bias_0,scale_0=self.get_depth_bias_scale(disparity_pre)
            disparity_pre_norm=(disparity_pre-bias_0.view(-1, 1, 1, 1).detach())/(scale_0.view(-1, 1, 1, 1).detach())
            depth = self.disparity_to_depth(torch.clamp(disparity_pre_norm*scale.view(-1, 1, 1, 1)+bias.view(-1, 1, 1, 1),min=1/self.args.max_depth))
            depth= torch.clamp(depth, min=self.args.min_depth, max=self.args.max_depth)
        
       
            
    


        
        if resize_mode =='pad':
            depth = self.unpad(depth, pad)
            disparity_pre = self.unpad(disparity_pre, pad)
            if self.use_dma:
                p_align = self.unpad(p_align, pad)
                p_final = self.unpad(p_final, pad)
                sparse_disp = self.unpad(sparse_disp, pad)
                sparse_mask_out = self.unpad(sparse_mask_out, pad)
                for key in list(frp_info.keys()):
                    frp_info[key] = self.unpad(frp_info[key], pad)
        elif  resize_mode == 'resize':
            depth = self.unresize(depth, diff)
            disparity_pre = self.unresize(disparity_pre, diff)
            if self.use_dma:
                p_align = self.unresize(p_align, diff)
                p_final = self.unresize(p_final, diff)
                sparse_disp = self.unresize(sparse_disp, diff, mode='nearest')
                sparse_mask_out = self.unresize(sparse_mask_out, diff, mode='nearest')
                sparse_mask_out = (sparse_mask_out > 0.5).float()
                for key in list(frp_info.keys()):
                    mode = 'nearest' if key in ('residual', 'density', 'gamma') else 'bilinear'
                    frp_info[key] = self.unresize(frp_info[key], diff, mode=mode)
        
        output = {
            'pred': depth,
            'disparity_pre': disparity_pre,
            'disparity_ori': None,
            'p0': disparity_pre,
            'p_align': p_align,
            'p_final': p_final if self.use_dma else disparity_pre,
            'sparse_disp': sparse_disp,
            'sparse_mask': sparse_mask_out if self.use_dma else None,
            'align_a': align_info.get('a', None),
            'align_b': align_info.get('b', None),
            'align_fit_ok': align_info.get('fit_ok', None),
            'anchor_count': align_info.get('anchor_count', None),
            'anchor_residual_before': align_info.get('anchor_residual_before', None),
            'anchor_residual_after': align_info.get('anchor_residual_after', None),
            'frp_residual': frp_info.get('residual', None),
            'frp_density': frp_info.get('density', None),
            'frp_gamma': frp_info.get('gamma', None),
            'frp_delta': frp_info.get('delta', None),
            'prompt_depth_features': None,
            'guidance': None,
            'confidence': None,
            # Fields expected by train.py
            'prompt_delta_reg': _scale_mag * _mde_mag,
            'fusion_delta_reg': _fusion_mag,
            'prompt_warmup_factor': rgb.new_tensor(_warmup_factor),
            'runtime_prompt_scale_limit': rgb.new_tensor(_eff_scale),
            'runtime_prompt_fusion_scale': rgb.new_tensor(_eff_fusion),
            'fusion_delta_ratio': _fusion_mag / _mde_mag,
            'prompt_scale_saturation': _scale_sat,
            'prompt_fusion_saturation': _fusion_sat,
        }
        
        return output
    
    
    def _concat(self, fd, fe, dim=1):
        _, _, Hd, Wd = fd.shape
        _, _, He, We = fe.shape

        if Hd > He:
            h = Hd - He
            fd = fd[:, :, :-h, :]

        if Wd > We:
            w = Wd - We
            fd = fd[:, :, :, :-w]

        f = torch.cat((fd, fe), dim=dim)

        return f
    
        
    def init_scailing(self, pred, sparse, align_points_num=1e10):
        depth=pred.clone().detach()
        for i in range(pred.shape[0]):
                target = sparse[i]
                idx_nnz = torch.nonzero(target.view(-1) >0.00001, as_tuple=False)
                 # Randomly sample up to 100 points
                num_points = idx_nnz.shape[0]
                if num_points > align_points_num:
                    # Sample indices
                    perm = torch.randperm(num_points, device=idx_nnz.device)
                    selected_indices = perm[:align_points_num]
                    idx_nnz = idx_nnz[selected_indices]
                B = target.view(-1)[idx_nnz]
                A = depth[i].view(-1)[idx_nnz]
                A =A+ torch.rand(*A.shape, device=A.device) * 1e-10
                num_dep = A.shape[0]
                A = torch.cat((A,torch.ones(num_dep,1).to(A)),dim=1)
                X = torch.pinverse(A) @ B
                X = X.to(pred)
                depth[i]  = pred[i] * X[0] + X[1]
        
        return depth
    
  

    

    def disparity_to_depth(self, disparity):
        disparity=torch.clamp(disparity, min=0)
        eps = 1e-8
        return torch.where(disparity > 0, 1.0 / (disparity + eps), torch.zeros_like(disparity))

    


    def print_variable_path(self, var, prefix=''):
        """
        Print trainable and non-trainable params that a variable flows through.

        :param var: variable to inspect
        :param prefix: indentation prefix
        """
        if hasattr(var, 'grad_fn'):
            print(f"{prefix}Variable: {var.grad_fn}")
            if hasattr(var.grad_fn, 'next_functions'):
                for next_fn in var.grad_fn.next_functions:
                    if next_fn[0] is not None:
                        self.print_variable_path(next_fn[0], prefix + '  ')
        
        for name, param in self.named_parameters():
            if param.is_leaf and param.grad_fn is var.grad_fn:
                print(f"{prefix}Trainable Parameter: {name}")
        
        for name, buf in self.named_buffers():
            if buf.is_leaf and buf.grad_fn is var.grad_fn:
                print(f"{prefix}Non-trainable Buffer: {name}")


    @torch.no_grad()
    def predict(self,
                image: torch.Tensor,
                prompt_depth: torch.Tensor):
        return self.forward(image, prompt_depth)

    def normalize(self,
                  prompt_depth: torch.Tensor):
        B, C, H, W = prompt_depth.shape
        min_val = torch.quantile(
            prompt_depth.reshape(B, -1), 0., dim=1, keepdim=True)[:, :, None, None]
        max_val = torch.quantile(
            prompt_depth.reshape(B, -1), 1., dim=1, keepdim=True)[:, :, None, None]
        prompt_depth = (prompt_depth - min_val) / (max_val - min_val+1e-8)
        return prompt_depth, min_val, max_val

    def denormalize(self,
                    depth: torch.Tensor,
                    min_val: torch.Tensor,
                    max_val: torch.Tensor):
        return depth * (max_val - min_val+1e-8) + min_val
    
    def pad_to_multiple(self, x, multiple_of=14, mode='constant'):
        _, _, h, w = x.shape  # (B, C, H, W)
        pad_h = (multiple_of - h % multiple_of) % multiple_of
        pad_w = (multiple_of - w % multiple_of) % multiple_of
        
        # Pad to multiple
        padded_x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode)
        
        return padded_x, (pad_h, pad_w)

    def unpad(self, x, pad):
        pad_h, pad_w = pad
        if pad_h == 0 and pad_w == 0:
            return x
        return x[..., :x.size(-2)-pad_h, :x.size(-1)-pad_w]
    
    def resize_to_multiple(self, x, multiple_of=14,mode='bilinear',resize_lower_size=518):
        B, _, h, w = x.shape  # (B, C, H, W)
        scale = max(resize_lower_size / h,resize_lower_size / w)
        # Compute target size
        new_h = int(((h*scale + multiple_of - 1) // multiple_of) * multiple_of)
        new_w = int(((w*scale + multiple_of - 1) // multiple_of) * multiple_of)
        
        # Return early if size unchanged
        if new_h == h and new_w == w:
            return x, (0, 0)
        if B == 1:
            # Resize
            if mode in ['linear', 'bilinear', 'bicubic', 'trilinear']:
                resized_x = F.interpolate(x, size=(new_h, new_w), mode=mode, align_corners=True)
            else:
                resized_x = F.interpolate(x, size=(new_h, new_w), mode=mode)
        else:
            results = []
            for b in range(B):
                single_x = x[b:b+1]
                # Resize
                if mode in ['linear', 'bilinear', 'bicubic', 'trilinear']:
                    single_resized_x = F.interpolate(single_x, size=(new_h, new_w), mode=mode, align_corners=True)
                else:
                    single_resized_x = F.interpolate(single_x, size=(new_h, new_w), mode=mode)
                results.append(single_resized_x)
            resized_x=torch.cat(results, dim=0)
            
        return resized_x, (new_h - h, new_w - w)

    def unresize(self, x, size_diff, mode='bilinear'):
        h_diff, w_diff = size_diff
        if h_diff == 0 and w_diff == 0:
            return x
        
        _, _, h, w = x.shape
        if mode in ['linear', 'bilinear', 'bicubic', 'trilinear']:
            return F.interpolate(x, size=(h - h_diff, w - w_diff), mode=mode, align_corners=True)
        return F.interpolate(x, size=(h - h_diff, w - w_diff), mode=mode)

    def get_depth_bias_scale(self, prompt_depth):
        # prompt_depth shape: B x H x W
        B, C, H, W = prompt_depth.shape
        
        # Mask non-zero elements
        mask = prompt_depth != 0
        
        # Initialize min/max
        means = torch.zeros(B, device=prompt_depth.device, dtype=prompt_depth.dtype)
        stds = torch.zeros(B, device=prompt_depth.device, dtype=prompt_depth.dtype)
        
        for b in range(B):
            # Collect non-zero elements
            nonzero_elements = prompt_depth[b][mask[b]]
            
            if nonzero_elements.numel() > 0:
                # Compute mean and std
                mean = nonzero_elements.mean()
                if nonzero_elements.numel() > 1:
                    std = nonzero_elements.std()
                    if torch.isnan(std) or std==0:
                        print(f"Warning: Std is NaN for sample {b}")
                        std = 1.0
                else:
                    std = 1.0  # fallback for single element
                
                # Store stats
                means[b] = mean
                stds[b] = std
                
            else:
                # No valid elements; use defaults
                means[b] = 0
                stds[b] = 1
        
        return means, stds
