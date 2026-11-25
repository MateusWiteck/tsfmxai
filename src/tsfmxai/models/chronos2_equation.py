"""Chronos-2 wrapper with per-channel skeleton and innovation-scale heads."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

class Chronos2EquationModel(nn.Module):
    """Add equation/noise heads using Chronos-2 context patch states."""
    def __init__(self, chronos_model: nn.Module, *, skeleton_dimension: int, freeze_forecaster: bool = False):
        super().__init__()
        if skeleton_dimension < 1: raise ValueError('skeleton_dimension must be positive')
        self.chronos=chronos_model
        dimension=int(chronos_model.model_dim)
        self.skeleton_head=nn.Sequential(nn.LayerNorm(dimension),nn.Linear(dimension,skeleton_dimension))
        self.noise_head=nn.Sequential(nn.LayerNorm(dimension),nn.Linear(dimension,1))
        # Attention pooling over context tokens; a zero query starts as the mean.
        self.pool_query=nn.Parameter(torch.zeros(dimension))
        if freeze_forecaster:
            for parameter in self.chronos.parameters(): parameter.requires_grad_(False)

    def forward(self,batch):
        required={'context','future_target','group_ids','num_output_patches'}
        missing=required-set(batch)
        if missing: raise ValueError(f'missing Chronos fields: {sorted(missing)}')
        target=batch['future_target']
        covariates=batch.get('future_covariates')
        if covariates is None: covariates=torch.full_like(target,float('nan'))
        if covariates.shape!=target.shape: raise ValueError('covariate/target shape mismatch')
        encoder = getattr(self.chronos, 'encoder', None)
        chronos_config = getattr(self.chronos, 'chronos_config', None)
        if encoder is None or chronos_config is None:
            raise TypeError('chronos_model must expose the pinned Chronos2Model encoder/config')
        hidden_states = []

        def capture_encoder_output(_module, _inputs, output):
            hidden = getattr(output, 'last_hidden_state', None)
            if hidden is None:
                hidden = output[0]
            hidden_states.append(hidden)

        handle = encoder.register_forward_hook(capture_encoder_output)
        try:
            forecast=self.chronos(context=batch['context'],group_ids=batch['group_ids'],
                future_covariates=covariates,num_output_patches=int(batch['num_output_patches']),
                future_target=target,future_target_mask=batch.get('future_target_mask'))
        finally:
            handle.remove()
        if len(hidden_states) != 1:
            raise RuntimeError(f'expected one Chronos encoder pass, observed {len(hidden_states)}')
        hidden = hidden_states[0]
        num_future_patches = int(batch['num_output_patches'])
        num_reg_tokens = int(bool(chronos_config.use_reg_token))
        n_context = hidden.shape[1] - num_future_patches - num_reg_tokens
        if n_context < 1:
            raise RuntimeError('Chronos encoder output has no context patches')
        tokens=hidden[:,:n_context]
        weights=torch.softmax(tokens@self.pool_query/tokens.shape[-1]**.5,dim=1)
        features=(weights.unsqueeze(-1)*tokens).sum(dim=1)
        log_std=self.noise_head(features).squeeze(-1)
        return {'forecast_loss':forecast.loss,'quantile_preds':forecast.quantile_preds,
            'channel_features':features,'pooling_weights':weights,
            'skeleton_embedding':self.skeleton_head(features),
            'predicted_log_noise_std':log_std,
            # Readable output: the standardized prediction times the context scale.
            'predicted_noise_std':log_std.exp()*context_scale(batch['context'])}


def context_scale(context, floor=1e-5):
    """Population std of the observed context per row, as Chronos-2 normalizes it."""
    observed=torch.isfinite(context)
    count=observed.sum(dim=-1).clamp_min(1)
    values=torch.where(observed,context,torch.zeros_like(context))
    mean=values.sum(dim=-1)/count
    variance=(torch.where(observed,context-mean.unsqueeze(-1),torch.zeros_like(context))**2).sum(dim=-1)/count
    scale=variance.sqrt()
    return torch.where(scale==0,torch.full_like(scale,floor),scale)

# Skeleton-loss weight schedules, as fractions tau of the run (updates in the
# controlled study, active clock in the time study). "balanced" starts the
# skeleton term at the order of the forecast loss: 7.2 (forecast loss in the
# stable part of earlier head runs) / (2/96) (skeleton MSE of unit vectors with
# cosine 0) = 345.6, holds it to tau = 0.15, decays it with a cosine to a tenth
# by tau = 0.5, and keeps that tenth. See docs/research/equation_head_loss_proposal.md.
SKELETON_WEIGHT_SCHEDULES = {
    "balanced": {"start": 345.6, "end": 34.56, "hold": 0.15, "ramp_end": 0.5},
}


def skeleton_weight(tau, schedule):
    """Weight of the skeleton term at run fraction ``tau`` for a named schedule."""
    import math
    if schedule not in SKELETON_WEIGHT_SCHEDULES:
        raise ValueError(f"Unknown skeleton weight schedule {schedule!r}")
    s = SKELETON_WEIGHT_SCHEDULES[schedule]
    tau = min(max(float(tau), 0.0), 1.0)
    if tau <= s["hold"]:
        return s["start"]
    if tau >= s["ramp_end"]:
        return s["end"]
    phase = (tau - s["hold"]) / (s["ramp_end"] - s["hold"])
    return s["end"] + 0.5 * (s["start"] - s["end"]) * (1 + math.cos(math.pi * phase))


def equation_training_loss(output,batch,*,embedding_weight=1.0,noise_weight=1.0,normalize_teacher=True):
    """Combine native Chronos quantile loss with skeleton-embedding and log-std losses."""
    forecast=output.get('forecast_loss'); teacher=batch.get('teacher_embedding'); noise=batch.get('noise_std')
    if forecast is None: raise ValueError('Chronos forecast_loss is required')
    if teacher is None or noise is None: raise ValueError('teacher_embedding and noise_std are required')
    if teacher.shape!=output['skeleton_embedding'].shape: raise ValueError('teacher shape mismatch')
    if noise.shape!=output['predicted_log_noise_std'].shape: raise ValueError('noise target shape mismatch')
    pred=output['skeleton_embedding']; teacher=teacher.detach()
    if normalize_teacher:
        teacher=F.normalize(teacher,dim=-1); pred=F.normalize(pred,dim=-1)
    mask=batch.get('equation_target_mask')
    if mask is None and 'equation_mask' in batch:
        mask=batch['equation_mask'].any(dim=-1)
    if mask is None: mask=torch.ones(pred.shape[0],dtype=torch.bool,device=pred.device)
    mask=mask.to(device=pred.device,dtype=torch.bool)
    if mask.shape != pred.shape[:1]: raise ValueError('equation target mask shape mismatch')
    skeleton_loss=F.mse_loss(pred[mask],teacher[mask]) if mask.any() else pred.sum()*0.
    log_std_target=torch.log(noise.clamp_min(torch.finfo(noise.dtype).eps))
    noise_mask=batch.get('noise_mask',mask)
    noise_mask=noise_mask.to(device=noise.device,dtype=torch.bool)
    if noise_mask.shape != noise.shape: raise ValueError('noise mask shape mismatch')
    noise_loss=(F.smooth_l1_loss(output['predicted_log_noise_std'][noise_mask],
                                 log_std_target[noise_mask]) if noise_mask.any()
                else output['predicted_log_noise_std'].sum()*0.)
    total=forecast+embedding_weight*skeleton_loss+noise_weight*noise_loss
    return total,{'forecast':forecast.detach(),'skeleton_embedding':skeleton_loss.detach(),
                  'innovation_log_std':noise_loss.detach()}
