"""
train_classifier_fed.py
=======================
Federated learning training script for image classification.

Uses Coverage-Guaranteed Fisher Selection (CGFS) implemented in fed.py.
Supports IID and non-IID data splits, heterogeneous model rates, and
optional SCAFFOLD, FedAdam, and FedDF knowledge distillation.

Usage
-----
python train_classifier_fed.py --control_name <split>_<model>_<rate> [OPTIONS]

Key arguments
-------------
--fisher_selection_mode   window (IID) | class (non-IID)  [auto-detected]
--fisher_warmup_ratio     fraction of rounds for warmup     [default 0.05]
--fisher_warmup_rounds    explicit round override (0=auto)   [default 0]
--fisher_ema_alpha        EMA smoothing for Fisher         [default 0.7]
--coverage_tolerance      debt threshold fraction          [default 0.5]
--coverage_decay          per-round count decay            [default 0.97]
--use_scaffold            enable SCAFFOLD correction       [default False]
--use_fedadam             enable FedAdam aggregation       [default False]
--use_kd                  enable FedDF distillation        [default False]
--prox_mu                 FedProx proximal weight          [default 0.0]
--uniform_model_rate      force all clients to one rate    [default None]
--print_masks             none | summary | full            [default none]
"""

import argparse
import copy
import os
import shutil
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn

import models
from config import cfg
from data import fetch_dataset, make_data_loader, split_dataset, SplitDataset
from fed import Federation
try:
    from kd_module import FederatedKD
    _KD_AVAILABLE = True
except ImportError:
    _KD_AVAILABLE = False
    FederatedKD = None
from metrics import Metric
from utils import (
    collate, make_optimizer, make_scheduler, process_control,
    process_dataset, resume, save, to_device,
)
from logger import Logger

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
cudnn.benchmark = True

# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description='Federated learning — CGFS')

# Pass all base cfg keys through as CLI overrides
for k in cfg:
    exec(
        f"parser.add_argument('--{k}', default=cfg['{k}'], "
        f"type=type(cfg['{k}']))"
    )

parser.add_argument('--control_name', default=None, type=str)

# ── Fisher / CGFS ──────────────────────────────────────────────────────────
parser.add_argument(
    '--use_fisher_splitting', default=True,
    type=lambda x: x.lower() == 'true',
    help='Enable CGFS channel selection (False = pure FedRolex rolling)',
)
parser.add_argument(
    '--use_true_fisher', default=True,
    type=lambda x: x.lower() == 'true',
    help='Use sampled-label Fisher (True) or empirical (False)',
)
parser.add_argument(
    '--fisher_ema_alpha', default=0.7, type=float,
    help='EMA smoothing for global Fisher accumulation  [0.7]',
)
parser.add_argument(
    '--fisher_samples', default=50, type=int,
    help='Max batches per client per round for Fisher estimation',
)
parser.add_argument(
    '--fisher_warmup_ratio', default=0.05, type=float,
    help=(
        'Fraction of total rounds spent on rolling warmup before CGFS '
        'activates  [0.05 = 5%%].  '
        'Effective warmup = max(ratio*total_rounds, coverage_floor).  '
        'Examples: 200 rounds→10, 400→20, 800→40.  '
        'Ignored if --fisher_warmup_rounds > 0.'
    ),
)
parser.add_argument(
    '--fisher_warmup_rounds', default=0, type=int,
    help=(
        'Explicit round count override for warmup  [0 = use --fisher_warmup_ratio].  '
        'If > 0, replaces the ratio calculation but coverage_floor still applies.  '
        'Use only when exact round-count reproducibility is required.'
    ),
)
parser.add_argument(
    '--fisher_selection_mode', default='window', type=str,
    choices=['window', 'class'],
    help='window = global Fisher (IID); class = blended per-class Fisher (non-IID)',
)
parser.add_argument(
    '--class_fisher_ema_alpha', default=0.85, type=float,
    help='EMA smoothing for per-class Fisher (slower than global)  [0.85]',
)
parser.add_argument(
    '--class_blend_alpha', default=0.7, type=float,
    help=(
        'Non-IID Fisher blend: weight on class Fisher; (1-α) on global Fisher.  '
        '1.0 = pure class (causes blind spots); 0.7 = recommended  [0.7]'
    ),
)
parser.add_argument(
    '--global_floor_frac', default=0.2, type=float,
    help=(
        'Non-IID Fisher floor: each channel score floored at '
        'floor_frac × mean(global_fisher) to prevent permanent starvation  [0.2]'
    ),
)
parser.add_argument(
    '--class_fisher_warmup_mult', default=1.5, type=float,
    help=(
        'Class Fisher activates this many times later than global Fisher warmup.  '
        'Per-class signal is noisier so needs more warmup rounds  [1.5]'
    ),
)
parser.add_argument(
    '--rotation_interval', default=1, type=int,
    help='Rounds before same window start can repeat for a client  [1]',
)
parser.add_argument(
    '--ewc_mu', default=0.0, type=float,
    help=(
        'Intervention A: Fisher-scaled EWC regularisation strength. '
        'loss += (ewc_mu/2)*sum(F_global[c]*||W[c]-W0[c]||^2). '
        '0.0=disabled, 0.1=gentle, 1.0=strong. '
        'Replaces prox_mu when ewc_mu>0. Theoretically grounded by FedFisher. [0.0]'
    ),
)
parser.add_argument(
    '--gap_fisher_alpha', default=0.5, type=float,
    help=(
        'Gap Fisher blend weight for non-IID channel selection. '
        'final = alpha*gap_fisher + (1-alpha)*rolling. '
        '0.0=pure rolling (FedRolex), 0.5=half gap Fisher (recommended), '
        '1.0=pure gap Fisher. Only used when fisher_selection_mode=class. [0.5]'
    ),
)
parser.add_argument(
    '--gap_alpha_ramp_rounds', default=100, type=int,
    help=(
        'Intervention C: rounds over which gap_fisher_alpha ramps from 0 '
        'to its target after Fisher warmup ends. '
        '100 means alpha reaches full strength 100 rounds after warmup. [100]'
    ),
)
parser.add_argument(
    '--diversity_penalty_weight', default=0.5, type=float,
    help=(
        'Fix 1: penalty weight for windows overlapping channels already '
        'selected by earlier clients this round.  0.5 = overlap can offset '
        'up to 50%% of Fisher score, preventing j_hat collapse.  '
        '0.0 = disabled (original behaviour)  [0.5]'
    ),
)
parser.add_argument(
    '--a4_ramp_rounds', default=20, type=int,
    help=(
        'Fix 2: A4 mandatory threshold ramps from 10%% to 50%% over this '
        'many rounds after Fisher activates.  Reduces scattered masks at '
        'the warmup-to-Fisher boundary.  [20]'
    ),
)

# ── Coverage ──────────────────────────────────────────────────────────────
parser.add_argument(
    '--coverage_tolerance', default=0.5, type=float,
    help='Fraction of expected count below which a channel is in debt  [0.5]',
)
parser.add_argument(
    '--coverage_decay', default=0.97, type=float,
    help='Geometric decay applied to channel counts each round  [0.97]',
)

# ── FedProx ───────────────────────────────────────────────────────────────
parser.add_argument(
    '--prox_mu', default=0.0, type=float,
    help='FedProx proximal regularisation weight (0 = disabled)',
)
parser.add_argument(
    '--freeze_bn_stats', default=False,
    type=lambda x: x.lower() == 'true',
    help='Do not aggregate BN running stats from clients. '
         'Use global model BN stats unchanged. '
         'Recommended True for CIFAR-10/ResNet-18, False for MNIST/conv. [False]',
)

# ── FedAdam ───────────────────────────────────────────────────────────────
parser.add_argument(
    '--use_fedadam', default=False,
    type=lambda x: x.lower() == 'true',
    help='Apply FedAdam server-side optimiser on covered positions',
)
parser.add_argument('--fedadam_eta',   default=0.01,  type=float)
parser.add_argument('--fedadam_beta1', default=0.9,   type=float)
parser.add_argument('--fedadam_beta2', default=0.99,  type=float)
parser.add_argument('--fedadam_tau',   default=1e-3,  type=float)

# ── Knowledge distillation (FedDF) ────────────────────────────────────────
parser.add_argument(
    '--use_kd', default=False,
    type=lambda x: x.lower() == 'true',
    help='Enable FedDF knowledge distillation at the server after FedAvg',
)
parser.add_argument('--kd_temperature',   default=3.0,  type=float)
parser.add_argument('--kd_alpha',         default=1.0,  type=float,
                    help='KD loss weight (1.0 = pure KD, 0.0 = pure CE)')
parser.add_argument('--kd_distill_steps', default=30,   type=int)
parser.add_argument('--kd_lr',            default=0.001, type=float)
parser.add_argument('--kd_proxy_size',    default=200,   type=int,
                    help='Samples per class in server proxy dataset [200]')
parser.add_argument('--kd_interval', default=1, type=int,
    help='Run KD every N rounds (1=every round, 5=every 5 rounds). '
         'Higher values reduce overhead. [1]')

# ── SCAFFOLD ──────────────────────────────────────────────────────────────
parser.add_argument(
    '--use_scaffold', default=False,
    type=lambda x: x.lower() == 'true',
    help='Enable SCAFFOLD control-variate gradient correction',
)
parser.add_argument(
    '--scaffold_lr_scale', default=1.0, type=float,
    help='Scale factor applied to SCAFFOLD correction term',
)

# ── Tiling ────────────────────────────────────────────────────────────────
parser.add_argument(
    '--use_tiling', default=False,
    type=lambda x: x.lower() == 'true',
    help='Enable coordinated channel tiling for explicit full coverage',
)
parser.add_argument(
    '--num_tiles', default=0, type=int,
    help='Number of tiles per layer (0 = auto from model rate)',
)
parser.add_argument(
    '--full_model_interval', default=0, type=int,
    help='Every N rounds, one client trains the full model (0 = disabled)',
)

# ── Diagnostics ───────────────────────────────────────────────────────────
parser.add_argument(
    '--analysis_mode', default='none', type=str,
    choices=['none', 'importance', 'full_comparison'],
)
parser.add_argument(
    '--uniform_model_rate', default=None, type=float,
    help='Force all clients to this model rate (e.g. 0.5)',
)
parser.add_argument(
    '--model_rate_list', default=None, type=str,
    help=(
        'Comma-separated per-client model rates for heterogeneous setting. '
        'Must have exactly num_users values. '
        'Example: "0.25,0.25,0.5,0.5,0.5,0.5,1.0,1.0,1.0,1.0". '
        'Overrides uniform_model_rate when both given.'
    ),
)
parser.add_argument(
    '--print_masks', default='none', type=str,
    choices=['none', 'summary', 'full'],
    help='Channel mask verbosity for debugging',
)
parser.add_argument(
    '--diag_interval', default=1, type=int,
    help=(
        'Write one diagnostics CSV row every N rounds (0 = disabled).  '
        'Output → output/diag/<model_tag>_cgfs_diag.csv  [default 1]'
    ),
)
parser.add_argument('--num_epochs_global', default=0, type=int,
    help='Override total global rounds. 0=use config default. Set 3200 for long runs.')
parser.add_argument('--num_epochs_local', default=0, type=int,
    help='Override local epochs per round (1=minimal drift, 5=default). 0=use config default.')
parser.add_argument('--use_rate_weighted_fedavg',
    type=lambda x: x.lower() != 'false', default=True,
    help='Weight FedAvg by n_m*rate_m — large clients dominate [default True]')
parser.add_argument('--n_parallel_clients', type=int, default=4,
    help='Client threads for parallel local training, 1=serial [default 4]')


args = vars(parser.parse_args())

# ── Merge parsed args into cfg ─────────────────────────────────────────────
for k in cfg:
    cfg[k] = args[k]

if args['control_name']:
    cfg['control'] = (
        {k: v for k, v in zip(
            cfg['control'].keys(),
            args['control_name'].split('_'),
        )}
        if args['control_name'] != 'None' else {}
    )

cfg['control_name'] = '_'.join(
    [str(cfg['control'][k]) for k in cfg['control']]
)
cfg['pivot_metric'] = 'Global-Accuracy'
cfg['pivot']        = -float('inf')
cfg['metric_name']  = {
    'train': {'Local': ['Local-Loss',  'Local-Accuracy']},
    'test':  {
        'Local':  ['Local-Loss',  'Local-Accuracy'],
        'Global': ['Global-Loss', 'Global-Accuracy'],
    },
}

# Write CGFS-specific cfg keys
_CGFS_KEYS = [
    'use_fisher_splitting', 'use_true_fisher', 'fisher_ema_alpha',
    'fisher_samples', 'fisher_warmup_ratio', 'fisher_warmup_rounds',
    'fisher_selection_mode', 'class_fisher_ema_alpha', 'rotation_interval',
    'class_blend_alpha', 'global_floor_frac', 'class_fisher_warmup_mult',
    'diversity_penalty_weight', 'a4_ramp_rounds', 'gap_fisher_alpha',
    'ewc_mu', 'gap_alpha_ramp_rounds',
    'coverage_tolerance', 'coverage_decay',
    'prox_mu', 'freeze_bn_stats',
    'use_fedadam', 'fedadam_eta', 'fedadam_beta1', 'fedadam_beta2', 'fedadam_tau',
    'use_kd', 'kd_temperature', 'kd_alpha', 'kd_distill_steps', 'kd_lr',
    'kd_proxy_size', 'kd_interval',
    'use_scaffold', 'scaffold_lr_scale',
    'use_tiling', 'num_tiles', 'full_model_interval',
    'analysis_mode', 'uniform_model_rate', 'model_rate_list', 'print_masks', 'diag_interval',
]
for key in _CGFS_KEYS:
    cfg[key] = args.get(key, cfg.get(key))


# ─────────────────────────────────────────────────────────────────────────────
# Local client training
# ─────────────────────────────────────────────────────────────────────────────

class Local:
    """
    Per-client local training.

    Supports FedProx proximal regularisation and SCAFFOLD gradient correction.
    SCAFFOLD and FedProx are mutually exclusive; SCAFFOLD takes precedence.

    Parameters
    ----------
    model_rate : float
        Fraction of the global model assigned to this client.
    data_loader : DataLoader
        Client's local training data.
    label_split : sequence
        Class labels present in this client's data.
    """

    def __init__(self, model_rate: float, data_loader, label_split):
        self.model_rate  = model_rate
        self.data_loader = data_loader
        self.label_split = label_split

    def train(
        self,
        local_parameters:  dict,
        lr:                float,
        logger,
        prox_mu_override:  float = None,   # per-client mu for heterogeneous
        compute_fisher:      bool = True,
        scaffold_correction: dict = None,
        global_fisher:       dict = None,   # Intervention A: Fisher-scaled EWC
        global_params:       dict = None,   # Intervention A: reference weights
    ):
        """
        Run local SGD, optionally computing the Fisher diagonal afterwards.

        Returns
        -------
        state_dict : dict
            Trained local model weights.
        fisher_dict : dict
            Per-layer Fisher diagonal (per-output-channel scores), or empty.
        per_class_fisher : dict
            {class_id: {layer: tensor}} true per-class Fisher; empty unless
            fisher_selection_mode == 'class'.
        data_size : int
            Number of training samples seen this round.
        local_steps : int
            Number of gradient steps taken.
        """
        metric = Metric()
        model  = eval(
            f'models.{cfg["model_name"]}(model_rate=self.model_rate)'
            f'.to(cfg["device"])'
        )
        model.load_state_dict(local_parameters)
        model.train(True)
        optimizer = make_optimizer(model, lr)

        # ── Fisher-scaled EWC setup (Intervention A) ─────────────────────
        # Replaces uniform FedProx with channel-specific Fisher-scaled penalty.
        #
        # Loss += (ewc_mu/2) * sum_layers( F_global[layer] * ||W - W0||^2 )
        #
        # Why this works for non-IID:
        #   Channels with HIGH global Fisher importance are strongly constrained
        #   -> cannot drift toward local classes during training
        #   Channels with LOW global Fisher can drift freely (less important)
        #   -> local specialisation allowed only where it does not hurt globally
        #
        # For IID: F_global is roughly uniform -> reduces to standard FedProx
        # For non-IID: F_global peaks at globally-important channels
        #              -> those channels are protected from class drift
        #
        # ewc_mu=0 disables (falls back to prox_mu if set)
        # ewc_mu=1.0 is a strong constraint, 0.1 is gentle
        ewc_mu       = cfg.get('ewc_mu', 0.0)
        use_ewc      = ewc_mu > 0 and global_fisher and global_params
        use_scaffold = cfg.get('use_scaffold', False)
        if use_scaffold:
            prox_mu = 0.0   # SCAFFOLD subsumes FedProx

        # Per-client FedProx mu — scales inversely with model rate.
        # type-a (rate=1.0): mu=base_mu/1.0 = base_mu (light constraint)
        # type-d (rate=0.125): mu=base_mu/0.125 = 8×base_mu (strong constraint)
        # Prevents small clients from drifting their k=8 channels toward
        # local classes, which would corrupt global model aggregation.
        # Works for ANY distribution automatically (rate is per-client).
        base_mu = float(cfg.get('prox_mu', 0.0))
        if prox_mu_override is not None:
            prox_mu = prox_mu_override
        elif base_mu > 0 and self.model_rate < 1.0:
            prox_mu = base_mu / max(self.model_rate, 0.0625)
        else:
            prox_mu = base_mu
        if use_scaffold:
            prox_mu = 0.0

        if prox_mu > 0 and not use_ewc:
            global_ref = [p.detach().clone() for p in model.parameters()]

        if use_ewc:
            # ── EWC reference and Fisher tensors ──────────────────────────
            # ROOT CAUSE OF PREVIOUS BUG:
            #   global_params[name].shape  = [64, 64, 3, 3]  (full model)
            #   param.shape                = [32, 32, 3, 3]  (local submodel)
            #   -> direct subtraction raises size mismatch
            #
            # FIX: use local_parameters[name] as reference — it is the slice
            # of global_params that was already distributed to this client by
            # federation.distribute(), so it matches param exactly.
            #
            # Fisher also needs slicing: global_fisher[name] has full shape.
            # We slice each dimension to match the local param shape using
            # a single utility that handles 1-D, 2-D and 4-D tensors.

            def slice_to_shape(tensor: torch.Tensor,
                               target: torch.Tensor) -> torch.Tensor:
                """Slice tensor along each dim to match target.shape."""
                t = tensor
                for dim, size in enumerate(target.shape):
                    if t.shape[dim] > size:
                        idx = [slice(None)] * t.dim()
                        idx[dim] = slice(0, size)
                        t = t[tuple(idx)]
                    elif t.shape[dim] < size:
                        # target is larger — fall back to ones (uniform weight)
                        return torch.ones_like(target)
                return t

            ewc_refs = {}
            ewc_fish = {}
            for name, param in model.named_parameters():
                if name in global_fisher and name in local_parameters:
                    # Reference: already-sliced local copy — same shape as param
                    ewc_refs[name] = (local_parameters[name]
                                      .detach().to(param.device))
                    # Fisher: slice full-model tensor down to local shape
                    gf = global_fisher[name].detach().to(param.device)
                    ewc_fish[name] = slice_to_shape(gf, param)

        scaffold_corr = scaffold_correction if scaffold_correction else {}
        named_params  = list(model.named_parameters())

        data_size   = 0
        local_steps = 0

        # ── Training loop ─────────────────────────────────────────────────
        for epoch in range(1, cfg['num_epochs']['local'] + 1):
            for i, batch in enumerate(self.data_loader):
                batch = collate(batch)
                if epoch == 1:
                    data_size += batch['img'].size(0)
                batch['label_split'] = torch.tensor(self.label_split)
                batch = to_device(batch, cfg['device'])

                optimizer.zero_grad()
                output = model(batch)
                loss   = output['loss']

                if prox_mu > 0 and not use_ewc:
                    prox = sum(
                        0.5 * prox_mu * (p - g).pow(2).sum()
                        for p, g in zip(model.parameters(), global_ref)
                    )
                    loss = loss + prox

                # ── Intervention A: Fisher-scaled EWC ─────────────────────
                if use_ewc:
                    ewc_loss = torch.tensor(0.0, device=loss.device)
                    for name, param in model.named_parameters():
                        if name in ewc_refs and param.requires_grad:
                            ref = ewc_refs[name]
                            f_w = ewc_fish[name]
                            # Safety: skip if shapes still mismatch
                            if ref.shape != param.shape:
                                continue
                            if f_w.shape != param.shape:
                                continue
                            diff     = param - ref
                            ewc_loss = ewc_loss + (f_w * diff.pow(2)).sum()
                    loss = loss + (ewc_mu * 0.5) * ewc_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                if use_scaffold and scaffold_corr:
                    for name, param in named_params:
                        if param.grad is not None and name in scaffold_corr:
                            corr = scaffold_corr[name].to(param.grad.device)
                            if corr.shape == param.grad.shape:
                                param.grad.add_(corr)

                optimizer.step()
                local_steps += 1
                evaluation = metric.evaluate(
                    cfg['metric_name']['train']['Local'], batch, output)
                logger.append(evaluation, 'train', n=batch['img'].size(0))

        # ── Fisher estimation ─────────────────────────────────────────────
        # Fix 3: Fisher is computed from PURE data gradients, not SCAFFOLD-
        # corrected gradients.  SCAFFOLD's control-variate correction modifies
        # gradient directions to reduce variance across clients.  If Fisher is
        # computed AFTER correction, it reflects the corrected signal which is
        # biased toward channels where the correction is largest — not where
        # the data signal is strongest.  This amplifies Fisher peaking and
        # causes multiple clients to collapse to the same j_hat window.
        #
        # Fix: use model.zero_grad() before each Fisher backward pass so
        # SCAFFOLD correction from the training loop does not carry over.
        # The Fisher estimation loop already calls model.zero_grad() per
        # batch, so this is correctly isolated from SCAFFOLD automatically.
        fisher_dict      = {}
        per_class_fisher = {}

        if not compute_fisher:
            return model.state_dict(), fisher_dict, per_class_fisher, data_size, local_steps

        model.eval()
        max_batches     = min(cfg.get('fisher_samples', 50), len(self.data_loader))
        use_true        = cfg.get('use_true_fisher', True)
        compute_per_cls = cfg.get('fisher_selection_mode', 'window') == 'class'

        # ── Global (mixed) Fisher ─────────────────────────────────────────
        for name, param in model.named_parameters():
            if param.requires_grad:
                fisher_dict[name] = torch.zeros_like(param.data)

        num_samples = 0
        for i, batch in enumerate(self.data_loader):
            if i >= max_batches:
                break
            model.zero_grad()
            batch = collate(batch)
            batch['label_split'] = torch.tensor(self.label_split)
            batch  = to_device(batch, cfg['device'])
            output = model(batch)
            bs     = batch['img'].size(0)

            if 'score' in output:
                log_p = torch.log_softmax(output['score'], dim=1)
                if use_true:
                    with torch.no_grad():
                        probs = torch.softmax(output['score'], dim=1)
                    try:
                        sampled = torch.multinomial(probs, 1).squeeze(-1)
                    except Exception:
                        sampled = batch['label']
                    loss = torch.nn.functional.nll_loss(log_p, sampled, reduction='sum')
                else:
                    loss = torch.nn.functional.nll_loss(
                        log_p, batch['label'], reduction='sum')
            else:
                loss = output['loss']
                if loss.dim() > 0:
                    loss = loss.sum()

            loss.backward()
            num_samples += bs
            for name, param in model.named_parameters():
                if param.grad is not None and name in fisher_dict:
                    fisher_dict[name].add_(param.grad.data.pow(2))

        if num_samples > 0:
            for name in fisher_dict:
                fisher_dict[name].div_(num_samples)
                # Reduce to per-output-channel score and broadcast back
                if fisher_dict[name].dim() > 1:
                    ch = fisher_dict[name].view(fisher_dict[name].size(0), -1).sum(1)
                    shp = [-1] + [1] * (fisher_dict[name].dim() - 1)
                    fisher_dict[name] = ch.view(shp).expand_as(
                        fisher_dict[name]).clone()
        else:
            for name in fisher_dict:
                fisher_dict[name].zero_()

        # ── True per-class Fisher (separate backward per class) ───────────
        # Reference: Kirkpatrick et al. EWC (2017).
        # Only computed when fisher_selection_mode == 'class'.
        if compute_per_cls:
            class_counts: dict = {}
            for i, batch in enumerate(self.data_loader):
                if i >= max_batches:
                    break
                batch  = collate(batch)
                batch  = to_device(batch, cfg['device'])
                labels = batch['label']
                imgs   = batch['img']

                for cls_id in labels.unique().tolist():
                    cls_id = int(cls_id)
                    mask   = (labels == cls_id)
                    if mask.sum() == 0:
                        continue

                    cls_batch = {
                        'img':         imgs[mask],
                        'label':       labels[mask],
                        'label_split': torch.tensor(self.label_split),
                    }
                    model.zero_grad()
                    try:
                        cls_out = model(cls_batch)
                    except Exception:
                        continue

                    if 'score' in cls_out:
                        lp   = torch.log_softmax(cls_out['score'], dim=1)
                        loss = torch.nn.functional.nll_loss(
                            lp, labels[mask], reduction='sum')
                    else:
                        loss = cls_out['loss']
                        if loss.dim() > 0:
                            loss = loss.sum()

                    loss.backward()
                    n_cls = mask.sum().item()

                    per_class_fisher.setdefault(cls_id, {})
                    class_counts[cls_id] = class_counts.get(cls_id, 0) + n_cls

                    for name, param in model.named_parameters():
                        if param.grad is not None:
                            per_class_fisher[cls_id].setdefault(
                                name, torch.zeros_like(param.data))
                            per_class_fisher[cls_id][name].add_(
                                param.grad.data.pow(2))

            # Normalise and reduce to per-channel scores
            for cls_id in per_class_fisher:
                n = max(1, class_counts.get(cls_id, 1))
                for name in per_class_fisher[cls_id]:
                    per_class_fisher[cls_id][name].div_(n)
                    f = per_class_fisher[cls_id][name]
                    if f.dim() > 1:
                        ch  = f.view(f.size(0), -1).sum(1)
                        shp = [-1] + [1] * (f.dim() - 1)
                        per_class_fisher[cls_id][name] = ch.view(shp).expand_as(
                            f).clone()

        return model.state_dict(), fisher_dict, per_class_fisher, data_size, local_steps


# ─────────────────────────────────────────────────────────────────────────────
# Mask / diagnostic logging
# ─────────────────────────────────────────────────────────────────────────────

def log_masks(user_idx, param_idx, federation: Federation, epoch: int,
              label_split=None):
    """
    Print per-client submodel channel masks with coverage and Fisher diagnostics.

    --print_masks none    → silent
    --print_masks summary → one line per client
    --print_masks full    → per-layer detail + submodel structure
    """
    mode = cfg.get('print_masks', 'none')
    if mode == 'none':
        return

    # ── Method label ──────────────────────────────────────────────────────
    activated = federation.fisher_metrics.get('fisher_activated', False)
    if activated:
        sel_mode = federation.fisher_selection_mode
        method   = (f'CGFS Class-Conditioned'
                    if sel_mode == 'class'
                    else 'CGFS Global Fisher')
    elif federation.fisher_metrics.get('use_fisher', True):
        method = (f'FedRolex rolling  '
                  f'(warmup {federation.current_round}/'
                  f'{federation.fisher_warmup_rounds})')
    else:
        method = 'FedRolex rolling'

    cov_stats   = federation.get_coverage_stats()
    avg_entropy = float(np.mean(list(cov_stats.values()))) if cov_stats else 1.0

    # ── Fisher variance diagnostic ────────────────────────────────────────
    fisher_diag = ''
    if activated:
        variances = []
        for k, f in federation.global_fisher.items():
            if f.dim() > 1 and f.abs().sum() > 1e-8:
                ch = f.view(f.size(0), -1).sum(1).float()
                variances.append(ch.var().item())
        if variances:
            avg_var     = float(np.mean(variances))
            fisher_diag = (f'  Fisher ch-var={avg_var:.6f}'
                           f'  [>0=differentiated, ~0=flat]')

    W = 110
    print(f'\n{"="*W}')
    print(f'  [Round {federation.current_round:4d}]  Epoch {epoch}'
          f'  |  Method: {method}')
    print(f'  Coverage entropy (layer avg): {avg_entropy:.3f}'
          f'  [1.0=uniform, 0.0=collapsed]{fisher_diag}')
    print(f'{"-"*W}')

    if mode == 'summary':
        print(f'  {"CLIENT":>6}  {"rate":>5}  {"channels":>12}  '
              f'{"dominant classes":>38}  {"Fisher cov":>10}')
        print(f'  {"-"*88}')

        for m, uid in enumerate(user_idx):
            rate       = federation.model_rate[uid]
            tot_sel    = 0
            tot_full   = 0
            fish_fracs = []

            for k, idx_val in param_idx[m].items():
                if k not in federation.global_parameters:
                    continue
                v = federation.global_parameters[k]
                if 'weight' not in k or v.dim() <= 1:
                    continue
                out_idx   = idx_val[0] if isinstance(idx_val, tuple) else idx_val
                C         = v.size(0)
                tot_sel  += len(out_idx)
                tot_full += C

                gf = federation.global_fisher[k]
                if gf.abs().sum() > 1e-8:
                    ch    = gf.view(C, -1).sum(1)
                    ch_n  = ch / (ch.sum() + 1e-8)
                    fish_fracs.append(ch_n[out_idx.cpu()].sum().item())

            pct      = 100.0 * tot_sel / max(tot_full, 1)
            avg_fc   = float(np.mean(fish_fracs)) if fish_fracs else 0.5
            fc_str   = f'{avg_fc*100:.0f}%'

            class_str = 'N/A'
            if label_split is not None and uid < len(label_split):
                cl   = label_split[uid]
                cl   = cl.tolist() if hasattr(cl, 'tolist') else cl
                lcnt : dict = {}
                for lb in cl:
                    lcnt[lb] = lcnt.get(lb, 0) + 1
                tot_lbl  = sum(lcnt.values()) + 1e-8
                srt      = sorted(lcnt.items(), key=lambda x: -x[1])
                class_str = ' '.join(
                    f'c{c}:{cnt/tot_lbl*100:.0f}%' for c, cnt in srt[:5])

            print(f'  {uid:>6}  {rate:>5.3f}  '
                  f'{tot_sel:>5}/{tot_full:<5} ({pct:>4.1f}%)  '
                  f'{class_str:<38}  {fc_str:>10}')

    else:   # full
        # Column header
        print(f'  {"Parameter":<52} {"full_ch":>7}  {"k":>5}  {"j_hat":>5}  '
              f'{"window":>12}  {"shape":>14}  Binary Mask  [cov]')
        print(f'  {"-"*120}')

        # Collect per-client shapes for the structure table (printed once).
        all_client_shapes: list = []

        for m, uid in enumerate(user_idx):
            rate = federation.model_rate[uid]

            # ── Client header with class distribution ─────────────────────
            class_str = ''
            if label_split is not None and uid < len(label_split):
                cl = label_split[uid]
                cl = cl.tolist() if hasattr(cl, 'tolist') else cl
                lcnt: dict = {}
                for lb in cl:
                    lcnt[lb] = lcnt.get(lb, 0) + 1
                tot_lbl   = sum(lcnt.values()) + 1e-8
                srt       = sorted(lcnt.items(), key=lambda x: -x[1])
                class_str = '  Classes: [' + ', '.join(
                    f'c{c}:{cnt/tot_lbl*100:.0f}%' for c, cnt in srt) + ']'

            print(f'\n  CLIENT {uid}  (local rank {m},  '
                  f'model_rate={rate:.3f},  {rate*100:.0f}% of global channels)'
                  f'{class_str}')
            print(f'  {"-"*116}')

            submodel_shapes: dict = {}

            for k, idx_val in param_idx[m].items():
                if k not in federation.global_parameters:
                    continue
                v = federation.global_parameters[k]
                if 'weight' not in k or v.dim() <= 1:
                    continue

                out_idx = idx_val[0] if isinstance(idx_val, tuple) else idx_val
                in_idx  = idx_val[1] if isinstance(idx_val, tuple) else None
                C       = v.size(0)
                k_sel   = len(out_idx)
                idxlist = sorted(out_idx.cpu().tolist())

                g_shape = tuple(v.shape)
                l_shape = ((k_sel, len(in_idx)) + g_shape[2:]
                           if in_idx is not None
                           else (k_sel,) + g_shape[1:])
                submodel_shapes[k] = (g_shape, l_shape)

                # ── Contiguity check (circular) ───────────────────────────
                idx_set   = set(idxlist)
                contig    = False
                j_hat_act = idxlist[0] if idxlist else 0
                for s in idxlist:
                    if {(s + i) % C for i in range(k_sel)} == idx_set:
                        j_hat_act = s
                        contig    = True
                        break
                end_ch    = (j_hat_act + k_sel - 1) % C if idxlist else 0
                win_str   = (f'{j_hat_act}->{end_ch}'
                             if contig else f'{idxlist[0]}..{idxlist[-1]}')
                # Exact labels from the reference output
                shape_str = 'CONTIGUOUS OK' if contig else 'SCATTERED  XX'

                # ── Full binary mask, one char per channel, inline ────────
                bits = ['0'] * C
                for i in idxlist:
                    bits[i] = '1'
                bit_str = ''.join(bits)

                cov_e = (f'cov={cov_stats[k]:.2f}'
                         if k in cov_stats else '')

                # One line per layer — matches reference format exactly
                print(f'  {k:<52} {C:>7}  {k_sel:>5}  {j_hat_act:>5}  '
                      f'{win_str:>12}  {shape_str}  {bit_str}  {cov_e}')

            all_client_shapes.append((uid, rate, submodel_shapes))
            print('')

        # ── Submodel structure table — printed ONCE per unique rate ───────
        import math
        printed_rates: set = set()
        for uid, rate, submodel_shapes in all_client_shapes:
            if not submodel_shapes or rate in printed_rates:
                continue
            printed_rates.add(rate)

            print(f'\n  {"-- Submodel Structure":-<80}')
            print(f'  {"Layer":<52}  {"Global shape":>20}  {"Local shape":>20}  '
                  f'{"Compression":>12}')
            print(f'  {"-"*108}')
            tot_g = tot_l = 0
            for lk, (gs, ls) in submodel_shapes.items():
                gp     = math.prod(gs)
                lp     = math.prod(ls)
                tot_g += gp
                tot_l += lp
                print(f'  {lk:<52}  {str(gs):>20}  {str(ls):>20}  '
                      f'{lp / gp * 100:>11.1f}%')
            print(f'  {"-"*108}')
            comp = f'{tot_l / max(tot_g, 1) * 100:.1f}%'
            print(f'  {"TOTAL":<52}  {tot_g:>20,}  {tot_l:>20,}  {comp:>12}')

        # ── Fisher coverage — one line per client (only when Fisher active) ─
        fisher_active = any(
            federation.global_fisher[lk].abs().sum() > 1e-8
            for _, _, shapes in all_client_shapes
            for lk in shapes
            if lk in federation.global_fisher
        )
        if fisher_active:
            print(f'\n  {"-- Fisher channel coverage":─<80}')
            for uid, rate, submodel_shapes in all_client_shapes:
                m_idx     = user_idx.index(uid)
                frac_list = []
                for lk, (gs, _) in submodel_shapes.items():
                    if lk not in federation.global_fisher:
                        continue
                    gf = federation.global_fisher[lk]
                    if gf.abs().sum() < 1e-8:
                        continue
                    iv = param_idx[m_idx].get(lk)
                    if iv is None:
                        continue
                    oi   = iv[0] if isinstance(iv, tuple) else iv
                    C2   = gs[0]
                    ch   = gf.view(C2, -1).sum(1)
                    ch_n = ch / (ch.sum() + 1e-8)
                    frac_list.append(ch_n[oi.cpu()].sum().item())
                if frac_list:
                    avg_fc = float(np.mean(frac_list))
                    sym    = ('OK' if avg_fc >= 0.55
                              else '~' if avg_fc >= 0.45 else 'XX')
                    print(f'  client {uid:>4}  rate={rate:.3f}  '
                          f'Fisher mass in window: {avg_fc * 100:.1f}%  {sym}')

    print(f'\n{"="*W}\n')

# ─────────────────────────────────────────────────────────────────────────────
# make_local: distribute submodels to clients
# ─────────────────────────────────────────────────────────────────────────────

def make_local(dataset, data_split, label_split,
               federation: Federation, global_parameters):
    num_users        = cfg['num_users']
    frac             = float(cfg['control']['frac'])
    num_active       = int(np.ceil(frac * num_users))
    perm             = torch.randperm(num_users)[:num_active]
    user_idx         = torch.arange(num_users)[perm].tolist()

    # ── Optional full-model client (cross-tile coverage) ──────────────────
    full_interval  = cfg.get('full_model_interval', 0)
    saved_rate     = None
    full_m         = -1
    if (full_interval > 0
            and (federation.current_round + 1) % full_interval == 0
            and user_idx):
        full_m     = 0
        saved_rate = federation.model_rate[user_idx[full_m]]
        federation.model_rate[user_idx[full_m]] = cfg['global_model_rate']
        print(f'  [FULL-MODEL] Round {federation.current_round}: '
              f'client {user_idx[full_m]} trains full model (rate=1.0)')

    local_parameters, param_idx, scaffold_corrections = federation.distribute(
        user_idx, global_parameters)

    local = []
    for m, uid in enumerate(user_idx):
        rate_m   = federation.model_rate[uid]
        loader_m = make_data_loader(
            {'train': SplitDataset(dataset, data_split[uid])})['train']
        local.append(Local(rate_m, loader_m, label_split[uid]))

    # Restore rate after Local objects have been built with the correct rate
    if saved_rate is not None:
        federation.model_rate[user_idx[full_m]] = saved_rate

    return local, local_parameters, user_idx, param_idx, scaffold_corrections


# ─────────────────────────────────────────────────────────────────────────────
# Global model stats (BN running stats update)
# ─────────────────────────────────────────────────────────────────────────────

def stats(dataset, model):
    with torch.no_grad():
        test_model = eval(
            f'models.{cfg["model_name"]}'
            f'(model_rate=cfg["global_model_rate"], track=True)'
            f'.to(cfg["device"])'
        )
        test_model.load_state_dict(model.state_dict(), strict=False)
        loader = make_data_loader({'train': dataset})['train']
        test_model.train(True)
        for batch in loader:
            batch = collate(batch)
            batch = to_device(batch, cfg['device'])
            test_model(batch)
    return test_model


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def test(dataset, data_split, label_split, model, logger, epoch: int):
    with torch.no_grad():
        metric = Metric()
        model.train(False)

        # Per-client local test
        for m in range(len(data_split)):
            loader = make_data_loader(
                {'test': SplitDataset(dataset, data_split[m])})['test']
            for batch in loader:
                batch                = collate(batch)
                n                    = batch['img'].size(0)
                batch['label_split'] = torch.tensor(label_split[m])
                batch                = to_device(batch, cfg['device'])
                output               = model(batch)
                output['loss']       = (output['loss'].mean()
                                        if cfg['world_size'] > 1
                                        else output['loss'])
                evaluation = metric.evaluate(
                    cfg['metric_name']['test']['Local'], batch, output)
                logger.append(evaluation, 'test', n)

        # Global test
        loader = make_data_loader({'test': dataset})['test']
        for batch in loader:
            batch          = collate(batch)
            n              = batch['img'].size(0)
            batch          = to_device(batch, cfg['device'])
            output         = model(batch)
            output['loss'] = (output['loss'].mean()
                              if cfg['world_size'] > 1
                              else output['loss'])
            evaluation = metric.evaluate(
                cfg['metric_name']['test']['Global'], batch, output)
            logger.append(evaluation, 'test', n)

        info = {'info': [
            f'Model: {cfg["model_tag"]}',
            f'Test Epoch: {epoch}({100.:.0f}%)',
        ]}
        logger.append(info, 'test', mean=False)
        logger.write('test',
                     cfg['metric_name']['test']['Local']
                     + cfg['metric_name']['test']['Global'])


# ─────────────────────────────────────────────────────────────────────────────
# Training round
# ─────────────────────────────────────────────────────────────────────────────

def train(dataset, data_split, label_split, federation: Federation,
          global_model, optimizer, logger, epoch: int,
          diagnostics=None, kd_runner=None):

    global_model.load_state_dict(federation.global_parameters)
    global_model.train(True)

    (local, local_parameters, user_idx,
     param_idx, scaffold_corrections) = make_local(
        dataset, data_split, label_split, federation,
        global_model.state_dict(),
    )

    num_active = len(local)
    lr         = optimizer.param_groups[0]['lr']

    # Per-client result buffers
    processed_params  = [None] * num_active
    params_before     = [None] * num_active
    fisher_scores     = [None] * num_active
    per_cls_fisher    = [{}]   * num_active
    data_sizes        = [None] * num_active
    steps_list        = [0]    * num_active

    log_masks(user_idx, param_idx, federation, epoch, label_split=label_split)

    use_scaffold = cfg.get('use_scaffold', False)
    extras       = []
    if use_scaffold:
        extras.append('SCAFFOLD')
    if cfg.get('use_tiling', False):
        extras.append('Tiling')

    print(f'\n[Epoch {epoch} | Round {federation.current_round}]  '
          f'lr={lr:.5f}  active={num_active}'
          + (f'  [{"+".join(extras)}]' if extras else ''))
    print(f'  {"#":>4}  {"uid":>5}  {"rate":>6}  {"samples":>8}  {"time":>8}')
    print(f'  {"-"*42}')

    # ── Parallel client training ──────────────────────────────────────────────
    # Each client trains independently — no shared mutable state during training.
    # ThreadPoolExecutor: GIL released during PyTorch GPU ops → true parallelism.
    # Safe on single GPU: CUDA stream serialisation handled internally by PyTorch.
    # n_parallel_clients=1 → serial fallback (original behaviour, for debugging).
    # n_parallel_clients=4 → 4 clients train simultaneously (recommended).
    # Automatically safe for ANY client distribution (a1-b1-c3-d3-e2 etc.)
    # because each thread accesses only its own local_parameters[m].
    import concurrent.futures as _cf
    n_workers = int(cfg.get('n_parallel_clients', min(num_active, 4)))

    gf_snapshot  = dict(federation.global_fisher)       # snapshot before training
    gp_snapshot  = dict(federation.global_parameters)   # snapshot before training

    # ── Per-client CUDA streams for true GPU parallelism ─────────────────────
    # PyTorch default stream serialises all GPU kernels even across threads.
    # Creating one stream per client lets the L40 execute multiple small
    # submodels concurrently — especially effective for type-c/d/e which
    # leave most GPU cores idle when run alone.
    #
    # stream synchronisation:
    #   torch.cuda.current_stream().synchronize() at end of each client
    #   ensures all GPU work is complete before result is returned.
    use_cuda   = cfg.get('device', 'cpu') != 'cpu'
    if use_cuda:
        client_streams = [torch.cuda.Stream() for _ in range(num_active)]
    else:
        client_streams = [None] * num_active

    def _train_client(m):
        t0     = time.time()
        stream = client_streams[m]

        # Clone parameters on current default stream first (thread-safe)
        pb = {k: v.clone() for k, v in local_parameters[m].items()}

        # Switch to this client's dedicated CUDA stream
        ctx_mgr = (torch.cuda.stream(stream)
                   if stream is not None
                   else __import__('contextlib').nullcontext())

        with ctx_mgr:
            result = local[m].train(
                local_parameters[m], lr, logger,
                compute_fisher=cfg.get('use_fisher_splitting', True),
                scaffold_correction=scaffold_corrections[m],
                global_fisher=gf_snapshot,
                global_params=gp_snapshot,
            )
            # Synchronise this stream before returning results
            if stream is not None:
                stream.synchronize()

        rate    = federation.model_rate[user_idx[m]]
        elapsed = time.time() - t0
        return m, pb, result, rate, elapsed

    t_round = time.time()
    if n_workers <= 1:
        for m in range(num_active):
            m_, pb, res, rate, elapsed = _train_client(m)
            params_before[m_] = pb
            (processed_params[m_], fisher_scores[m_],
             per_cls_fisher[m_], data_sizes[m_], steps_list[m_]) = res
            print(f'  {m_+1:>4}  {user_idx[m_]:>5}  {rate:>6.3f}  '
                  f'{data_sizes[m_]:>8}  {elapsed:>7.1f}s')
    else:
        with _cf.ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = {pool.submit(_train_client, m): m for m in range(num_active)}
            done = []
            for fut in _cf.as_completed(futs):
                m_, pb, res, rate, elapsed = fut.result()
                params_before[m_] = pb
                (processed_params[m_], fisher_scores[m_],
                 per_cls_fisher[m_], data_sizes[m_], steps_list[m_]) = res
                done.append((m_, rate, elapsed))
            for m_, rate, elapsed in sorted(done):
                print(f'  {m_+1:>4}  {user_idx[m_]:>5}  {rate:>6.3f}  '
                      f'{data_sizes[m_]:>8}  {elapsed:>7.1f}s')

    print(f'  {"-"*42}')
    print(f'  Round total: {time.time()-t_round:.1f}s\n')

    # ── Diagnostics: snapshot before aggregation ───────────────────────────
    if diagnostics is not None:
        diagnostics.snapshot_pre_combine(
            params_before, processed_params,
            param_idx, federation.global_parameters)

    # ── Aggregate ──────────────────────────────────────────────────────────
    # FedFisher-style: combine() uses raw per-client Fisher BEFORE EMA update
    # Order matters: fisher_scores passed directly so per-client F_i[c] is
    # used, not the EMA-smoothed global_fisher which would cancel in ratio.
    federation.combine(
        processed_params, param_idx, user_idx, data_sizes,
        fisher_scores=fisher_scores)
    # EMA update AFTER aggregation — global_fisher used for channel selection
    federation.update_fisher_scores(
        user_idx, fisher_scores, param_idx, data_sizes)
    federation.update_class_fisher_scores(
        user_idx, fisher_scores, param_idx, data_sizes, label_split,
        per_class_fisher=per_cls_fisher)
    federation.update_client_data_sizes(user_idx, data_sizes)

    # ── Diagnostics: snapshot after aggregation, then log ─────────────────
    if diagnostics is not None:
        diagnostics.snapshot_post_combine(federation.global_parameters)
        diagnostics.log(
            federation=federation,
            epoch=epoch,
            user_idx=user_idx,
            label_split=label_split,
            data_sizes=data_sizes,
            round_selections=federation.last_round_selections,
        )

    # ── SCAFFOLD control-variate update ───────────────────────────────────
    if use_scaffold:
        federation.update_scaffold(
            user_idx, param_idx,
            params_before, processed_params,
            lr, steps_list,
        )
        c_norm = sum(v.norm().item()
                     for v in federation.scaffold_c.values())
        print(f'  [SCAFFOLD] c_norm={c_norm:.4f}')

    # ── FedDF knowledge distillation ──────────────────────────────────────
    global_model.load_state_dict(federation.global_parameters)
    kd_interval = cfg.get('kd_interval', 1)
    if cfg.get('use_kd', False) and kd_runner is not None and (federation.current_round % kd_interval == 0):
        rates = [federation.model_rate[uid] for uid in user_idx]
        # Collect which classes each active client knows — enables peer distillation
        teacher_classes = [list(label_split[uid]) for uid in user_idx]
        t_kd  = time.time()
        kd_runner.distill(
            global_model       = global_model,
            global_parameters  = federation.global_parameters,
            local_params_list  = processed_params,
            local_rates        = rates,
            model_name         = cfg['model_name'],
            device             = cfg['device'],
            teacher_classes    = teacher_classes)
        print(f'  [KD] {time.time()-t_kd:.1f}s')


# ─────────────────────────────────────────────────────────────────────────────
# Fisher importance analysis (optional diagnostics)
# ─────────────────────────────────────────────────────────────────────────────

def analyze_fisher_importance(federation: Federation, epoch: int):
    print(f'\n{"="*80}\nFisher Importance Analysis — Epoch {epoch}\n{"="*80}')

    has_fisher = any(
        federation.global_fisher[k].abs().sum() > 1e-8
        for k in federation.global_fisher
    )
    if not has_fisher:
        print('No Fisher information yet.')
        return {}

    weight_keys = [
        k for k in federation.global_fisher
        if 'weight' in k and 'linear' not in k
        and federation.global_fisher[k].dim() > 1
    ][:3]

    results: dict = {}
    for lk in weight_keys:
        f       = federation.global_fisher[lk]
        C       = f.size(0)
        fi      = f.view(C, -1).sum(1)
        k_top   = max(1, C // 4)
        if k_top < 2 or C < 2:
            continue
        try:
            _, top_idx = torch.topk(fi, k_top)
        except RuntimeError:
            continue
        rand_idx    = np.random.choice(C, k_top, replace=False)
        overlap     = len(set(top_idx.cpu().tolist()) & set(rand_idx.tolist())) / k_top
        total_f     = fi.sum()
        concentration = (fi[top_idx].sum() / total_f).item() if total_f > 0 else 0

        results[lk] = dict(
            num_filters=C, top_k=k_top,
            overlap_with_random=overlap,
            fisher_concentration=concentration,
        )
        print(f'\n  {lk}  (C={C}, top-{k_top})')
        print(f'    Overlap with random:       {overlap:.2%}')
        print(f'    Fisher concentration:      {concentration:.2%}')
        print(f'    Importance range:          '
              f'[{fi.min().item():.6f}, {fi.max().item():.6f}]')

    overlaps = [v['overlap_with_random'] for v in results.values()]
    if overlaps:
        avg = float(np.mean(overlaps))
        print(f'\n  Average overlap with random: {avg:.2%}')
        print('  Fisher selects DIFFERENT neurons than random.'
              if avg < 0.30 else
              '  Fisher selection similar to random.')
    print(f'{"="*80}\n')
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Main experiment
# ─────────────────────────────────────────────────────────────────────────────

def runExperiment():
    seed = int(cfg['model_tag'].split('_')[0])
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    dataset = fetch_dataset(cfg['data_name'], cfg['subset'])
    process_dataset(dataset)

    model     = eval(
        f'models.{cfg["model_name"]}'
        f'(model_rate=cfg["global_model_rate"]).to(cfg["device"])'
    )
    optimizer = make_optimizer(model, cfg['lr'])

    # ── CIFAR-10 forced overrides ──────────────────────────────────────────
    # process_control() may reset scheduler_name from the control string.
    # Explicitly re-apply our CLI values here, after process_control(), so
    # make_scheduler() below uses the correct scheduler.
    _sched_override = args.get('scheduler_name', None)
    if _sched_override and _sched_override != cfg.get('scheduler_name'):
        print(f'[CFG] scheduler_name: {cfg.get("scheduler_name")} -> {_sched_override}')
        cfg['scheduler_name'] = _sched_override

    # Print active settings so user can confirm they are applied
    print(
        f'[CFG] data={cfg["data_name"]}  model={cfg["model_name"]}'
        f'  scheduler={cfg["scheduler_name"]}'
        f'  prox_mu={cfg.get("prox_mu", 0.0)}'
        f'  freeze_bn_stats={cfg.get("freeze_bn_stats", False)}'
        f'  warmup_ratio={cfg.get("fisher_warmup_ratio", 0.05)}'
    )

    scheduler = make_scheduler(optimizer)

    if cfg['resume_mode'] == 1:
        (last_epoch, data_split, label_split,
         model, optimizer, scheduler, logger) = resume(
            model, cfg['model_tag'], optimizer, scheduler)
    elif cfg['resume_mode'] == 2:
        last_epoch = 1
        _, data_split, label_split, model, _, _, _ = resume(
            model, cfg['model_tag'])
        logger = Logger(
            os.path.join('output', 'runs', cfg['model_tag']))
    else:
        last_epoch  = 1
        data_split, label_split = split_dataset(
            dataset, cfg['num_users'], cfg['data_split_mode'])
        logger = Logger(
            os.path.join('output', 'runs', f'train_{cfg["model_tag"]}'))

    if data_split is None:
        data_split, label_split = split_dataset(
            dataset, cfg['num_users'], cfg['data_split_mode'])

    global_parameters = model.state_dict()
    federation        = Federation(
        global_parameters, cfg['model_rate'], label_split)

    # ── KD runner (FederatedKD) ───────────────────────────────────────────
    use_kd = cfg.get('use_kd', False)
    if use_kd and not _KD_AVAILABLE:
        print('[KD] WARNING: use_kd=True but kd_module.py not found — KD disabled.')
        use_kd = False
        cfg['use_kd'] = False

    if use_kd and _KD_AVAILABLE:
        kd_runner = FederatedKD(
            temperature   = cfg.get('kd_temperature', 3.0),
            alpha         = cfg.get('kd_alpha', 1.0),
            lr            = cfg.get('kd_lr', 1e-3),
            distill_steps = cfg.get('kd_distill_steps', 30),
            num_classes   = cfg.get('num_classes', 10),
            device        = cfg['device'],
        )
        kd_runner.build_proxy(
            dataset['train'],
            proxy_per_cls    = cfg.get('kd_proxy_size', 200),
            make_data_loader = make_data_loader,
            SplitDataset     = SplitDataset,
        )
    else:
        kd_runner = None

    # ── Restore round counter on resume ───────────────────────────────────
    if last_epoch > 1:
        federation.current_round = last_epoch - 1
        print(f'[INFO] Resumed at epoch {last_epoch}: '
              f'federation.current_round = {federation.current_round}')

    # ── Uniform model rate override ───────────────────────────────────────
    if cfg.get('uniform_model_rate') is not None:
        ur = cfg['uniform_model_rate']
        federation.model_rate = np.ones(cfg['num_users']) * ur
        print(f'\n{"="*80}')
        print(f'[INFO] UNIFORM MODEL RATE: all {cfg["num_users"]} clients → {ur:.4f}')
        print(f'{"="*80}\n')

    # ── Heterogeneous per-client model rate override ──────────────────────
    if cfg.get('model_rate_list') is not None:
        rates = [float(r) for r in cfg['model_rate_list'].split(',')]
        if len(rates) != cfg['num_users']:
            raise ValueError(
                '--model_rate_list has {} values but num_users={}'.format(
                    len(rates), cfg['num_users']))
        federation.model_rate = np.array(rates)
        from collections import Counter
        dist = dict(sorted(Counter(rates).items()))
        print(f'\n{"="*80}')
        print(f'[INFO] HETEROGENEOUS MODEL RATES: {rates}')
        print(f'[INFO] Distribution (rate: num_clients): {dist}')
        print(f'{"="*80}\n')

    importance_log = []

    # ── Diagnostics logger ────────────────────────────────────────────────
    diag_interval = cfg.get('diag_interval', 1)
    diagnostics   = None
    if diag_interval > 0:
        from fed import CGFSDiagnostics
        diagnostics = CGFSDiagnostics(
            model_tag=cfg['model_tag'],
            log_interval=diag_interval,
        )
        print(f'  [DIAG] Diagnostics enabled → '
              f'output/diag/{cfg["model_tag"]}_cgfs_diag.csv  '
              f'(every {diag_interval} round(s))')

    for epoch in range(last_epoch, cfg['num_epochs']['global'] + 1):
        try:
            logger.safe(True)

            train(dataset['train'], data_split['train'], label_split,
                  federation, model, optimizer, logger, epoch,
                  diagnostics=diagnostics, kd_runner=kd_runner)

            test_model = stats(dataset['train'], model)
            test(dataset['test'], data_split['test'], label_split,
                 test_model, logger, epoch)

            # ── Optional Fisher analysis ───────────────────────────────────
            if cfg.get('analysis_mode') == 'importance' and epoch % 10 == 0:
                try:
                    res = analyze_fisher_importance(federation, epoch)
                    importance_log.append({'epoch': epoch, 'analysis': res})
                except Exception as e:
                    print(f'Warning: Fisher analysis failed at epoch {epoch}: {e}')

            # ── Periodic Fisher statistics ─────────────────────────────────
            if epoch % 10 == 0:
                try:
                    fstats = federation.get_fisher_statistics()
                    print(f'\n=== Fisher Statistics @ Epoch {epoch} ===')
                    for k, st in list(fstats.items())[:3]:
                        print(f'  {k}: mean={st["mean"]:.6f}  '
                              f'std={st["std"]:.6f}  '
                              f'sparsity={st["sparsity"]:.2%}')
                    cov = federation.get_coverage_stats()
                    avg_cov = float(np.mean(list(cov.values()))) if cov else 1.0
                    print(f'  Coverage entropy (avg): {avg_cov:.4f}')
                except Exception as e:
                    print(f'Warning: Fisher stats failed: {e}')

            # ── LR scheduler ──────────────────────────────────────────────
            if cfg['scheduler_name'] == 'ReduceLROnPlateau':
                scheduler.step(
                    metrics=logger.mean[f'train/{cfg["pivot_metric"]}'])
            else:
                scheduler.step()

            logger.safe(False)

            # ── Checkpoint ────────────────────────────────────────────────
            save_dict = {
                'cfg':                 cfg,
                'epoch':               epoch + 1,
                'data_split':          data_split,
                'label_split':         label_split,
                'model_dict':          model.state_dict(),
                'optimizer_dict':      optimizer.state_dict(),
                'scheduler_dict':      scheduler.state_dict(),
                'logger':              logger,
                'importance_analysis': importance_log,
                'federation_round':    federation.current_round,
            }
            ckpt = f'./output/model/{cfg["model_tag"]}_checkpoint.pt'
            save(save_dict, ckpt)
            pivot_key = f'test/{cfg["pivot_metric"]}'
            if cfg['pivot'] < logger.mean[pivot_key]:
                cfg['pivot'] = logger.mean[pivot_key]
                shutil.copy(ckpt,
                            f'./output/model/{cfg["model_tag"]}_best.pt')
            logger.reset()

        except KeyboardInterrupt:
            print('\nInterrupted.')
            logger.safe(False)
            raise
        except Exception as e:
            import traceback
            print(f'\nError at epoch {epoch}: {e}')
            traceback.print_exc()
            logger.safe(False)
            raise

    logger.safe(False)



# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    process_control()
    # Override global rounds if --num_epochs_global is set
    if args.get('num_epochs_global', 0) > 0:
        cfg['num_epochs']['global'] = args['num_epochs_global']
        print(f'[CFG] num_epochs global overridden to {args["num_epochs_global"]}')
    # Override local epochs if --num_epochs_local is set
    # Critical for non-iid: fewer local epochs = less drift per round
    if args.get('num_epochs_local', 0) > 0:
        cfg['num_epochs']['local'] = args['num_epochs_local']
        print(f'[CFG] num_epochs local overridden to {args["num_epochs_local"]}')
    seeds = list(range(cfg['init_seed'], cfg['init_seed'] + cfg['num_experiments']))
    for i in range(cfg['num_experiments']):
        tag = '_'.join(filter(None, [
            str(seeds[i]),
            cfg['data_name'],
            cfg['subset'],
            cfg['model_name'],
            cfg['control_name'],
        ]))
        cfg['model_tag'] = tag
        print(f'Experiment: {cfg["model_tag"]}')
        runExperiment()


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'analyze':
        if len(sys.argv) < 3:
            print('Usage: python train_classifier_fed.py analyze '
                  '<checkpoint> [output_dir]')
            sys.exit(1)
        ckpt       = sys.argv[2]
        output_dir = sys.argv[3] if len(sys.argv) > 3 else 'fisher_analysis'
        os.makedirs(output_dir, exist_ok=True)
        state = torch.load(ckpt)
        print(f'Checkpoint cfg keys: {list(state.get("cfg", {}).keys())}')
        print(f'Epoch: {state.get("epoch")}')
        print(f'Federation round: {state.get("federation_round")}')
    else:
        main()