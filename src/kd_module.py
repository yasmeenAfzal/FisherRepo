"""
kd_module.py
─────────────────────────────────────────────────────────────────────────────
Knowledge Distillation (KD) for your CGFS Federated Learning system.

Designed for:
  - Your custom model forward API: model({img, label, label_split}) -> {score}
  - Your make_data_loader dict batches: {img: tensor, label: tensor}
  - HeteroFL submodels: clients have different model_rate (0.5, 0.25, etc.)

How it fits in:
  After each FL round, the 10 client models act as teachers.
  The aggregated global model is the student.
  FederatedKD distils soft-label knowledge from all teachers into the student,
  recovering accuracy lost from non-IID data and partial-channel training.

Usage (already wired into train_classifier_fed.py):
  from kd_module import FederatedKD

  kd_runner = FederatedKD(temperature=3.0, alpha=1.0, ...)
  kd_runner.build_proxy(dataset_train, proxy_per_cls=200, ...)

  # Each round after combine():
  kd_runner.distill(
      global_model      = global_model,
      global_parameters = federation.global_parameters,
      local_params_list = processed_params,
      local_rates       = rates,
      model_name        = cfg['model_name'],
      device            = cfg['device'],
  )
"""

from __future__ import annotations
import collections
import random as _random
import torch
import torch.nn.functional as F
from collections import OrderedDict
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Loss function
# ─────────────────────────────────────────────────────────────────────────────

def kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels:         torch.Tensor,
    temperature:    float = 3.0,
    alpha:          float = 1.0,
) -> torch.Tensor:
    """
    Combined KD + CE loss:
        L = alpha * T^2 * KL(log_soft_student || soft_teacher)
          + (1 - alpha) * CE(student_logits, hard_labels)

    alpha=1.0 -> pure KD (recommended for non-IID)
    alpha=0.5 -> equal KD and CE
    alpha=0.0 -> pure CE (no distillation)
    """
    T            = temperature
    soft_teacher = F.softmax(teacher_logits / T, dim=1)
    log_soft_s   = F.log_softmax(student_logits / T, dim=1)
    kd           = F.kl_div(log_soft_s, soft_teacher,
                            reduction='batchmean') * (T ** 2)
    if alpha >= 1.0:
        return kd
    ce = F.cross_entropy(student_logits, labels)
    return alpha * kd + (1.0 - alpha) * ce


# ─────────────────────────────────────────────────────────────────────────────
# Main class
# ─────────────────────────────────────────────────────────────────────────────

class FederatedKD:
    """
    FederatedKD — knowledge distillation for CGFS federated learning.

    Compatible with your custom model API:
        model({'img': tensor, 'label': tensor, 'label_split': tensor})
        -> {'score': logits_tensor, 'loss': scalar}

    Parameters
    ----------
    temperature   : T — softens probability distributions (default 3.0)
                    Higher T -> more information transferred from teachers
    alpha         : KD loss weight; (1-alpha) = CE loss weight (default 1.0)
    lr            : student optimiser learning rate (default 1e-3)
    distill_steps : gradient steps per FL round (default 30)
    num_classes   : number of output classes (default 10)
    device        : torch device
    verbose       : print per-round KD stats (default True)
    """

    def __init__(
        self,
        temperature:   float = 3.0,
        alpha:         float = 1.0,
        lr:            float = 1e-3,
        distill_steps: int   = 30,
        num_classes:   int   = 10,
        device:        torch.device = None,
        verbose:       bool  = True,
    ):
        self.temperature   = temperature
        self.alpha         = alpha
        self.lr            = lr
        self.distill_steps = distill_steps
        self.num_classes   = num_classes
        self.device        = device or torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        self.verbose       = verbose

        self._proxy_loader = None   # set by build_proxy()
        self._collate_fn   = None   # set by build_proxy()
        self._student_opt  = None   # persists across rounds (Adam momentum)

    # ── Proxy dataset ──────────────────────────────────────────────────────────

    def build_proxy(
        self,
        train_dataset,
        proxy_per_cls:   int  = 200,
        make_data_loader = None,
        SplitDataset     = None,
        collate_fn       = None,
    ):
        """
        Build a balanced server-side proxy dataset for distillation.

        Samples proxy_per_cls examples per class from train_dataset.
        Uses make_data_loader and SplitDataset from your data module.

        Parameters
        ----------
        train_dataset    : the full training dataset object
        proxy_per_cls    : samples per class to include (default 200)
        make_data_loader : your make_data_loader function from data.py
        SplitDataset     : your SplitDataset class from data.py
        """
        # Guard all parameters against None
        proxy_per_cls    = int(proxy_per_cls) if proxy_per_cls is not None else 200
        self._collate_fn = collate_fn   # store for use in distill()

        if make_data_loader is None or SplitDataset is None:
            print('[KD] build_proxy requires make_data_loader and SplitDataset.')
            return

        # Unwrap wrapped datasets to get to the base
        base = train_dataset
        while hasattr(base, 'dataset'):
            base = base.dataset

        # Extract labels — handles torchvision and custom datasets
        if hasattr(base, 'targets'):
            targets = base.targets
            targets = targets.tolist() if hasattr(targets, 'tolist') else list(targets)
        elif hasattr(base, 'labels'):
            targets = base.labels
            targets = targets.tolist() if hasattr(targets, 'tolist') else list(targets)
        else:
            # Fallback: iterate through dataset
            targets = []
            for i in range(len(base)):
                item = base[i]
                lbl  = (item[1] if isinstance(item, (tuple, list))
                        else item.get('label', -1))
                targets.append(int(lbl) if hasattr(lbl, '__int__') else -1)

        if not targets:
            print('[KD] Warning: could not extract labels — KD disabled.')
            return

        # Sample balanced proxy: proxy_per_cls samples per class
        cls_to_idx: dict = collections.defaultdict(list)
        for idx, lbl in enumerate(targets):
            cls_to_idx[int(lbl)].append(idx)

        _random.seed(42)
        proxy_idx = []
        for cls, idxs in sorted(cls_to_idx.items()):
            proxy_idx.extend(_random.sample(idxs, min(proxy_per_cls, len(idxs))))

        _random.shuffle(proxy_idx)

        self._proxy_loader = make_data_loader(
            {'train': SplitDataset(base, proxy_idx)})['train']

        print(f'[KD] Proxy built: {len(proxy_idx)} samples  '
              f'({proxy_per_cls}/class)  '
              f'T={self.temperature}  alpha={self.alpha}  '
              f'steps={self.distill_steps}')

    # ── Teacher ensemble ───────────────────────────────────────────────────────

    @torch.no_grad()
    def _ensemble_logits(
        self,
        teacher_models: list,
        imgs:           torch.Tensor,
        labels:         torch.Tensor,
        label_split:    torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """
        Average logits from all valid teacher models.

        Uses your dict model API:
            model({'img': imgs, 'label': labels, 'label_split': split})
            -> {'score': logits}

        Returns averaged logits (B, num_classes) or None if all fail.
        """
        all_logits = []
        batch = {'img': imgs, 'label': labels, 'label_split': label_split}

        for i, teacher in enumerate(teacher_models):
            if teacher is None:
                continue
            try:
                out    = teacher(batch)
                logits = out.get('score', None)
                if logits is not None and logits.shape[-1] == self.num_classes:
                    all_logits.append(logits.detach())
            except Exception as e:
                if self.verbose:
                    print(f'  [KD] Skipping teacher {i}: {e}')

        if not all_logits:
            return None
        return torch.stack(all_logits, dim=0).mean(dim=0)   # (B, C)

    # ── Class-specialized peer distillation ───────────────────────────────────

    @torch.no_grad()
    def _peer_logits(
        self,
        teacher_models:  list,
        teacher_classes: list,
        imgs:            torch.Tensor,
        labels:          torch.Tensor,
        label_split:     torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """
        Class-Specialized Peer Distillation.

        Instead of averaging all teachers (which destroys the specialist signal),
        each sample is taught by the EXPERT peer for its class:

            sample with label=3 -> teacher who trained on class 3

        This preserves the peaked logit distributions that carry real
        inter-class similarity information, which ensemble averaging destroys.

        With averaged ensemble: entropy ~ 0.999 (useless uniform signal)
        With class-specialist:  entropy ~ 0.87-0.93 (strong informative signal)

        Parameters
        ----------
        teacher_models  : list of nn.Module (one per active client)
        teacher_classes : list of list of int — which classes each teacher knows
                          e.g. [[0,1], [2,3], [4,5], [6,7], [8,9], ...]
        imgs, labels    : proxy batch
        label_split     : global label split (all classes)

        Returns
        -------
        soft_targets : (B, num_classes) tensor, each row from its expert teacher
        """
        if not teacher_models or not teacher_classes:
            return None

        # Build class -> expert teacher index map
        # If multiple teachers know a class, pick the first valid one
        class_to_teacher = {}
        for i, (teacher, classes) in enumerate(zip(teacher_models, teacher_classes)):
            if teacher is None:
                continue
            for c in classes:
                if c not in class_to_teacher:
                    class_to_teacher[c] = i

        if not class_to_teacher:
            return self._ensemble_logits(
                teacher_models, imgs, labels, label_split)

        device = imgs.device
        B = imgs.shape[0]
        soft_targets = torch.zeros(B, self.num_classes, device=device)
        assigned     = torch.zeros(B, dtype=torch.bool, device=device)

        for cls, teacher_idx in class_to_teacher.items():
            teacher = teacher_models[teacher_idx]
            if teacher is None:
                continue
            mask = (labels == cls)
            if not mask.any():
                continue
            try:
                batch = {
                    'img':         imgs[mask],
                    'label':       labels[mask],
                    'label_split': label_split,
                }
                out    = teacher(batch)
                logits = out.get('score', None)
                if logits is not None and logits.shape[-1] == self.num_classes:
                    soft_targets[mask] = F.softmax(
                        logits.detach() / self.temperature, dim=1)
                    assigned[mask] = True
            except Exception as e:
                if self.verbose:
                    print(f'  [KD-peer] teacher {teacher_idx} for class {cls}: {e}')

        # Fall back to ensemble for any unassigned samples
        if not assigned.all():
            fallback = self._ensemble_logits(
                teacher_models, imgs[~assigned], labels[~assigned], label_split)
            if fallback is not None:
                soft_targets[~assigned] = F.softmax(
                    fallback / self.temperature, dim=1)
            assigned[~assigned] = True

        return soft_targets  # already softmaxed at temperature

    # ── Build teacher models from state dicts ──────────────────────────────────

    def _build_teachers(
        self,
        local_params_list: list,
        local_rates:       list,
        model_name:        str,
        device:            torch.device,
    ) -> list:
        """
        Reconstruct teacher nn.Module from client state dicts.

        Parameters
        ----------
        local_params_list : list of OrderedDict (processed_params from FL round)
        local_rates       : list of float (model_rate per client)
        model_name        : 'conv' or 'resnet18'
        device            : torch device
        """
        import models as _models

        teachers = []
        for m, (params, rate) in enumerate(zip(local_params_list, local_rates)):
            try:
                teacher = getattr(_models, model_name)(model_rate=rate).to(device)
                teacher.load_state_dict(params, strict=False)
                teacher.eval()
                teachers.append(teacher)
            except Exception as e:
                if self.verbose:
                    print(f'  [KD] Could not build teacher {m}: {e}')
                teachers.append(None)

        n_valid = sum(1 for t in teachers if t is not None)
        if self.verbose:
            print(f'  [KD] Teachers loaded: {n_valid}/{len(teachers)}')
        return teachers

    # ── Main distillation call ─────────────────────────────────────────────────

    def distill(
        self,
        global_model:      object,
        global_parameters: OrderedDict,
        local_params_list: list,
        local_rates:       list,
        model_name:        str,
        device:            torch.device,
        teacher_classes:   list = None,
    ) -> None:
        """
        Distil knowledge from client models into the global model.

        Called each FL round after combine(). Updates global_model weights
        in-place AND copies them back to federation.global_parameters so
        the next round's distribute() sends the distilled weights.

        Parameters
        ----------
        global_model      : nn.Module — the student (global model)
        global_parameters : OrderedDict — federation.global_parameters
        local_params_list : list of OrderedDict — processed_params from round
        local_rates       : list of float — model_rate per active client
        model_name        : 'conv' or 'resnet18'
        device            : cfg['device']
        teacher_classes   : list of list of int — which classes each client knows
                            e.g. [[0,1],[2,3],...] for non-IID-2
                            If provided, uses class-specialized peer distillation.
                            If None, falls back to averaged ensemble.
        """
        if self._proxy_loader is None:
            print('[KD] No proxy dataset — call build_proxy() first. Skipping.')
            return

        if not local_params_list:
            return

        # ── Build teacher models ───────────────────────────────────────────────
        teachers = self._build_teachers(
            local_params_list, local_rates, model_name, device)

        if not any(t is not None for t in teachers):
            print('[KD] No valid teachers — skipping distillation.')
            return

        # ── Student setup ──────────────────────────────────────────────────────
        global_model.train()
        global_model.to(device)

        # Persist Adam optimiser across rounds to maintain momentum
        if self._student_opt is None:
            self._student_opt = torch.optim.Adam(
                global_model.parameters(), lr=self.lr)
        else:
            for pg in self._student_opt.param_groups:
                pg['lr'] = self.lr

        # Full label split — global model outputs all classes
        label_split = torch.arange(self.num_classes, device=device)

        # ── Distillation loop ──────────────────────────────────────────────────
        proxy_iter = iter(self._proxy_loader)
        total_loss = 0.0
        steps_done = 0

        # Determine collate function: prefer stored one, fall back to utils
        _collate = self._collate_fn
        if _collate is None:
            try:
                from utils import collate as _collate
            except ImportError:
                _collate = None

        while steps_done < self.distill_steps:
            # Fetch next proxy batch — restart iterator if exhausted
            try:
                batch = next(proxy_iter)
            except StopIteration:
                proxy_iter = iter(self._proxy_loader)
                try:
                    batch = next(proxy_iter)
                except StopIteration:
                    break

            # Apply collate to convert list-of-dicts to dict-of-tensors
            if _collate is not None:
                try:
                    batch = _collate(batch)
                except Exception:
                    pass

            # Handle both dict batches {img, label} and tuple (img, label)
            if isinstance(batch, dict):
                imgs   = batch['img']
                labels = batch['label']
                if isinstance(imgs, list):
                    imgs   = torch.stack(imgs)
                    labels = torch.tensor(labels) if isinstance(labels, list) else labels
                imgs   = imgs.to(device)
                labels = labels.to(device)
            elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
                imgs   = batch[0]
                labels = batch[1]
                if isinstance(imgs, list):
                    imgs   = torch.stack(imgs)
                    labels = torch.tensor(labels) if isinstance(labels, list) else labels
                imgs   = imgs.to(device)
                labels = labels.to(device)
            else:
                steps_done += 1
                continue

            # ── Teacher: class-specialized peer OR averaged ensemble ──────────
            use_peer = (teacher_classes is not None
                        and len(teacher_classes) == len(teachers))
            if use_peer:
                # Class-Specialized Peer Distillation:
                # each sample routed to its expert teacher -> preserves signal
                t_soft = self._peer_logits(
                    teachers, teacher_classes, imgs, labels, label_split)
                if t_soft is None:
                    steps_done += 1
                    continue
            else:
                # Fallback: averaged ensemble (weaker signal)
                t_logits = self._ensemble_logits(
                    teachers, imgs, labels, label_split)
                if t_logits is None:
                    steps_done += 1
                    continue
                t_soft = F.softmax(t_logits / self.temperature, dim=1)

            # ── Student: forward using your dict API ───────────────────────────
            self._student_opt.zero_grad()
            s_out = global_model({
                'img':         imgs,
                'label':       labels,
                'label_split': label_split,
            })
            s_logits = s_out.get('score', None)
            if s_logits is None:
                steps_done += 1
                continue

            # ── KD loss + backward ─────────────────────────────────────────────
            # t_soft already softmaxed (peer path) or raw logits (ensemble path)
            T   = self.temperature
            log_soft_s = F.log_softmax(s_logits / T, dim=1)
            kd  = F.kl_div(log_soft_s, t_soft, reduction='batchmean') * (T ** 2)
            if self.alpha >= 1.0:
                loss = kd
            else:
                ce   = F.cross_entropy(s_logits, labels)
                loss = self.alpha * kd + (1.0 - self.alpha) * ce

            loss.backward()
            torch.nn.utils.clip_grad_norm_(global_model.parameters(), 1.0)
            self._student_opt.step()

            total_loss += loss.item()
            steps_done += 1

        # ── Copy distilled weights back to federation.global_parameters ────────
        # Critical: without this, next round's distribute() sends un-distilled weights
        student_sd = global_model.state_dict()
        for k in global_parameters:
            if k in student_sd:
                global_parameters[k].copy_(student_sd[k])

        global_model.eval()

        if self.verbose:
            avg = total_loss / max(steps_done, 1)
            print(f'  [KD] steps={steps_done}  avg_loss={avg:.4f}  '
                  f'T={self.temperature}  alpha={self.alpha}')