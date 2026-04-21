"""
fed.py — Federation core for CGFS Federated Learning.

Fisher/CGFS selection logic is in fisher.py (FisherMixin).
Diagnostics are in fisher.py (CGFSDiagnostics).

Federation inherits from FisherMixin, gaining all Fisher channel
selection and diagnostic capabilities while keeping this file focused
on the core FL loop: distribute, combine, scaffold, and index building.
"""
from __future__ import annotations
import time
import numpy as np
import torch
from collections import OrderedDict, deque
from config import cfg
from fisher import FisherMixin, CGFSDiagnostics, _normalise  # noqa: F401

class Federation(FisherMixin):
    """
    Federated learning coordinator implementing Coverage-Guaranteed Fisher
    Selection (CGFS).

    Parameters
    ----------
    global_parameters : OrderedDict
        Full global model state dict.
    rate : list[float]
        Available model rate values (e.g. [0.25, 0.5, 1.0]).
    label_split : list
        label_split[uid] = sequence of class labels for client uid.
    """

    def __init__(self, global_parameters: OrderedDict, rate, label_split):
        self.global_parameters = global_parameters
        self.rate              = rate
        self.label_split       = label_split
        self.make_model_rate()

        # ── Fisher accumulators ───────────────────────────────────────────────
        # global_fisher_raw  : unnormalised EMA (used for EMA update step)
        # global_fisher      : normalised [0,1] version used for selection
        # Normalisation happens on the RAW value before EMA accumulation so
        # each round's contribution is on the same scale → no discontinuous jumps.
        self.global_fisher     = OrderedDict()
        self.global_fisher_raw = OrderedDict()
        for k, v in global_parameters.items():
            self.global_fisher[k]     = torch.ones_like(v, dtype=torch.float32)
            self.global_fisher_raw[k] = torch.zeros_like(v, dtype=torch.float32)

        # EMA alpha — kept constant throughout training (no phase jumps).
        # Lower value → slower convergence → broader distribution → less collapse.
        self.fisher_ema_alpha = cfg.get('fisher_ema_alpha', 0.7)

        # ── Coverage tracking ─────────────────────────────────────────────────
        # channel_counts[k] : 1-D tensor of length output_size for layer k,
        #                      tracking how many times each channel has been
        #                      selected (decayed geometrically each round).
        self.channel_counts = OrderedDict()
        for k, v in global_parameters.items():
            if 'weight' in k.split('.')[-1] and v.dim() > 1:
                self.channel_counts[k] = torch.zeros(v.size(0), dtype=torch.float32)

        # Geometric decay applied to counts each round so early history fades.
        # 0.95 → effective memory ≈ 20 rounds; 0.99 → ≈ 100 rounds.
        self.coverage_decay = cfg.get('coverage_decay', 0.97)

        # ── Training schedule ─────────────────────────────────────────────────
        _ne = cfg.get('num_epochs', {})
        self.total_rounds = (
            _ne['global'] if isinstance(_ne, dict) and 'global' in _ne
            else int(_ne) if isinstance(_ne, int) else 200
        )
        self.current_round = 0

        # Warmup: use FedRolex rolling until Fisher carries meaningful signal.
        #
        # TWO independent constraints are enforced automatically:
        #
        # (A) Coverage constraint — rounds needed for rolling to visit every
        #     channel at least once across all active clients:
        #
        #       coverage_rounds = ceil( C_max / (N_active * k_min) )
        #
        #     Standard case (rate=0.5, N=10): coverage_rounds = 1 always.
        #     Becomes binding only at very small rates (e.g. rate=0.1) or
        #     very small frac (e.g. 2 active clients).
        #
        # (B) Ratio constraint — user-specified fraction of total training
        #     spent on rolling warmup, set via --fisher_warmup_ratio:
        #
        #       ratio_rounds = ceil(warmup_ratio * total_rounds)
        #
        #     This is the PRIMARY user-facing control.  Default 0.05 = 5%.
        #     Examples: 200 rounds → 10,  400 rounds → 20,  800 rounds → 40.
        #     This ensures the model has developed real feature detectors
        #     before Fisher-guided selection begins, and scales automatically
        #     with experiment length.
        #
        # effective_warmup = max(coverage_rounds, ratio_rounds)
        #
        # OVERRIDE: if --fisher_warmup_rounds > 0 is passed explicitly,
        #   it replaces ratio_rounds (but coverage_rounds still applies).
        #   Use this only when you need exact reproducibility of round count.

        import math as _math

        # ── (A) Coverage rounds ───────────────────────────────────────────
        frac        = float(cfg.get('control', {}).get('frac', 1.0))
        n_users     = int(cfg.get('num_users', 10))
        n_active    = max(1, _math.ceil(frac * n_users))
        global_rate = float(cfg.get('global_model_rate', 1.0))
        rates       = cfg.get('proportion', [global_rate])
        min_rate    = min(r for r in rates if r > 0) if rates else global_rate

        coverage_rounds = 1
        for _k, _v in global_parameters.items():
            if 'weight' not in _k.split('.')[-1] or _v.dim() <= 1:
                continue
            C_layer  = _v.size(0)
            k_local  = max(1, _math.ceil(C_layer * min_rate / global_rate))
            slots    = n_active * k_local
            cr       = _math.ceil(C_layer / max(1, slots))
            coverage_rounds = max(coverage_rounds, cr)

        # ── (B) Ratio rounds (primary user control) ───────────────────────
        warmup_ratio      = cfg.get('fisher_warmup_ratio', 0.05)
        ratio_rounds      = max(1, _math.ceil(warmup_ratio * self.total_rounds))

        # ── Override: explicit round count ────────────────────────────────
        user_rounds = int(cfg.get('fisher_warmup_rounds', 0))

        if user_rounds > 0:
            # Explicit override — respect it but still floor to coverage
            self.fisher_warmup_rounds = max(user_rounds, coverage_rounds)
            _source = f'explicit={user_rounds}'
        else:
            # Auto mode — use ratio
            self.fisher_warmup_rounds = max(ratio_rounds, coverage_rounds)
            _source = f'ratio={warmup_ratio*100:.0f}% of {self.total_rounds}'

        print(f'  [CGFS] warmup={self.fisher_warmup_rounds} rounds '
              f'[{_source}, coverage_floor={coverage_rounds}]')

        # ── Per-class Fisher (non-IID mode) ────────────────────────────────
        # class_fisher[cls][layer_key] = normalised importance for that class.
        self.class_fisher     : dict = {}
        self.class_fisher_raw : dict = {}
        # Separate (slower) EMA for per-class Fisher — noisier signal.
        self.class_fisher_ema_alpha = cfg.get('class_fisher_ema_alpha', 0.85)
        self.num_classes            = cfg.get('num_classes', 10)

        # ── Selection mode ────────────────────────────────────────────────────
        # 'window' → use global Fisher (IID)
        # 'class'  → use blended (class + global) Fisher (non-IID)
        # Auto-detection of non-IID split will override 'window' → 'class'.
        self.fisher_selection_mode = cfg.get('fisher_selection_mode', 'window')

        # Non-IID Fisher blending hyper-parameters (A6 / C6)
        # class_blend_alpha : weight on class Fisher; (1-α) on global Fisher.
        #   1.0 = pure class (original behaviour — causes blind spots).
        #   0.7 = recommended: retains class structure while preserving global
        #         coverage of channels important across all classes.
        # global_floor_frac : floor each channel score to at least this fraction
        #   of the mean global Fisher score, preventing any channel from being
        #   permanently avoided regardless of class Fisher signal.
        self.class_blend_alpha  = cfg.get('class_blend_alpha',  0.7)
        self.global_floor_frac  = cfg.get('global_floor_frac',  0.2)

        # C2: class Fisher needs more warmup than global Fisher — the per-class
        # signal is noisier (fewer samples per class per round).  Class Fisher
        # activation is delayed by this multiplier relative to the global warmup.
        # 1.5 means class Fisher activates 50% later than global Fisher.
        self.class_fisher_warmup_mult = cfg.get('class_fisher_warmup_mult', 1.5)

        # ── Window rotation history ───────────────────────────────────────────
        # Keyed by (client_uid, layer_key) so history persists across rounds
        # even when client rank changes due to random sampling.
        self.rotation_interval = cfg.get('rotation_interval', 1)
        self.window_history: dict = {}

        # Fix 1: intra-round diversity penalty weight.
        # 0.5 = overlap penalty can offset up to 50% of Fisher score.
        # Prevents multiple clients collapsing to identical j_hat windows.
        # 0.0 disables the penalty (original behaviour).
        # Stored on self for reference; read directly from cfg in the method.
        self._diversity_penalty_weight = cfg.get('diversity_penalty_weight', 0.5)

        # Fix 2: A4 mandatory threshold ramp length in rounds.
        # Threshold ramps from 10% -> 50% over this many post-warmup rounds.
        # Reduces scattered masks at Fisher activation boundary.
        self._a4_ramp_rounds = cfg.get('a4_ramp_rounds', 20)

        # Gap Fisher alpha: blend weight between gap Fisher and rolling.
        # 0.0 = pure rolling (FedRolex), 0.5 = recommended for non-IID,
        # 1.0 = pure gap Fisher. Only active in class mode.
        self._gap_fisher_alpha = cfg.get('gap_fisher_alpha', 0.5)

        # ── Client data sizes ─────────────────────────────────────────────────
        self.client_data_sizes: dict = {}

        # ── Diagnostic / logging ─────────────────────────────────────────────
        self.fisher_metrics = {
            'use_fisher':         cfg.get('use_fisher_splitting', True),
            'fisher_activated':   False,
            'fisher_update_time': [],
            'selection_mode':     self.fisher_selection_mode,
        }

        # ── Optional server-side optimiser (FedAdam) ─────────────────────────
        self.use_fedadam   = cfg.get('use_fedadam', False)
        self.fedadam_eta   = cfg.get('fedadam_eta',   0.01)
        self.fedadam_beta1 = cfg.get('fedadam_beta1',  0.9)
        self.fedadam_beta2 = cfg.get('fedadam_beta2',  0.99)
        self.fedadam_tau   = cfg.get('fedadam_tau',    1e-3)
        self.fedadam_t     = 0
        self.fedadam_m     = OrderedDict()
        self.fedadam_v_sq  = OrderedDict()
        for k, v in global_parameters.items():
            self.fedadam_m[k]    = torch.zeros_like(v, dtype=torch.float32)
            self.fedadam_v_sq[k] = torch.zeros_like(v, dtype=torch.float32)

        # ── Optional SCAFFOLD ─────────────────────────────────────────────────
        self.use_scaffold      = cfg.get('use_scaffold', False)
        self.scaffold_lr_scale = cfg.get('scaffold_lr_scale', 1.0)
        self.scaffold_c        = OrderedDict()
        for k, v in global_parameters.items():
            self.scaffold_c[k] = torch.zeros_like(v, dtype=torch.float32)
        self.scaffold_c_i: dict = {}

        # ── Optional coordinated tiling ───────────────────────────────────────
        self.use_tiling = cfg.get('use_tiling', False)
        self.num_tiles  = cfg.get('num_tiles', 0)

        # ── Diagnostics state ─────────────────────────────────────────────────
        # last_round_selections is populated each CGFS round by
        # _split_model_cgfs and read by CGFSDiagnostics.log().
        self.last_round_selections: dict = {}

    # =========================================================================
    # Model rate assignment
    # =========================================================================

    def make_model_rate(self):
        if cfg['model_split_mode'] == 'dynamic':
            rate_idx = torch.multinomial(
                torch.tensor(cfg['proportion']),
                num_samples=cfg['num_users'],
                replacement=True,
            ).tolist()
            self.model_rate = np.array(self.rate)[rate_idx]
        elif cfg['model_split_mode'] == 'fix':
            self.model_rate = np.array(self.rate)
        else:
            raise ValueError(f'Not valid model split mode: {cfg["model_split_mode"]}')

    def update_client_data_sizes(self, user_idx, data_sizes):
        for uid, sz in zip(user_idx, data_sizes):
            self.client_data_sizes[uid] = sz

    # =========================================================================
    # Coverage helpers
    # =========================================================================

    def _coverage_entropy(self, layer_key: str) -> float:
        """Shannon entropy of the selection distribution, normalised to [0,1].
        1.0 = perfectly uniform; 0.0 = all mass on one channel."""
        counts = self.channel_counts.get(layer_key)
        if counts is None or counts.sum() < 1e-8:
            return 1.0
        prob    = counts / counts.sum()
        entropy = -(prob * torch.log(prob + 1e-8)).sum()
        max_ent = torch.log(torch.tensor(float(len(counts))))
        return (entropy / (max_ent + 1e-10)).item()

    def _update_coverage(self, layer_key: str, selected_list: list,
                          model_rates: list = None):
        """
        Decay existing counts then increment selected channels.

        Heterogeneous fix: weight each client visit by its model_rate.
          cnt[c] += rate_m  (instead of binary += 1.0)

        A type-a client (rate=0.125) contributes 0.125 per visit.
        A type-d client (rate=1.0) contributes 1.0 per visit.
        Small clients must visit channels more often to repay debt,
        correctly reflecting that their updates carry less quality.

        When model_rates=None (homogeneous): falls back to += 1.0
        preserving original behaviour for homogeneous experiments.
        """
        if layer_key not in self.channel_counts:
            return
        self.channel_counts[layer_key] *= self.coverage_decay
        if not selected_list:
            return
        for i, idxs in enumerate(selected_list):
            if model_rates is not None and i < len(model_rates):
                weight = float(model_rates[i])
            else:
                weight = 1.0
            self.channel_counts[layer_key][idxs.cpu()] += weight

    def get_coverage_stats(self) -> dict:
        return {k: self._coverage_entropy(k) for k in self.channel_counts}

    # =========================================================================
    # Fisher quality helpers
    # =========================================================================

    # =========================================================================
    # split_model: build per-client parameter index maps
    # =========================================================================

    def split_model(self, user_idx: list) -> list:
        """
        Dispatcher: activates CGFS once Fisher is ready; uses FedRolex
        rolling during warmup.  Auto-detects non-IID data split and
        switches selection mode to 'class' if needed.
        """
        if not self.fisher_metrics['use_fisher']:
            return self._split_model_rolling(user_idx)

        # ── Auto-activate class mode for non-IID splits ───────────────────────
        # HeteroFL control names use 'non-iid-<n>' (e.g. 'non-iid-2', 'non-iid-l')
        # so data_split_mode contains 'non-iid', NOT 'noniid'.  Support both forms.
        if self.fisher_selection_mode == 'window':
            split_mode = str(cfg.get('data_split_mode', ''))
            if 'non-iid' in split_mode.lower() or 'noniid' in split_mode.lower():
                self.fisher_selection_mode = 'class'
                self.fisher_metrics['selection_mode'] = 'class'
                print(f'  [CGFS] Non-IID split detected ({split_mode!r}) — '
                      f'switching to class-conditioned Fisher')

        fisher_ready = (
            self.current_round >= self.fisher_warmup_rounds
            and any(self.global_fisher[k].abs().sum() > 1e-6
                    for k in self.global_fisher)
        )

        if fisher_ready:
            if not self.fisher_metrics['fisher_activated']:
                mode = ('Class-Conditioned'
                        if self.fisher_selection_mode == 'class'
                        else 'Global')
                print(f'  [CGFS] {mode} Fisher ACTIVATED at round '
                      f'{self.current_round} '
                      f'(warmup={self.fisher_warmup_rounds} rounds, '
                      f'alpha={self.fisher_ema_alpha})')
                self.fisher_metrics['fisher_activated'] = True
            return self._split_model_cgfs(user_idx)
        else:
            if self.current_round < self.fisher_warmup_rounds:
                print(f'  [CGFS] Warmup round '
                      f'{self.current_round}/{self.fisher_warmup_rounds} '
                      f'— FedRolex rolling')
            return self._split_model_rolling(user_idx)


    def _split_model_cgfs(self, user_idx: list) -> list:
        """
        Build index maps using CGFS selection with prospective intra-round
        coverage tracking.

        round_covered[layer_key] is a set of channel indices already selected
        by earlier clients THIS round.  It is passed into _get_output_idx so
        the debt detector can account for channels that will already be covered
        by the time the global model is updated — preventing redundant overlap.
        """
        round_selections = {k: [] for k in self.channel_counts}
        # Per-layer sets tracking channels chosen so far this round (A1)
        round_covered    = {k: set() for k in self.channel_counts}
        idx = self._make_idx_structure(
            user_idx,
            use_cgfs=True,
            round_selections=round_selections,
            round_covered=round_covered,
        )
        # Update coverage counts — weighted by model_rate for heterogeneous
        rates_this_round = [self.model_rate[uid] for uid in user_idx]
        for layer_key, sel_list in round_selections.items():
            if sel_list:
                self._update_coverage(layer_key, sel_list, rates_this_round)
        # Expose for diagnostics logger
        self.last_round_selections = round_selections
        return idx


    def _split_model_rolling(self, user_idx: list) -> list:
        """Build index maps using FedRolex rolling (no Fisher)."""
        return self._make_idx_structure(
            user_idx, use_cgfs=False,
            round_selections=None, round_covered=None)


    def _make_idx_structure(
        self,
        user_idx:         list,
        use_cgfs:         bool,
        round_selections: dict,
        round_covered:    dict,
    ) -> list:
        """
        Core loop: iterate layers and clients, build (out_idx, in_idx) maps.
        Handles conv, resnet, and transformer architectures.
        round_covered is a per-layer set of channels already assigned this
        round; it is updated in-place as each client is processed (A1).
        """
        num_clients = len(user_idx)
        model_name  = cfg['model_name']

        if model_name == 'conv':
            return self._idx_conv(
                user_idx, num_clients, use_cgfs,
                round_selections, round_covered)
        elif 'resnet' in model_name:
            return self._idx_resnet(
                user_idx, num_clients, use_cgfs,
                round_selections, round_covered)
        elif model_name == 'transformer':
            return self._idx_transformer(
                user_idx, num_clients, use_cgfs,
                round_selections, round_covered)
        else:
            raise ValueError(f'Not valid model name: {model_name}')

    # ── Architecture-specific index builders ──────────────────────────────────


    def _get_output_idx(
        self,
        k: str, v: torch.Tensor,
        output_size: int, local_output_size: int,
        uid: int, rank: int, num_clients: int,
        use_cgfs: bool, round_selections: dict,
        round_covered: dict = None,
        is_output_layer: bool = False,
    ) -> torch.Tensor:
        """Select output channels for one layer/client pair.

        round_covered[k] is the set of channel indices already selected by
        earlier clients this round for layer k.  It is updated in-place after
        each client is assigned so subsequent clients can steer away from
        already-covered channels (prospective intra-round tracking, A1).
        """
        if is_output_layer:
            return torch.arange(output_size, device=v.device)

        if use_cgfs:
            out_idx = self._select_output_idx(
                k, output_size, local_output_size,
                uid, rank, num_clients, v.device,
                round_covered=round_covered)
            if round_selections is not None and k in round_selections:
                round_selections[k].append(out_idx)
            # Update intra-round covered set so the next client can see it
            if round_covered is not None and k in round_covered:
                round_covered[k].update(out_idx.cpu().tolist())
        else:
            out_idx = self._rolling_output_idx(
                k, output_size, local_output_size,
                rank, num_clients, v.device)
        return out_idx


    def _local_size(self, output_size: int, uid: int) -> int:
        """Compute local (submodel) output size for this client."""
        scaler = self.model_rate[uid] / cfg['global_model_rate']
        return max(1, min(int(np.ceil(output_size * scaler)), output_size))


    def _idx_conv(self, user_idx, num_clients, use_cgfs,
                  round_selections, round_covered):
        idx_i = [None] * num_clients
        idx   = [OrderedDict() for _ in range(num_clients)]
        gp    = self.global_parameters
        out_w = [k for k in gp if 'weight' in k][-1]

        for k, v in gp.items():
            pt = k.split('.')[-1]
            for m, uid in enumerate(user_idx):
                if 'weight' in pt or 'bias' in pt:
                    if pt == 'weight' and v.dim() > 1:
                        in_sz, out_sz = v.size(1), v.size(0)
                        if idx_i[m] is None:
                            idx_i[m] = torch.arange(in_sz, device=v.device)
                        in_idx  = idx_i[m]
                        out_idx = self._get_output_idx(
                            k, v, out_sz, self._local_size(out_sz, uid),
                            uid, m, num_clients, use_cgfs,
                            round_selections, round_covered,
                            is_output_layer=(k == out_w))
                        idx[m][k] = (out_idx, in_idx)
                        idx_i[m]  = out_idx
                    else:
                        idx[m][k] = idx_i[m]
        return idx


    def _idx_resnet(self, user_idx, num_clients, use_cgfs,
                    round_selections, round_covered):
        idx_i = [None] * num_clients
        idx   = [OrderedDict() for _ in range(num_clients)]
        gp    = self.global_parameters

        for k, v in gp.items():
            pt = k.split('.')[-1]
            for m, uid in enumerate(user_idx):
                if 'weight' in pt or 'bias' in pt:
                    if pt == 'weight' and v.dim() > 1:
                        in_sz, out_sz = v.size(1), v.size(0)
                        if 'conv1' in k or 'conv2' in k:
                            if idx_i[m] is None:
                                idx_i[m] = torch.arange(in_sz, device=v.device)
                            in_idx  = idx_i[m]
                            out_idx = self._get_output_idx(
                                k, v, out_sz, self._local_size(out_sz, uid),
                                uid, m, num_clients, use_cgfs,
                                round_selections, round_covered)
                            idx_i[m] = out_idx
                        elif 'shortcut' in k:
                            in_idx  = idx[m][k.replace('shortcut', 'conv1')][1]
                            out_idx = idx_i[m]
                        elif 'linear' in k:
                            in_idx  = idx_i[m]
                            out_idx = torch.arange(out_sz, device=v.device)
                        else:
                            raise ValueError(f'Unhandled ResNet key: {k}')
                        idx[m][k] = (out_idx, in_idx)
                    elif pt == 'weight':
                        idx[m][k] = idx_i[m]
                    else:
                        in_sz = v.size(0)
                        idx[m][k] = (torch.arange(in_sz, device=v.device)
                                     if 'linear' in k else idx_i[m])
        return idx


    def _idx_transformer(self, user_idx, num_clients, use_cgfs,
                         round_selections, round_covered):
        idx_i = [None] * num_clients
        idx   = [OrderedDict() for _ in range(num_clients)]
        gp    = self.global_parameters
        nh    = cfg['transformer']['num_heads']

        for k, v in gp.items():
            pt = k.split('.')[-1]
            for m, uid in enumerate(user_idx):
                if 'weight' in pt or 'bias' in pt:
                    if 'weight' in pt and v.dim() > 1:
                        in_sz, out_sz = v.size(1), v.size(0)
                        layer_type    = k.split('.')[-2]

                        if 'embedding' in layer_type:
                            out_idx   = torch.arange(out_sz, device=v.device)
                            loc_in_sz = self._local_size(in_sz, uid)
                            in_idx    = self._get_output_idx(
                                k, v, in_sz, loc_in_sz,
                                uid, m, num_clients, use_cgfs,
                                round_selections, round_covered)
                            if round_selections is not None and k in round_selections:
                                round_selections[k].append(in_idx)
                            if round_covered is not None and k in round_covered:
                                round_covered[k].update(in_idx.cpu().tolist())
                            idx_i[m] = in_idx

                        elif 'decoder' in k and 'linear2' in k:
                            in_idx  = idx_i[m]
                            out_idx = torch.arange(out_sz, device=v.device)

                        elif any(x in k for x in ('linear_q', 'linear_k', 'linear_v')):
                            in_idx   = idx_i[m]
                            scaler   = self.model_rate[uid] / cfg['global_model_rate']
                            loc_head = max(1, int(np.ceil(out_sz // nh * scaler)))
                            out_idx  = (torch.arange(out_sz, device=v.device)
                                        .reshape(nh, -1))[:, :loc_head].reshape(-1)
                            idx_i[m] = out_idx

                        else:
                            in_idx  = idx_i[m]
                            out_idx = self._get_output_idx(
                                k, v, out_sz, self._local_size(out_sz, uid),
                                uid, m, num_clients, use_cgfs,
                                round_selections, round_covered)
                            idx_i[m] = out_idx

                        idx[m][k] = (out_idx, in_idx)

                    elif 'weight' in pt:
                        idx[m][k] = idx_i[m]
                    else:
                        in_sz = v.size(0)
                        if 'decoder' in k and 'linear2' in k:
                            idx[m][k] = torch.arange(in_sz, device=v.device)
                        elif any(x in k for x in ('linear_q', 'linear_k', 'linear_v')):
                            idx[m][k] = idx_i[m]
                            if 'linear_v' not in k:
                                idx_i[m] = idx[m][k.replace('bias', 'weight')][1]
                        else:
                            idx[m][k] = idx_i[m]
        return idx


    # =========================================================================
    # distribute: send submodel slices to clients
    # =========================================================================

    def distribute(self, user_idx: list, global_parameters: OrderedDict):
        self.current_round += 1
        param_idx        = self.split_model(user_idx)
        local_parameters = [OrderedDict() for _ in range(len(user_idx))]

        for m in range(len(user_idx)):
            for k, v in global_parameters.items():
                pt = k.split('.')[-1]
                if 'weight' in pt or 'bias' in pt:
                    if 'weight' in pt and v.dim() > 1:
                        local_parameters[m][k] = v[
                            torch.meshgrid(*param_idx[m][k], indexing='ij')
                        ].clone()
                    else:
                        local_parameters[m][k] = v[param_idx[m][k]].clone()
                else:
                    local_parameters[m][k] = v.clone()

        scaffold_corrections = [
            self.get_scaffold_correction(user_idx[m], param_idx[m])
            for m in range(len(user_idx))
        ]
        return local_parameters, param_idx, scaffold_corrections


    # =========================================================================
    # Combine (FedAvg / FedAdam aggregation)
    # =========================================================================

    def combine(
        self,
        local_parameters: list,
        param_idx:        list,
        user_idx:         list,
        data_sizes:       list,
        fisher_scores:    list = None,
    ):
        """
        Aggregate local submodel updates back into global parameters.

        When fisher_scores is provided (per-client raw Fisher from this
        round's training), uses true FedFisher-style aggregation:

            W_global[c] = sum_i( F_i[c] * n_i * W_i[c] )
                        / sum_i( F_i[c] * n_i )

        F_i[c] is CLIENT-SPECIFIC — each client's own Fisher diagonal
        for channel c, reflecting how strongly that client's data
        activates channel c. Unlike global_fisher (same for all clients),
        per-client Fisher does NOT cancel in the ratio, so confident
        clients genuinely dominate less-confident clients for each channel.

        For IID: all clients have similar Fisher -> reduces to FedAvg.
        For non-IID: clients specialised on certain classes have high
        Fisher for channels those classes activate — they dominate those
        channels in aggregation, suppressing noise from clients whose
        classes do not use those channels.

        Uncovered positions are left unchanged (not zeroed).
        """
        if not local_parameters:
            return

        total_data = sum(data_sizes)
        if total_data == 0:
            total_data = len(local_parameters)
            data_sizes = [1] * len(local_parameters)

        # ── Rate-weighted aggregation for heterogeneous clients ────────────
        # Standard FedAvg: w_m = n_m / N_tot  (all clients equal weight)
        # Problem: type-d (rate=0.125, k=8) gets same weight as type-a (k=64)
        # despite 8× less model capacity and far lower update quality.
        #
        # Fix: w_m = (n_m × rate_m) / Σ(n_i × rate_i)
        # type-a (1.0): weight 24%  (vs 10% standard FedAvg)
        # type-d (0.125): weight 3%  (vs 10% standard FedAvg)
        #
        # Backward compatible: homogeneous (all same rate) →
        #   (n_m × r) / Σ(n_i × r) = n_m / N_tot  (identical to FedAvg)
        #
        # Works for ANY distribution (a1-b1-c3-d3-e2 etc.) automatically
        # because model_rate[uid] is per-client.
        _rates = [float(self.model_rate[user_idx[m]])
                  for m in range(len(local_parameters))]
        _rate_denom = sum(data_sizes[m] * _rates[m]
                          for m in range(len(local_parameters))) + 1e-10
        _use_rate_weight = (
            len(set(_rates)) > 1          # only for heterogeneous
            and cfg.get('use_rate_weighted_fedavg', True)
        )

        # Intervention B: use Fisher-weighted aggregation when available
        use_fisher_agg = bool(self.global_fisher)

        if self.use_fedadam:
            self.fedadam_t += 1
            bc1 = 1.0 - self.fedadam_beta1 ** self.fedadam_t
            bc2 = 1.0 - self.fedadam_beta2 ** self.fedadam_t

        for k, v in self.global_parameters.items():
            pt    = k.split('.')[-1]
            count = v.new_zeros(v.size(), dtype=torch.float32)
            tmp_v = v.new_zeros(v.size(), dtype=torch.float32)

            for m in range(len(local_parameters)):
                if k not in local_parameters[m]:
                    continue
                # Rate-weighted: large clients dominate; small clients suppressed
                if _use_rate_weight:
                    base_w = (data_sizes[m] * _rates[m]) / _rate_denom
                else:
                    base_w = data_sizes[m] / total_data
                if 'weight' in pt or 'bias' in pt:
                    if pt == 'weight' and v.dim() > 1:
                        indices = torch.meshgrid(
                            *param_idx[m][k], indexing='ij')

                        # FedFisher-style: use per-client Fisher when available
                        # F_i[c] is client-specific — does NOT cancel in ratio
                        use_perclient = (
                            fisher_scores is not None
                            and fisher_scores[m] is not None
                            and k in fisher_scores[m]
                        )
                        if use_perclient:
                            # True FedFisher aggregation:
                            # W_global[c] = Σ F_i[c]·n_i·W_i[c] / Σ F_i[c]·n_i
                            out_idx  = param_idx[m][k][0]        # (local_k,)
                            local_k  = out_idx.numel()
                            f_m      = (fisher_scores[m][k]
                                        .float().to(v.device))
                            # Reduce to per-output-channel scalar
                            fisher_w = (f_m.view(local_k, -1)
                                        .sum(dim=1)              # (local_k,)
                                        .clamp(min=1e-6)
                                        .view(-1, *([1] * (v.dim() - 1)))
                                        .expand_as(local_parameters[m][k]))
                            tmp_v[indices] += (
                                local_parameters[m][k] * fisher_w * base_w)
                            count[indices] += fisher_w * base_w
                        elif use_fisher_agg and k in self.global_fisher:
                            # Fallback: global Fisher (cancels -> FedAvg)
                            out_idx  = param_idx[m][k][0]
                            fisher_w = (self.global_fisher[k]
                                        .view(v.size(0), -1)
                                        .mean(dim=1)
                                        [out_idx]
                                        .clamp(min=1e-6)
                                        .view(-1, *([1] * (v.dim() - 1)))
                                        .expand_as(local_parameters[m][k]))
                            tmp_v[indices] += (
                                local_parameters[m][k] * fisher_w * base_w)
                            count[indices] += fisher_w * base_w
                        else:
                            tmp_v[indices] += local_parameters[m][k] * base_w
                            count[indices] += base_w
                    else:
                        idx = param_idx[m][k]
                        tmp_v[idx] += local_parameters[m][k] * base_w
                        count[idx] += base_w
                else:
                    # BN running statistics (running_mean, running_var,
                    # num_batches_tracked): only skip when freeze_bn_stats=True.
                    # For deep models (ResNet-18/CIFAR-10), averaging non-IID
                    # client BN stats produces biased global stats that degrade
                    # accuracy. For simple models (conv/MNIST), averaging is fine.
                    if cfg.get('freeze_bn_stats', False) and pt in (
                            'running_mean', 'running_var', 'num_batches_tracked'):
                        continue
                    tmp_v += local_parameters[m][k] * base_w
                    count += base_w

            mask = count > 0
            tmp_v[mask] = tmp_v[mask].div_(count[mask])

            if self.use_fedadam and mask.any():
                delta = tmp_v - v.float()
                self.fedadam_m[k][mask] = (
                    self.fedadam_beta1 * self.fedadam_m[k][mask]
                    + (1.0 - self.fedadam_beta1) * delta[mask])
                self.fedadam_v_sq[k][mask] = (
                    self.fedadam_beta2 * self.fedadam_v_sq[k][mask]
                    + (1.0 - self.fedadam_beta2) * delta[mask].pow(2))
                m_hat   = self.fedadam_m[k][mask] / bc1
                v_hat   = self.fedadam_v_sq[k][mask] / bc2
                v[mask] = (v.float()[mask]
                           + self.fedadam_eta * m_hat
                           / (v_hat.sqrt() + self.fedadam_tau)).to(v.dtype)
            else:
                v[mask] = tmp_v[mask].to(v.dtype)


    # =========================================================================
    # SCAFFOLD
    # =========================================================================

    def get_scaffold_correction(
        self, client_uid: int, param_idx_m: dict
    ) -> dict:
        if not self.use_scaffold:
            return {}
        if client_uid not in self.scaffold_c_i:
            self.scaffold_c_i[client_uid] = OrderedDict(
                {k: torch.zeros_like(v, dtype=torch.float32)
                 for k, v in self.global_parameters.items()})

        correction = OrderedDict()
        c   = self.scaffold_c
        c_i = self.scaffold_c_i[client_uid]
        for k in param_idx_m:
            if k not in c:
                continue
            pt = k.split('.')[-1]
            if pt == 'weight' and self.global_parameters[k].dim() > 1:
                idx     = torch.meshgrid(*param_idx_m[k], indexing='ij')
                corr_k  = (c[k] - c_i[k])[idx]
            else:
                corr_k  = (c[k] - c_i[k])[param_idx_m[k]]
            correction[k] = corr_k * self.scaffold_lr_scale
        return correction


    def update_scaffold(
        self,
        user_idx:             list,
        param_idx:            list,
        local_params_before:  list,
        local_params_after:   list,
        lr:                   float,
        local_steps_list:     list,
    ):
        if not self.use_scaffold:
            return
        n = len(user_idx)
        if n == 0 or lr <= 0:
            return
        if not isinstance(local_steps_list, (list, tuple)):
            local_steps_list = [int(local_steps_list)] * n

        delta_c = OrderedDict(
            {k: torch.zeros_like(v, dtype=torch.float32)
             for k, v in self.scaffold_c.items()})

        for m, uid in enumerate(user_idx):
            if local_params_before[m] is None or local_params_after[m] is None:
                continue
            steps = local_steps_list[m] if m < len(local_steps_list) else 1
            scale = 1.0 / (max(1, steps) * lr)

            if uid not in self.scaffold_c_i:
                self.scaffold_c_i[uid] = OrderedDict(
                    {k: torch.zeros_like(v, dtype=torch.float32)
                     for k, v in self.global_parameters.items()})

            c_i = self.scaffold_c_i[uid]
            c   = self.scaffold_c

            for k in param_idx[m]:
                if k not in c:
                    continue
                if k not in local_params_before[m] or k not in local_params_after[m]:
                    continue
                pt       = k.split('.')[-1]
                x_before = local_params_before[m][k].float()
                x_after  = local_params_after[m][k].float()

                if pt == 'weight' and self.global_parameters[k].dim() > 1:
                    indices   = torch.meshgrid(*param_idx[m][k], indexing='ij')
                    c_sl      = c[k][indices]
                    ci_sl     = c_i[k][indices]
                    ci_new    = ci_sl - c_sl + scale * (x_before - x_after).to(c_sl.device)
                    delta_c[k][indices] += (ci_new - ci_sl) / n
                    c_i[k][indices]      = ci_new
                else:
                    idx    = param_idx[m][k]
                    c_sl   = c[k][idx]
                    ci_sl  = c_i[k][idx]
                    ci_new = ci_sl - c_sl + scale * (x_before - x_after).to(c_sl.device)
                    delta_c[k][idx] += (ci_new - ci_sl) / n
                    c_i[k][idx]      = ci_new

        for k in self.scaffold_c:
            self.scaffold_c[k] += delta_c[k]