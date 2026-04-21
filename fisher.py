"""
fisher.py — Fisher Information utilities for CGFS Federated Learning.

Contains:
  - _normalise()       : min-max normalisation with NaN guard
  - CGFSDiagnostics    : round-level diagnostic logger (5 metrics → CSV)
  - FisherMixin        : mixin class providing all Fisher/CGFS channel
                         selection methods for the Federation class

Usage in fed.py:
    from fisher import FisherMixin, CGFSDiagnostics, _normalise
    class Federation(FisherMixin): ...
"""
from __future__ import annotations
import time
import numpy as np
import torch
from collections import OrderedDict, deque
from config import cfg

def _normalise(t: torch.Tensor) -> torch.Tensor:
    """Min-max normalise to [0, 1].  Returns ones if range < 1e-10.
    Also sanitises NaN/Inf before normalising — these can appear when
    Fisher gradients explode at the warmup→active transition.
    """
    # Replace NaN/Inf with 0 so they don't propagate into selection scores
    t = torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
    tmin, tmax = t.min(), t.max()
    if tmax - tmin > 1e-10:
        return (t - tmin) / (tmax - tmin)
    return torch.ones_like(t)




class CGFSDiagnostics:
    """
    Per-round diagnostics logger for CGFS federated learning.

    Measures five root-cause indicators every log_interval rounds and
    writes one CSV row per round to  output/diag/<model_tag>_cgfs_diag.csv

    Columns
    -------
    round           : federation round number
    epoch           : training epoch
    mode            : fisher_selection_mode ('window' / 'class')

    -- Metric 1: Channel coverage distribution --
    cov_entropy_mean   : mean Shannon entropy across layers [0,1]; 1=uniform
    cov_entropy_min    : worst-layer coverage entropy
    cov_frac_covered   : fraction of channels selected by ≥1 client this round

    -- Metric 2: Per-class Fisher signal quality --
    fisher_var_mean    : mean per-layer variance of global Fisher channel scores
                         high variance → peaked/biased Fisher signal
    fisher_var_max     : worst-layer Fisher variance
    class_fisher_skew  : mean JS-divergence between per-class Fisher distributions
                         high → classes pull toward very different channels

    -- Metric 3: Per-channel update frequency vs gradient magnitude --
    update_freq_entropy : entropy of per-channel update frequency [0,1]
    grad_conflict_score : fraction of updated channels where gradient directions
                          conflict across clients (dot-product < 0 for any pair)

    -- Metric 4: Global model weight drift --
    weight_drift_mean  : mean L2 norm of weight change after combine() per layer
    weight_drift_cv    : coefficient of variation of drift across layers
                         high CV → some layers changing much more than others

    -- Metric 5: Class representation per round --
    classes_present    : number of distinct classes in active client set
    class_coverage_frac: fraction of total classes represented (classes_present/N)
    min_class_samples  : smallest number of samples for any represented class
    """

    def __init__(self, model_tag: str, log_interval: int = 1):
        import os
        self.log_interval = log_interval
        self.model_tag    = model_tag
        out_dir = os.path.join('output', 'diag')
        os.makedirs(out_dir, exist_ok=True)
        self.csv_path = os.path.join(out_dir, f'{model_tag}_cgfs_diag.csv')

        # Internal state for metric 3 (gradient conflict) — populated by
        # record_pre_combine() and record_post_combine()
        self._params_before_combine: list = []
        self._params_after_combine:  list = []
        self._param_idx:             list = []
        self._global_params_snap:    OrderedDict = OrderedDict()

        # Write CSV header
        self._header_written = False
        self._columns = [
            'round', 'epoch', 'mode',
            # M1
            'cov_entropy_mean', 'cov_entropy_min', 'cov_frac_covered',
            # M2
            'fisher_var_mean', 'fisher_var_max', 'class_fisher_skew',
            # M3
            'update_freq_entropy', 'grad_conflict_score',
            # M4
            'weight_drift_mean', 'weight_drift_cv',
            # M5
            'classes_present', 'class_coverage_frac', 'min_class_samples',
        ]
        self._ensure_header()

    def _ensure_header(self):
        import os
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, 'w') as f:
                f.write(','.join(self._columns) + '\n')
            self._header_written = True

    # ── Snapshot hooks (called from train()) ──────────────────────────────────

    def snapshot_pre_combine(
        self,
        local_params_before: list,
        local_params_after:  list,
        param_idx:           list,
        global_parameters:   OrderedDict,
    ):
        """
        Store lightweight CPU snapshots needed for M3 and M4.

        Memory optimisations vs naive clone-all approach:
        - Only weight tensors with dim>1 are stored (skip bias/BN)
        - Stored as float32 CPU tensors immediately (no GPU retention)
        - Per-channel gradient SIGN stored instead of full gradient vector
          (sign is sufficient for conflict detection, uses C bytes not C*in*kH*kW)
        - Global params snapshot stored per-layer norm only for M4
          (drift = norm of difference, not full tensor difference)
        """
        # M3: store per-channel gradient signs for conflict detection
        # sign[c] = +1 if gradient pushes channel c positively, -1 otherwise
        # Two clients conflict on channel c if their signs differ
        self._grad_signs:  list = []   # per client: {layer: tensor[local_k]}
        self._out_indices: list = []   # per client: {layer: tensor[local_k]}

        for m in range(len(local_params_before)):
            if local_params_before[m] is None or local_params_after[m] is None:
                self._grad_signs.append(None)
                self._out_indices.append(None)
                continue
            signs_m:   dict = {}
            out_idx_m: dict = {}
            for k, v in global_parameters.items():
                pt = k.split('.')[-1]
                if pt != 'weight' or v.dim() <= 1:
                    continue
                if k not in local_params_before[m] or k not in local_params_after[m]:
                    continue
                pb = local_params_before[m][k].float().cpu()
                pa = local_params_after[m][k].float().cpu()
                g  = pb - pa                               # (local_k, in, kH, kW)
                # Reduce to per-channel sign: sum across all dims except output
                g_ch_sum  = g.view(g.size(0), -1).sum(dim=1)   # (local_k,)
                signs_m[k] = g_ch_sum.sign().byte()             # tiny: local_k bytes

                idx_val     = param_idx[m][k]
                out_idx_m[k] = (idx_val[0] if isinstance(idx_val, tuple)
                                else idx_val).cpu()
            self._grad_signs.append(signs_m)
            self._out_indices.append(out_idx_m)

        # M4: store per-layer L2 norm of global params BEFORE combine
        # Store norm not full tensor — saves orders of magnitude of memory
        self._global_norms_before: dict = {
            k: v.detach().float().cpu().norm().item()
            for k, v in global_parameters.items()
        }
        # Also store full snap for drift computation (needed for cv)
        # Use half precision to halve memory
        self._global_params_snap = OrderedDict(
            {k: v.detach().cpu().half()
             for k, v in global_parameters.items()
             if 'weight' in k.split('.')[-1] and v.dim() > 1})

        # Store param_idx reference (no copy needed — read-only)
        self._param_idx = param_idx

    def snapshot_post_combine(self, global_parameters: OrderedDict):
        """Store lightweight post-combine snapshot for M4 drift measurement."""
        self._global_params_post = OrderedDict(
            {k: v.detach().cpu().half()
             for k, v in global_parameters.items()
             if 'weight' in k.split('.')[-1] and v.dim() > 1})

    # ── Main logging entry point ───────────────────────────────────────────────

    def log(
        self,
        federation,          # Federation instance
        epoch:        int,
        user_idx:     list,
        label_split:  list,
        data_sizes:   list,
        round_selections: dict,   # {layer_key: [tensor, ...]} from this round
    ):
        """Compute all metrics and append one CSV row."""
        if federation.current_round % self.log_interval != 0:
            return

        row = {c: '' for c in self._columns}
        row['round'] = federation.current_round
        row['epoch'] = epoch
        row['mode']  = federation.fisher_selection_mode

        try:
            self._metric1_coverage(row, federation, round_selections)
        except Exception as e:
            row.update({'cov_entropy_mean': f'ERR:{e}',
                        'cov_entropy_min': '', 'cov_frac_covered': ''})

        try:
            self._metric2_fisher(row, federation)
        except Exception as e:
            row.update({'fisher_var_mean': f'ERR:{e}',
                        'fisher_var_max': '', 'class_fisher_skew': ''})

        try:
            self._metric3_gradient(row, federation)
        except Exception as e:
            row.update({'update_freq_entropy': f'ERR:{e}',
                        'grad_conflict_score': ''})

        try:
            self._metric4_drift(row, federation)
        except Exception as e:
            row.update({'weight_drift_mean': f'ERR:{e}',
                        'weight_drift_cv': ''})

        try:
            self._metric5_class_rep(row, user_idx, label_split, data_sizes,
                                    federation)
        except Exception as e:
            row.update({'classes_present': f'ERR:{e}',
                        'class_coverage_frac': '', 'min_class_samples': ''})

        with open(self.csv_path, 'a') as f:
            f.write(','.join(str(row[c]) for c in self._columns) + '\n')

        self._print_summary(row, federation)

    # ── Metric implementations ─────────────────────────────────────────────────

    def _metric1_coverage(self, row, federation, round_selections):
        """M1: channel coverage distribution."""
        # Coverage entropy from cumulative channel_counts
        entropies = []
        for k, counts in federation.channel_counts.items():
            if counts.sum() < 1e-8:
                entropies.append(1.0)
                continue
            prob    = counts / counts.sum()
            ent     = -(prob * torch.log(prob + 1e-8)).sum()
            max_ent = torch.log(torch.tensor(float(len(counts))) + 1e-10)
            entropies.append((ent / (max_ent + 1e-10)).item())

        row['cov_entropy_mean'] = f'{float(np.mean(entropies)):.4f}' \
            if entropies else '1.0000'
        row['cov_entropy_min']  = f'{float(np.min(entropies)):.4f}' \
            if entropies else '1.0000'

        # Fraction of channels covered by ≥1 client this round.
        # round_selections is only populated during CGFS rounds (post-warmup).
        # During warmup it is empty — report 0.0 clearly rather than hiding it.
        covered_fracs = []
        for k, sel_list in round_selections.items():
            if k not in federation.channel_counts or not sel_list:
                continue
            C       = federation.channel_counts[k].size(0)
            covered = torch.zeros(C, dtype=torch.bool)
            for idxs in sel_list:
                covered[idxs.cpu()] = True          # ensure CPU
            covered_fracs.append(covered.float().mean().item())

        if covered_fracs:
            row['cov_frac_covered'] = f'{float(np.mean(covered_fracs)):.4f}'
        else:
            # Warmup: CGFS not yet active — report as N/A so it is clear
            row['cov_frac_covered'] = 'warmup'

    def _metric2_fisher(self, row, federation):
        """M2: Fisher signal quality and class Fisher divergence."""
        variances = []
        for k, f in federation.global_fisher.items():
            if f.dim() <= 1 or f.abs().sum() < 1e-8:
                continue
            # Use mean (not sum) across spatial dims so the value is
            # independent of filter size and stays in [0,1] range.
            ch = f.view(f.size(0), -1).mean(dim=1).float().cpu()
            variances.append(ch.var().item())

        row['fisher_var_mean'] = f'{float(np.mean(variances)):.6f}' \
            if variances else '0.000000'
        row['fisher_var_max']  = f'{float(np.max(variances)):.6f}' \
            if variances else '0.000000'

        # JS-divergence between per-class Fisher distributions
        if not federation.class_fisher:
            row['class_fisher_skew'] = '0.0000'
            return

        js_divs = []
        layer_keys = [k for k in federation.global_fisher
                      if federation.global_fisher[k].dim() > 1][:3]

        for lk in layer_keys:
            class_dists = []
            for cls_id, layers in federation.class_fisher.items():
                if lk not in layers:
                    continue
                f  = layers[lk].float().cpu()
                ch = f.view(f.size(0), -1).mean(dim=1)   # mean, not sum
                ch = ch / (ch.sum() + 1e-8)
                class_dists.append(ch)

            if len(class_dists) < 2:
                continue

            pairs = []
            for i in range(len(class_dists)):
                for j in range(i + 1, len(class_dists)):
                    p, q = class_dists[i], class_dists[j]
                    m    = 0.5 * (p + q)
                    kl_pm = (p * torch.log(p / (m + 1e-8) + 1e-8)).sum()
                    kl_qm = (q * torch.log(q / (m + 1e-8) + 1e-8)).sum()
                    js    = (0.5 * kl_pm + 0.5 * kl_qm).item()
                    pairs.append(max(0.0, js))
            if pairs:
                js_divs.append(float(np.mean(pairs)))

        row['class_fisher_skew'] = f'{float(np.mean(js_divs)):.4f}' \
            if js_divs else '0.0000'

    def _metric3_gradient(self, row, federation):
        """M3: update frequency entropy and gradient conflict score.

        Uses per-channel gradient SIGN (not full vector) for conflict detection.
        Two clients conflict on a channel if their gradient signs differ.
        This is memory-efficient (C bytes per client vs C*in*kH*kW) and
        sufficient to detect the directional conflict causing accuracy collapse.
        """
        if not self._grad_signs or not any(
                s is not None for s in self._grad_signs):
            row['update_freq_entropy'] = ''
            row['grad_conflict_score'] = ''
            return

        # Per-layer accumulators: channel → list of signs from each client
        layer_keys = [k for k in federation.global_parameters
                      if federation.global_parameters[k].dim() > 1
                      and 'weight' in k.split('.')[-1]]

        update_counts: dict = {k: torch.zeros(
            federation.global_parameters[k].size(0)) for k in layer_keys}
        # ch_signs[layer][channel] = list of int signs (+1/-1/0)
        ch_signs: dict = {k: {} for k in layer_keys}

        for m, signs_m in enumerate(self._grad_signs):
            if signs_m is None:
                continue
            out_idx_m = self._out_indices[m]
            for k in layer_keys:
                if k not in signs_m or k not in out_idx_m:
                    continue
                out_idx = out_idx_m[k]          # (local_k,) CPU
                signs   = signs_m[k].long()     # (local_k,)
                # Update frequency count
                update_counts[k][out_idx] += (signs.abs() > 0).float()
                # Accumulate signs per channel
                for local_i, ch in enumerate(out_idx.tolist()):
                    ch_signs[k].setdefault(ch, []).append(
                        signs[local_i].item())

        # M3a: update frequency entropy
        freq_entropies = []
        for k, cnt in update_counts.items():
            if cnt.sum() < 1e-8:
                freq_entropies.append(0.0)
                continue
            prob    = cnt / (cnt.sum() + 1e-8)
            ent     = -(prob * torch.log(prob + 1e-8)).sum()
            max_ent = torch.log(torch.tensor(float(len(cnt))) + 1e-10)
            freq_entropies.append((ent / (max_ent + 1e-10)).item())

        row['update_freq_entropy'] = f'{float(np.mean(freq_entropies)):.4f}' \
            if freq_entropies else '0.0000'

        # M3b: gradient conflict score
        # A channel conflicts if it has both +1 and -1 signs across clients
        # (i.e. some clients push it up, others push it down)
        conflict_count = 0
        total_shared   = 0

        for k, ch_dict in ch_signs.items():
            for ch, signs in ch_dict.items():
                if len(signs) < 2:
                    continue
                total_shared += 1
                has_pos = any(s > 0 for s in signs)
                has_neg = any(s < 0 for s in signs)
                if has_pos and has_neg:
                    conflict_count += 1

        row['grad_conflict_score'] = \
            f'{conflict_count / max(total_shared, 1):.4f}'

        # Free memory immediately after use
        self._grad_signs  = []
        self._out_indices = []

    def _metric4_drift(self, row, federation):
        """M4: per-layer weight drift after combine()."""
        if not hasattr(self, '_global_params_post') or not self._global_params_snap:
            row['weight_drift_mean'] = ''
            row['weight_drift_cv']   = ''
            return

        drifts = []
        for k in self._global_params_snap:
            if k not in self._global_params_post:
                continue
            # Use float32 for the subtraction to avoid half-precision overflow
            before = self._global_params_snap[k].float()
            after  = self._global_params_post[k].float()
            drift  = (after - before).norm().item()
            drifts.append(drift)

        # Free immediately — largest memory consumers in the diagnostics
        self._global_params_snap = OrderedDict()
        self._global_params_post = OrderedDict()

        if not drifts:
            row['weight_drift_mean'] = '0.0000'
            row['weight_drift_cv']   = '0.0000'
            return

        mean_d = float(np.mean(drifts))
        std_d  = float(np.std(drifts))
        row['weight_drift_mean'] = f'{mean_d:.6f}'
        row['weight_drift_cv']   = f'{std_d / (mean_d + 1e-8):.4f}'

    def _metric5_class_rep(self, row, user_idx, label_split,
                           data_sizes, federation):
        """M5: class representation in active client set this round."""
        num_classes  = federation.num_classes
        class_counts: dict = {}

        for m, uid in enumerate(user_idx):
            labels = label_split[uid]
            if hasattr(labels, 'tolist'):
                labels = labels.tolist()
            for lbl in labels:
                class_counts[int(lbl)] = class_counts.get(int(lbl), 0) + 1

        present = len(class_counts)
        row['classes_present']    = present
        row['class_coverage_frac'] = f'{present / max(num_classes, 1):.4f}'
        row['min_class_samples']  = (min(class_counts.values())
                                     if class_counts else 0)

    # ── Console summary ────────────────────────────────────────────────────────

    def _print_summary(self, row, federation):
        """Print a concise one-line diagnostic summary to stdout."""
        print(
            f'  [DIAG r{row["round"]:>4}]'
            f'  cov_ent={row["cov_entropy_mean"]} (min={row["cov_entropy_min"]})'
            f'  covered={row["cov_frac_covered"]}'
            f'  fisher_var={row["fisher_var_mean"]}'
            f'  class_skew={row["class_fisher_skew"]}'
            f'  grad_conflict={row["grad_conflict_score"]}'
            f'  drift={row["weight_drift_mean"]} (cv={row["weight_drift_cv"]})'
            f'  classes={row["classes_present"]}/{federation.num_classes}'
        )


# ─────────────────────────────────────────────────────────────────────────────
# Federation
# ─────────────────────────────────────────────────────────────────────────────



# =============================================================================
# Fisher Mixin — all Fisher/CGFS selection methods
# Mixed into Federation via inheritance: class Federation(FisherMixin)
# =============================================================================

class FisherMixin:
    """
    Mixin providing Fisher-based channel selection (CGFS) for Federation.

    Methods
    -------
    _ch_fisher          : reduce Fisher tensor to per-channel scores
    _cgfs_select        : core CGFS selection with coverage guarantee
    _best_contiguous_window : find best window with diversity penalty
    _select_output_idx  : public dispatcher (gap Fisher / global / rolling)
    _client_class_fisher: blended class+global Fisher for non-IID
    _rolling_output_idx : FedRolex rolling baseline
    update_fisher_scores: EMA update of global Fisher
    update_class_fisher_scores: EMA update of per-class Fisher
    get_fisher_statistics: diagnostic stats
    log_metrics         : log Fisher timing to logger
    """

    # =========================================================================
    # Fisher quality helpers
    # =========================================================================

    def _ch_fisher(self, fisher_tensor: torch.Tensor,
                   output_size: int, device: torch.device) -> torch.Tensor:
        """Reduce a full-shape Fisher tensor to a per-output-channel 1-D score
        vector of length output_size, normalised to [0,1].
        Returns ones (uniform) if Fisher is zero or contains only NaN/Inf."""
        # Sanitise before any computation — NaN/Inf from gradient explosion
        # at the warmup→active boundary trigger CUDA device-side asserts
        fisher_tensor = torch.nan_to_num(
            fisher_tensor, nan=0.0, posinf=0.0, neginf=0.0)
        if fisher_tensor.abs().sum() < 1e-8:
            return torch.ones(output_size, device=device)
        ch = fisher_tensor.view(output_size, -1).sum(dim=1).to(device)
        return _normalise(ch)


    # =========================================================================
    # Core selection: Coverage-Guaranteed Fisher Selection (CGFS)
    # =========================================================================

    def _cgfs_select(
        self,
        layer_key:     str,
        output_size:   int,
        k:             int,
        fisher_ch:     torch.Tensor,    # [output_size], normalised [0,1]
        client_uid:    int,
        client_rank:   int,
        num_clients:   int,
        device:        torch.device,
        round_covered: dict = None,     # {layer_key: set(int)} — A1
    ) -> torch.Tensor:
        """
        Select k output channels using Coverage-Guaranteed Fisher Selection.

        Coverage constraint
        -------------------
        A channel is "in debt" if its cumulative selection count is strictly
        below the rolling expected count (uniform coverage baseline).

            threshold(layer) = (N·k / C) · eff_rounds · tolerance · (C / C_max)

        The (C / C_max) factor normalises per-layer thresholds so early conv
        layers (small C) are not over-penalised relative to later layers (C1).

        Selection rule
        --------------
        1. Identify debt channels D = {c : count[c] < threshold}.
           Channels already covered by earlier clients THIS round have their
           effective count boosted so they are deprioritised in favour of
           genuinely uncovered channels (A1 prospective tracking).
        2. Rank D by Fisher × (1 / count) — starvation severity weighted by
           importance, so severely starved channels are prioritised even when
           their Fisher score is moderate (C3).
        3. Mandatory fill: up to k debt channels.
        4. Remainder fill: remaining slots from non-debt channels by Fisher.
        5. Contiguity preference: prefer a contiguous window ONLY when it
           covers ≥ 50% of mandatory channels; otherwise use candidates
           directly so debt repayment is never overridden (A4).

        Returns sorted indices of length k.
        """
        counts = self.channel_counts.get(layer_key)

        # ── C1: per-layer threshold normalisation ─────────────────────────────
        # Compute C_max across all tracked layers so early layers (small C) are
        # not over-penalised relative to deeper layers.
        c_max = max(
            (v.size(0) for v in self.channel_counts.values()), default=output_size)

        # ── Compute debt threshold ─────────────────────────────────────────────
        if counts is not None and counts.sum() > 1e-8:
            frac       = (num_clients * k) / max(output_size, 1)
            eff_rounds = 1.0 / (1.0 - self.coverage_decay + 1e-10)
            layer_norm = output_size / max(c_max, 1)          # C1 normalisation
            threshold  = (frac
                          * min(eff_rounds, self.current_round)
                          * cfg.get('coverage_tolerance', 0.5)
                          * layer_norm)
            threshold  = max(threshold, 0.1)

            c = counts.to(device)

            # ── A1: boost effective count for channels already covered ─────────
            # Channels selected by an earlier client this round are treated as
            # if their count is already at threshold so this client is steered
            # toward genuinely uncovered channels.
            if round_covered is not None and layer_key in round_covered:
                already = round_covered[layer_key]
                if already:
                    c = c.clone()
                    already_t = torch.tensor(
                        sorted(already), dtype=torch.long, device=device)
                    # Boost to threshold so they are no longer in debt for this client
                    c[already_t] = torch.clamp(c[already_t], min=threshold)

            debt_mask = c < threshold
        else:
            # No counts yet → all channels in debt → uniform spread
            debt_mask = torch.ones(output_size, dtype=torch.bool, device=device)
            c         = torch.zeros(output_size, device=device)

        debt_idx    = debt_mask.nonzero(as_tuple=False).squeeze(1)
        nondebt_idx = (~debt_mask).nonzero(as_tuple=False).squeeze(1)
        n_debt      = debt_idx.numel()

        # ── Phase 1: rank debt channels by Fisher × (1/count)  [C3] ──────────
        # This prioritises both high-Fisher AND severely-starved channels,
        # rather than Fisher alone which could still favour easy-to-reach
        # channels that happen to have slightly higher Fisher scores.
        if n_debt > 0:
            inv_count    = 1.0 / (c[debt_idx] + 1e-3)     # starvation severity
            priority     = fisher_ch[debt_idx] * inv_count
            debt_order   = torch.argsort(priority, descending=True)
            debt_ranked  = debt_idx[debt_order]
        else:
            debt_ranked = torch.tensor([], dtype=torch.long, device=device)

        # ── Phase 2: rank non-debt channels by Fisher ─────────────────────────
        if nondebt_idx.numel() > 0:
            nd_order  = torch.argsort(fisher_ch[nondebt_idx], descending=True)
            nd_ranked = nondebt_idx[nd_order]
        else:
            nd_ranked = torch.tensor([], dtype=torch.long, device=device)

        # ── Combine: debt-first, then non-debt ────────────────────────────────
        mandatory  = debt_ranked[:k]
        n_mand     = mandatory.numel()
        remainder  = nd_ranked[:k - n_mand]
        candidates = torch.cat([mandatory, remainder])

        if candidates.numel() < k:
            # Edge case guard — fill with top-Fisher channels
            candidates = torch.argsort(fisher_ch, descending=True)[:k]

        # ── A4: contiguity preference with ramped mandatory enforcement ──────────
        # At Fisher activation (round = fisher_warmup_rounds), warmup counts are
        # perfectly uniform so almost all channels Fisher dislikes are "in debt",
        # creating a huge mandatory set no window can cover 50% of — causing
        # scattered masks for many clients.
        #
        # Fix 2: ramp the mandatory coverage threshold from 10% → 50% over the
        # first 20 post-warmup rounds.  This gives the Fisher signal and coverage
        # counts time to settle before enforcing the full 50% threshold.
        mandatory_set = set(mandatory.tolist())

        rounds_since_warmup  = max(0, self.current_round - self.fisher_warmup_rounds)
        ramp_rounds          = max(1, int(cfg.get('a4_ramp_rounds', 20)))
        ramp_frac            = min(1.0, rounds_since_warmup / ramp_rounds)
        mand_threshold_frac  = 0.10 + 0.40 * ramp_frac   # 10% → 50%

        best_start = self._best_contiguous_window(
            fisher_ch, output_size, k,
            mandatory_set, client_uid, client_rank, num_clients, device,
            layer_key, round_covered=round_covered,          # Fix 1
        )

        window_idx   = (torch.arange(k, device=device) + best_start) % output_size
        window_set   = set(window_idx.tolist())
        mand_covered = len(mandatory_set & window_set)
        mand_needed  = max(1, int(np.ceil(
            len(mandatory_set) * mand_threshold_frac)))      # Fix 2

        if len(mandatory_set) > 0 and mand_covered < mand_needed:
            out_idx = candidates      # debt repayment takes priority
        else:
            out_idx = window_idx      # contiguous window is fine

        return out_idx.sort()[0]


    def _best_contiguous_window(
        self,
        fisher_ch:     torch.Tensor,
        output_size:   int,
        k:             int,
        mandatory:     set,
        client_uid:    int,
        client_rank:   int,
        num_clients:   int,
        device:        torch.device,
        layer_key:     str,
        round_covered: dict = None,     # Fix 1: channels already selected this round
    ) -> int:
        """
        Find the start index of the contiguous window of length k that
        maximises a combined score:

            score = λ·mandatory_coverage
                  + (1−λ)·Fisher_sum
                  − γ·intra_round_overlap          [Fix 1]

        λ (coverage_weight) decays from 1.0 → 0.3 over training.
        γ (diversity_weight) penalises overlap with channels already
          selected by earlier clients this round, discouraging 4/5
          clients from collapsing to the same j_hat.

        Also enforces rotation history to prevent exact window repeats.
        """
        # λ: coverage priority high early, floors at 0.3
        progress        = min(1.0, self.current_round / max(1, self.total_rounds))
        coverage_weight = max(0.3, 1.0 - progress * 2.0)

        # Circular window Fisher sums
        padded   = torch.cat([fisher_ch, fisher_ch[:k - 1]])
        cumsum   = torch.cumsum(padded, dim=0)
        fish_sum = cumsum[k - 1:] - torch.cat(
            [torch.zeros(1, device=device), cumsum[:output_size - 1]])

        # Mandatory coverage per window (circular)
        if mandatory and coverage_weight > 1e-4:
            mand_t      = torch.zeros(output_size, device=device)
            for c in mandatory:
                mand_t[c] = 1.0
            mand_pad    = torch.cat([mand_t, mand_t[:k - 1]])
            mand_cumsum = torch.cumsum(mand_pad, dim=0)
            mand_sum    = mand_cumsum[k - 1:] - torch.cat(
                [torch.zeros(1, device=device), mand_cumsum[:output_size - 1]])
            mand_norm   = mand_sum / max(1, len(mandatory))
        else:
            mand_norm = torch.zeros(output_size, device=device)

        # ── Fix 1: Intra-round diversity penalty ─────────────────────────────
        # Penalise windows that heavily overlap with channels already chosen
        # by earlier clients this round.  This directly prevents 4/5 clients
        # from collapsing to the same j_hat when Fisher has a sharp peak.
        #
        # diversity_weight: how strongly to penalise overlap.
        # 0.5 means overlap penalty can offset up to 50% of Fisher score.
        # Only applied after Fisher activates (no effect during warmup).
        diversity_weight = cfg.get('diversity_penalty_weight', 0.5)
        already_covered  = (round_covered.get(layer_key, set())
                            if round_covered is not None else set())

        if already_covered and diversity_weight > 0:
            oc_t      = torch.zeros(output_size, device=device)
            for c in already_covered:
                if c < output_size:
                    oc_t[c] = 1.0
            oc_pad    = torch.cat([oc_t, oc_t[:k - 1]])
            oc_cumsum = torch.cumsum(oc_pad, dim=0)
            oc_sum    = oc_cumsum[k - 1:] - torch.cat(
                [torch.zeros(1, device=device), oc_cumsum[:output_size - 1]])
            # Normalise by k so penalty is in [0, 1] regardless of window size
            overlap_norm = oc_sum / max(1, k)
        else:
            overlap_norm = torch.zeros(output_size, device=device)

        # Combined score: Fisher + coverage − diversity_penalty
        score = (coverage_weight * mand_norm
                 + (1.0 - coverage_weight) * fish_sum
                 - diversity_weight * overlap_norm)

        # ── Partition: continuous stride rotation ──────────────────────────────
        # GOAL: every channel position is visited uniformly over time,
        #       with NO spike at C//2 and NO even/odd ownership pattern.
        #
        # PREVIOUS ATTEMPTS:
        #   v1: partition_size=k → only 2 slots (left/right half) → even/odd bias
        #   v2: search_size=8 → 8 discrete slots → better, but spike at C//2
        #       persists because channels near slot boundaries are always in-window
        #
        # ROOT CAUSE OF SPIKE:
        #   Snapping partition_start to discrete multiples of search_size means
        #   channel C//2 sits at the boundary of multiple slots and is covered
        #   by more windows than other channels → the visible midpoint spike.
        #
        # FIX: continuous stride — partition_start advances by exactly 1 channel
        #      per round, giving smooth, uniform coverage with no boundary effects.
        #
        #   stride = C // N  (e.g. 6 for C=64, N=10)
        #   Each client gets a unique base offset: client_uid * stride
        #   Each round advances by 1: + current_round
        #   partition_start = (client_uid * stride + current_round) % C
        #
        #   Over C rounds, every position 0..C-1 is visited exactly once per client.
        #   Across N clients at any round, starts are spread C//N apart → uniform.
        #   No discrete slots → no boundary effects → no spike.
        num_all_clients = int(cfg.get('num_users', num_clients))
        stride          = max(1, output_size // num_all_clients)
        partition_start = (client_uid * stride + self.current_round) % output_size
        partition_size  = k
        part_idx        = (torch.arange(partition_size, device=device)
                           + partition_start) % output_size

        part_scores = score[part_idx]
        order       = torch.argsort(part_scores, descending=True)
        ranked      = part_idx[order].tolist()

        # ── Rotation history: avoid exact repeat of last N windows ────────────
        hist_key = (client_uid, layer_key)
        if hist_key not in self.window_history:
            self.window_history[hist_key] = deque(
                maxlen=max(1, self.rotation_interval))
        blocked = set(self.window_history[hist_key])

        chosen = None
        for s in ranked:
            if s not in blocked:
                chosen = s
                break
        if chosen is None:
            chosen = ranked[0]

        self.window_history[hist_key].append(chosen)
        return chosen


    # =========================================================================
    # Public channel-selection dispatcher
    # =========================================================================

    def _select_output_idx(
        self,
        layer_key:         str,
        output_size:       int,
        local_output_size: int,
        client_uid:        int,
        client_rank:       int,
        num_clients:       int,
        device:            torch.device,
        round_covered:     dict = None,
    ) -> torch.Tensor:
        """
        Select local_output_size output channels for one client, one layer.
        Dispatches to CGFS using global or class-conditioned (blended) Fisher.
        Falls back to FedRolex rolling during warmup or if Fisher is absent.

        round_covered[layer_key] is the set of channels already selected by
        earlier clients this round; used to boost debt for already-covered
        channels so this client is steered toward uncovered ones (A1).
        """
        k = local_output_size

        # ── Fisher availability check ─────────────────────────────────────────
        fisher_ready = (
            self.current_round >= self.fisher_warmup_rounds
            and self.global_fisher[layer_key].abs().sum() > 1e-6
        )

        if not fisher_ready:
            return self._rolling_output_idx(
                layer_key, output_size, k, client_rank, num_clients, device)

        # ── Get per-channel Fisher score ──────────────────────────────────────
        # Gap Fisher for non-IID (class mode):
        #
        # Current Fisher (local): peaks at channels most useful for THIS
        # client's local classes. Selecting these causes class-specialisation
        # and collapses global accuracy to ~18%.
        #
        # Gap Fisher: global_ch - local_ch, clamped to ≥ 0.
        # Measures channels where the GLOBAL model needs training but THIS
        # client is neglecting. Client 0 (classes 0,1) has high gap score
        # on channels for classes 2-9 -> it fills that gap instead of
        # reinforcing what it already knows.
        #
        # IID fallback: when global_ch ≈ local_ch the gap is near zero,
        # so the blend falls back toward rolling -> IID result unchanged.
        #
        # Blend with rolling:
        #   final = α·gap + (1-α)·rolling
        #   α=0: pure FedRolex (safe baseline)
        #   α=0.5: half gap Fisher (target for non-IID)
        #   α=1: pure gap Fisher (maximum Fisher guidance)

        if self.fisher_selection_mode == 'class':
            # Global channel scores — what the model needs globally
            global_ch = self._ch_fisher(
                self.global_fisher[layer_key], output_size, device)  # [C]

            # Local channel scores — what this client already knows
            local_tensor = self._client_class_fisher(
                layer_key, output_size, client_uid, device)
            local_ch = self._ch_fisher(local_tensor, output_size, device)  # [C]

            # Gap = what the global model needs that this client is neglecting
            gap_ch = torch.clamp(global_ch - local_ch, min=0.0)
            gap_ch = _normalise(gap_ch)   # [C] in [0,1]

            # Rolling baseline — guarantees cross-class exposure over rounds
            rolling_idx = self._rolling_output_idx(
                layer_key, output_size, k, client_rank, num_clients, device)
            rolling_ch  = torch.zeros(output_size, device=device)
            rolling_ch[rolling_idx] = 1.0   # binary: 1 where rolling selects

            # Blend: α controls how much Gap Fisher biases the rotation
            # Intervention C: ramp alpha from 0 -> target over first
            # 100 post-warmup rounds so early instability is avoided.
            # At round fisher_warmup_rounds: alpha=0 (pure rolling)
            # At round fisher_warmup_rounds+100: alpha=gap_fisher_alpha (full)
            alpha_target  = cfg.get('gap_fisher_alpha', 0.5)
            ramp_rounds   = max(1, cfg.get('gap_alpha_ramp_rounds', 100))
            rounds_past_w = max(0, self.current_round - self.fisher_warmup_rounds)
            alpha         = min(alpha_target,
                                alpha_target * rounds_past_w / ramp_rounds)

            # All clients receive full gap Fisher — rate-weighted FedAvg
            # (in combine()) limits the damage from small-client updates
            # to their proportional weight (e.g. 1.6% for type-e).
            # Per-client FedProx mu constrains drift.
            # Silencing Fisher for small clients removes the game-changer
            # for 60-80% of clients in heterogeneous settings.
            fisher_ch = alpha * gap_ch + (1.0 - alpha) * rolling_ch
            fisher_ch = _normalise(fisher_ch)

        else:
            # IID / window mode: use global Fisher directly (unchanged)
            fisher_tensor = self.global_fisher[layer_key]
            fisher_ch = self._ch_fisher(fisher_tensor, output_size, device)

        # ── CGFS selection ────────────────────────────────────────────────────
        return self._cgfs_select(
            layer_key, output_size, k,
            fisher_ch, client_uid, client_rank, num_clients, device,
            round_covered=round_covered,
        )


    # =========================================================================
    # Class-conditioned Fisher (non-IID)
    # =========================================================================

    def _client_class_fisher(
        self, layer_key: str, output_size: int,
        client_uid: int, device: torch.device,
    ) -> torch.Tensor:
        """
        Blended Fisher for non-IID channel selection.

        Effective Fisher = α·class_fisher + (1−α)·global_fisher,  then
        floored at  floor_frac × mean(global_fisher)  per channel.

        Design rationale
        ----------------
        Pure class Fisher (α=1) creates sustained blind spots: channels
        important for classes absent from a client's data score zero and
        are never selected → they freeze → global accuracy collapses.

        Blending (α<1) ensures every client retains a minimum pull toward
        globally important channels.  The floor provides a hard safety net
        so no channel can score zero regardless of class distribution.

        Falls back to global Fisher if class Fisher has not yet been
        accumulated for this client's classes.
        """
        # ── Resolve global Fisher channel scores ──────────────────────────────
        gf_tensor = self.global_fisher[layer_key]
        gf_ch     = self._ch_fisher(gf_tensor, output_size, device)  # [C], [0,1]

        # ── If class Fisher not yet available, return global Fisher directly ──
        if not self.class_fisher:
            return gf_tensor

        # ── Build client class-frequency weights ──────────────────────────────
        client_labels = self.label_split[client_uid]
        if hasattr(client_labels, 'tolist'):
            client_labels = client_labels.tolist()

        label_counts: dict = {}
        for lbl in client_labels:
            label_counts[lbl] = label_counts.get(lbl, 0) + 1
        total = sum(label_counts.values()) + 1e-8

        # ── Weighted sum of per-class Fisher channel scores ───────────────────
        v_shape    = self.global_fisher[layer_key].shape
        cls_ch     = torch.zeros(output_size, dtype=torch.float32, device=device)
        weight_sum = 0.0

        for cls_id, cnt in label_counts.items():
            w = cnt / total
            if cls_id in self.class_fisher and layer_key in self.class_fisher[cls_id]:
                cf = self.class_fisher[cls_id][layer_key].to(device)
                # Reduce to per-channel 1-D scores (already normalised [0,1])
                cf_ch      = cf.view(output_size, -1).sum(dim=1) if cf.dim() > 1 \
                             else cf.flatten()[:output_size]
                cf_ch      = _normalise(cf_ch)
                cls_ch    += w * cf_ch
                weight_sum += w

        if weight_sum < 1e-8:
            # No class Fisher available for this client's classes → use global
            return gf_tensor

        # Normalise the accumulated class channel scores to [0,1]
        cls_ch = _normalise(cls_ch)

        # ── Blend: α·class + (1−α)·global ────────────────────────────────────
        alpha   = self.class_blend_alpha
        blended = alpha * cls_ch + (1.0 - alpha) * gf_ch   # [C]

        # ── Global floor: prevent any channel scoring below the floor ─────────
        floor_val = self.global_floor_frac * gf_ch.mean()
        blended   = torch.clamp(blended, min=floor_val.item())

        # ── Sanitise before GPU broadcast — NaN here triggers CUDA assert ──────
        blended = torch.nan_to_num(blended, nan=0.0, posinf=0.0, neginf=0.0)
        if blended.abs().sum() < 1e-8:
            return gf_tensor   # fallback: use global Fisher unchanged

        # ── Re-normalise to [0,1] and broadcast to full parameter shape ────────
        blended_norm = _normalise(blended)                            # [C]
        blended_full = blended_norm.view(
            -1, *([1] * (len(v_shape) - 1))).expand(v_shape).clone()
        return blended_full


    # =========================================================================
    # FedRolex rolling baseline (used during warmup)
    # =========================================================================

    def _rolling_output_idx(
        self,
        layer_key:        str,
        output_size:      int,
        local_output_size: int,
        client_rank:      int,
        num_clients:      int,
        device:           torch.device,
    ) -> torch.Tensor:
        k           = local_output_size
        scaler_rate = k / max(1, output_size)
        round_step  = max(1, output_size // max(1, num_clients))
        c_off       = int(output_size * scaler_rate * client_rank / max(1, num_clients))
        r_off       = (self.current_round - 1) * round_step
        j_hat       = (c_off + r_off) % output_size
        idx         = torch.arange(output_size, device=device)
        idx         = torch.roll(idx, -j_hat, -1)
        return idx[:k]


    # =========================================================================
    # Fisher aggregation — global
    # =========================================================================

    def update_fisher_scores(
        self,
        user_idx:      list,
        fisher_scores: list,
        param_idx:     list,
        data_sizes:    list,
    ):
        """
        Aggregate per-client Fisher diagonals into the global Fisher EMA.

        Key design decisions
        --------------------
        1. Normalise EACH CLIENT's per-channel Fisher to [0,1] BEFORE
           data-size-weighted averaging.  Without this, clients with larger
           datasets dominate the global Fisher signal disproportionately,
           making it biased toward their class distribution (D2).
        2. Channels NOT selected this round retain their previous EMA value
           (no zeroing — absence of signal ≠ unimportant).
        3. After EMA, re-normalise the raw EMA to [0,1] for selection use.
        """
        t0 = time.time()
        if not fisher_scores or not any(s is not None for s in fisher_scores):
            return

        # All clients contribute to global_fisher EMA.
        # global_fisher represents the true global channel importance
        # across ALL model sizes — not biased toward large clients.
        # The gap = f_global - f_local then correctly reflects each
        # client's individual deficit relative to the true global need.
        # D2: uniform weight so no single client's class distribution dominates.
        large_uids = list(range(len(user_idx)))   # all clients
        n_valid    = sum(1 for s in fisher_scores if s is not None)
        client_w   = 1.0 / max(n_valid, 1)

        for k, v in self.global_parameters.items():
            pt      = k.split('.')[-1]
            tmp_raw = torch.zeros_like(v, dtype=torch.float32)
            count   = torch.zeros_like(v, dtype=torch.float32)

            for m, uid in enumerate(user_idx):
                if fisher_scores[m] is None or k not in fisher_scores[m]:
                    continue
                f_m_raw = fisher_scores[m][k].float().to(v.device)

                if pt == 'weight' and v.dim() > 1:
                    local_k    = f_m_raw.size(0)
                    f_m_ch     = f_m_raw.view(local_k, -1).sum(dim=1)  # (local_k,)
                    f_m_ch     = _normalise(f_m_ch)                     # D2: per-client normalise

                    out_idx    = param_idx[m][k][0]                     # (local_k,)
                    f_m_global = torch.zeros(v.size(0), device=v.device)
                    f_m_global[out_idx] = f_m_ch

                    f_m_full            = f_m_global.view(
                        -1, *([1] * (v.dim() - 1))).expand_as(v)
                    indices             = torch.meshgrid(
                        *param_idx[m][k], indexing='ij')
                    tmp_raw[indices]   += f_m_full[indices] * client_w
                    count[indices]     += client_w

                elif pt in ('weight', 'bias'):
                    f_m     = _normalise(f_m_raw.flatten())             # D2: per-client normalise
                    idx     = param_idx[m][k]
                    tmp_raw[idx] += f_m[:len(idx)] * client_w
                    count[idx]   += client_w
                else:
                    tmp_raw += f_m_raw * client_w
                    count   += client_w

            mask = count > 1e-10
            if mask.any():
                new_val        = torch.zeros_like(tmp_raw)
                new_val[mask]  = tmp_raw[mask] / count[mask]
                # Sanitise before EMA — exploding client gradients produce NaN/Inf
                new_val = torch.nan_to_num(new_val, nan=0.0, posinf=0.0, neginf=0.0)

                alpha = self.fisher_ema_alpha
                self.global_fisher_raw[k] = (
                    alpha       * self.global_fisher_raw[k]
                    + (1.0 - alpha) * new_val
                )
                # Sanitise EMA accumulator itself in case of legacy NaN
                self.global_fisher_raw[k] = torch.nan_to_num(
                    self.global_fisher_raw[k], nan=0.0, posinf=0.0, neginf=0.0)

                raw = self.global_fisher_raw[k]
                if v.dim() > 1:
                    ch_scores         = raw.view(raw.size(0), -1).sum(dim=1)  # (C,)
                    norm_ch           = _normalise(ch_scores)
                    self.global_fisher[k] = norm_ch.view(
                        -1, *([1] * (v.dim() - 1))).expand_as(v).clone()
                else:
                    norm_ch               = _normalise(raw.flatten())
                    self.global_fisher[k] = norm_ch.clone()

        self.fisher_metrics['fisher_update_time'].append(time.time() - t0)


    # =========================================================================
    # Per-class Fisher aggregation (non-IID)
    # =========================================================================

    def update_class_fisher_scores(
        self,
        user_idx:         list,
        fisher_scores:    list,
        param_idx:        list,
        data_sizes:       list,
        label_splits:     list,
        per_class_fisher: list = None,
    ):
        """
        Accumulate per-class Fisher from either true per-class backward passes
        (per_class_fisher not None) or approximated from global Fisher
        proportionally weighted by class frequency.
        Only runs when fisher_selection_mode == 'class'.

        C2: Skips accumulation until current_round ≥ class Fisher warmup
            (= global warmup × class_fisher_warmup_mult) so noisy early
            per-class estimates do not lock in bad selection biases.

        C5: EMA alpha is warmed up from 0.5 → class_fisher_ema_alpha over
            the first third of training after class Fisher activates.  This
            prevents noisy early-round Fisher estimates from persisting in
            the EMA for the entire run.
        """
        if self.fisher_selection_mode != 'class':
            return
        if not fisher_scores or not any(fisher_scores):
            return

        # C2: delay class Fisher until signal is reliable
        class_warmup = int(
            self.fisher_warmup_rounds * self.class_fisher_warmup_mult)
        if self.current_round < class_warmup:
            return

        has_true = (per_class_fisher is not None
                    and any(len(p) > 0 for p in per_class_fisher))

        accumulator  : dict = {}   # {cls: {layer: tensor}}
        weight_total : dict = {}   # {cls: float}
        total_data = sum(data_sizes) + 1e-8

        for m, uid in enumerate(user_idx):
            if fisher_scores[m] is None:
                continue
            d_w = data_sizes[m] / total_data

            if has_true and per_class_fisher[m]:
                # True per-class Fisher from separate backward passes
                for cls_id, cls_f in per_class_fisher[m].items():
                    cls_id = int(cls_id)
                    accumulator.setdefault(cls_id, {})
                    weight_total[cls_id] = weight_total.get(cls_id, 0.0) + d_w
                    for lk, fval in cls_f.items():
                        if lk not in self.global_parameters:
                            continue
                        v = self.global_parameters[lk]
                        if lk not in accumulator[cls_id]:
                            accumulator[cls_id][lk] = torch.zeros_like(
                                v, dtype=torch.float32)
                        pt = lk.split('.')[-1]
                        if pt == 'weight' and v.dim() > 1:
                            indices = torch.meshgrid(
                                *param_idx[m][lk], indexing='ij')
                            accumulator[cls_id][lk][indices] += (
                                d_w * fval.float().to(v.device))
                        else:
                            accumulator[cls_id][lk][param_idx[m][lk]] += (
                                d_w * fval.float().to(v.device))
            else:
                # Approximate: weight global Fisher by class frequency
                client_labels = label_splits[uid]
                if hasattr(client_labels, 'tolist'):
                    client_labels = client_labels.tolist()
                label_counts: dict = {}
                for lbl in client_labels:
                    label_counts[lbl] = label_counts.get(lbl, 0) + 1
                tot_lbl = sum(label_counts.values()) + 1e-8

                for cls_id, cnt in label_counts.items():
                    cls_w = (cnt / tot_lbl) * d_w
                    accumulator.setdefault(cls_id, {})
                    weight_total[cls_id] = weight_total.get(cls_id, 0.0) + cls_w
                    for lk, fval in fisher_scores[m].items():
                        if lk not in self.global_parameters:
                            continue
                        v = self.global_parameters[lk]
                        if lk not in accumulator[cls_id]:
                            accumulator[cls_id][lk] = torch.zeros_like(
                                v, dtype=torch.float32)
                        pt = lk.split('.')[-1]
                        if pt == 'weight' and v.dim() > 1:
                            indices = torch.meshgrid(
                                *param_idx[m][lk], indexing='ij')
                            accumulator[cls_id][lk][indices] += (
                                cls_w * fval.float().to(v.device))
                        else:
                            accumulator[cls_id][lk][param_idx[m][lk]] += (
                                cls_w * fval.float().to(v.device))

        # C5: EMA alpha warmup — ramp from 0.5 → class_fisher_ema_alpha over
        # the first third of post-warmup rounds so noisy early estimates fade
        # quickly rather than being locked in at the target alpha.
        rounds_since_warmup = max(0, self.current_round - class_warmup)
        ramp_period         = max(1, self.total_rounds // 3)
        ramp_frac           = min(1.0, rounds_since_warmup / ramp_period)
        alpha = 0.5 + (self.class_fisher_ema_alpha - 0.5) * ramp_frac

        for cls_id, layer_dict in accumulator.items():
            w = weight_total.get(cls_id, 0.0)
            if w < 1e-10:
                continue
            self.class_fisher_raw.setdefault(cls_id, {})
            self.class_fisher.setdefault(cls_id, {})
            for lk, acc in layer_dict.items():
                normalised = acc / w
                if lk not in self.class_fisher_raw[cls_id]:
                    self.class_fisher_raw[cls_id][lk] = normalised.clone()
                else:
                    self.class_fisher_raw[cls_id][lk] = (
                        alpha * self.class_fisher_raw[cls_id][lk]
                        + (1.0 - alpha) * normalised)
                f = self.class_fisher_raw[cls_id][lk]
                self.class_fisher[cls_id][lk] = _normalise(f)


    def get_fisher_statistics(self) -> dict:
        stats = {}
        for k, v in self.global_fisher.items():
            fv = v.flatten()
            stats[k] = {
                'mean':     fv.mean().item(),
                'std':      fv.std().item(),
                'max':      fv.max().item(),
                'min':      fv.min().item(),
                'sparsity': (fv.abs() < 1e-8).float().mean().item(),
            }
        return stats


    def log_metrics(self, logger, epoch: int):
        times = self.fisher_metrics.get('fisher_update_time', [])
        if times:
            logger.append({
                'Fisher-Update-Time': float(np.mean(times[-10:])),
                'Coverage-Entropy':   float(np.mean(
                    list(self.get_coverage_stats().values()) or [1.0])),
            }, 'profile', mean=False)