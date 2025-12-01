# src/lightning/lightning_loftr_gate.py

from collections import defaultdict
from pathlib import Path

import torch
import numpy as np
import pytorch_lightning as pl
from loguru import logger
from matplotlib import pyplot as plt

from src.loftr import LoFTR
from src.loftr.gate import LayerGate
from src.loftr.utils.supervision import compute_supervision_coarse, compute_supervision_fine
from src.losses.loftr_loss import LoFTRLoss
from src.optimizers import build_optimizer, build_scheduler
from src.utils.misc import lower_config, flattenList
from src.utils.profiler import PassThroughProfiler
from src.utils.metrics import (
    compute_symmetrical_epipolar_errors,
    compute_pose_errors,
    aggregate_metrics
)
from src.utils.plotting import make_matching_figures
from src.utils.comm import gather, all_gather


class PL_LoFTRGate(pl.LightningModule):
    """
    Stage2: LoFTR + Gate

    - LoFTR: 作为冻结的 teacher，只用来提供各层匹配 loss J_l；
    - Gate: 轻量 MLP，输入 layer_desc [B, L, 2C]，输出各层 exit 概率 p(l|x)；
    - 目标: 最小化
        E_{l ~ p(l|x)} [ J_l + lambda_depth * (l+1) ].
    """

    def __init__(self, config, pretrained_ckpt=None, profiler=None, dump_dir=None):
        super().__init__()

        # ======== 配置处理 ========
        self.config = config                 # 原始 yacs CfgNode
        _config = lower_config(self.config)  # 变成普通 dict（全小写）
        self.loftr_cfg = lower_config(_config['loftr'])
        self.profiler = profiler or PassThroughProfiler()
        self.n_vals_plot = max(
            config.TRAINER.N_VAL_PAIRS_TO_PLOT // config.TRAINER.WORLD_SIZE, 1
        )

        # depth penalty 权重，可以以后挪到 config.GATE 里
        self.lambda_depth = getattr(self.config, "LAMBDA_DEPTH", 0.1)

        # ======== 冻结的 LoFTR teacher ========
        self.matcher = LoFTR(config=_config['loftr'], profiler=self.profiler)
        self.loss = LoFTRLoss(_config)

        # 加载 Stage1 训练好的权重
        if pretrained_ckpt is not None:
            ckpt = torch.load(pretrained_ckpt, map_location="cpu")
            state_dict = ckpt.get("state_dict", ckpt)
            msg = self.matcher.load_state_dict(state_dict, strict=False)
            logger.info(f"Loaded teacher checkpoint from: {pretrained_ckpt}")
            logger.info(f"load_state_dict message: {msg}")

        # 冻结所有 teacher 参数
        for p in self.matcher.parameters():
            p.requires_grad = False
        self.matcher.eval()

        # ======== Gate 头 ========
        d_model = self.loftr_cfg['coarse']['d_model']
        self.num_cross_layers = sum(
            1 for name in self.loftr_cfg['coarse']['layer_names'] if name == 'cross'
        )
        in_dim = 2 * d_model  # 对应我们在 LocalFeatureTransformer 里拼出来的 [B, 2C]

        # 目前先用固定超参，后面可以挪到 config.GATE.*
        self.gate = LayerGate(
            in_dim=in_dim,
            hidden_dim=128,
            num_layers=2,
            dropout=0.1,
        )

        # 用来 log 一些统计
        self.train_step_outputs = []

    # ============== Utils ==============

    @staticmethod
    def _clone_batch_shallow(batch):
        """
        对 batch 做一个浅拷贝，其中 Tensor 做 clone()，其他保持引用。
        这样确保每个层 l 的 forward/损失计算互不干扰。
        """
        new_batch = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                new_batch[k] = v.clone()
            else:
                new_batch[k] = v
        return new_batch

    # ============== Optimizer / Scheduler ==============

    def configure_optimizers(self):
        """
        直接复用原 build_optimizer / build_scheduler。
        它会根据 requires_grad 只更新 gate 的参数（teacher 已经全 frozen）。
        """
        optimizer = build_optimizer(self, self.config)
        scheduler = build_scheduler(self.config, optimizer)
        return [optimizer], [scheduler]

    def optimizer_step(
        self, epoch, batch_idx, optimizer, optimizer_idx,
        optimizer_closure, on_tpu, using_native_amp, using_lbfgs
    ):
        """
        完全复用原 PL_LoFTR 的 warmup 逻辑。
        """
        warmup_step = self.config.TRAINER.WARMUP_STEP
        if self.trainer.global_step < warmup_step:
            if self.config.TRAINER.WARMUP_TYPE == 'linear':
                base_lr = self.config.TRAINER.WARMUP_RATIO * self.config.TRAINER.TRUE_LR
                lr = base_lr + \
                    (self.trainer.global_step / self.config.TRAINER.WARMUP_STEP) * \
                    abs(self.config.TRAINER.TRUE_LR - base_lr)
                for pg in optimizer.param_groups:
                    pg['lr'] = lr
            elif self.config.TRAINER.WARMUP_TYPE == 'constant':
                pass
            else:
                raise ValueError(f'Unknown lr warm-up strategy: {self.config.TRAINER.WARMUP_TYPE}')

        optimizer.step(closure=optimizer_closure)
        optimizer.zero_grad()

    # ============== Core: gate 训练逻辑 ==============

    def training_step(self, batch, batch_idx):
        """
        步骤：
        1) 用 full LoFTR 跑一次，拿到 layer_desc -> gate logits/probs；
        2) 对每个 cross 层 l，重新构造 batch_l，跑：
              compute_supervision_coarse
              matcher.forward_with_exit_layer(..., exit_cross_idx=l)
              compute_supervision_fine
              LoFTRLoss
           得到该层退出时的匹配 loss J_l；
        3) 构造 cost_l = J_l + lambda_depth * (l+1)，
           gate_loss = E_{l~p} [ cost_l ]。
        """
        # 保留原始 dataloader batch，后面会多次 clone
        raw_batch = batch

        # ========= 1) 先跑 full LoFTR，拿 layer_desc 给 gate 用 =========
        with torch.no_grad():
            # 这里用一个单独的 batch_for_gate，以免污染 raw_batch
            batch_for_gate = self._clone_batch_shallow(raw_batch)

            # coarse supervision 与 Stage1 一样
            with torch.autocast(enabled=False, device_type='cuda'):
                compute_supervision_coarse(batch_for_gate, self.config)

            # full forward（LoFTR.forward），内部会填好 batch_for_gate['layer_desc']
            with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
                self.matcher(batch_for_gate)

        if 'layer_desc' not in batch_for_gate:
            raise RuntimeError("layer_desc not found in batch. "
                               "Check that LocalFeatureTransformer correctly sets self.layer_desc "
                               "and LoFTR.forward writes it into data['layer_desc'].")

        layer_desc = batch_for_gate['layer_desc']  # [B, L, 2C]
        B, L, D = layer_desc.shape
        assert L == self.num_cross_layers, \
            f"layer_desc L={L} != num_cross_layers={self.num_cross_layers}"

        # Gate: [B, L, D] -> [B, L]
        logits = self.gate(layer_desc)      # [B, L]
        probs = torch.softmax(logits, dim=-1)  # [B, L]

        # ========= 2) 对每一层 l 计算 cost_l =========
        costs = []

        with torch.no_grad():
            for l in range(L):
                # 对 raw_batch 做一个浅拷贝，防止不同层之间互相覆盖键
                batch_l = self._clone_batch_shallow(raw_batch)

                # 2.1 coarse supervision
                with torch.autocast(enabled=False, device_type='cuda'):
                    compute_supervision_coarse(batch_l, self.config)

                # 2.2 LoFTR 只跑到第 l 个 cross 层（注意：这里调用的是 forward_with_exit_layer）
                with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
                    self.matcher.forward_with_exit_layer(batch_l, exit_cross_idx=l)

                # 2.3 fine supervision
                with torch.autocast(enabled=False, device_type='cuda'):
                    compute_supervision_fine(batch_l, self.config, self.logger)

                # 2.4 LoFTRLoss：得到该层退出时的匹配 loss J_l（标量）
                with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
                    self.loss(batch_l)   # 会在 batch_l['loss'] 里写入总 loss

                J_l = batch_l['loss'].detach()  # 标量 tensor
                depth_penalty = (l + 1) * self.lambda_depth
                cost_l = J_l + depth_penalty    # 标量
                costs.append(cost_l)

        # costs: [L] -> [B, L]，每个样本共用同一个 per-layer cost
        costs_tensor = torch.stack(costs, dim=0)           # [L]
        costs_tensor = costs_tensor.unsqueeze(0).expand(B, -1)  # [B, L]

        # ========= 3) Gate loss：E_{l~p} [ cost_l ] =========
        # per-sample: sum_l p(l|x) * cost_l
        expected_cost = (probs * costs_tensor).sum(dim=-1)   # [B]
        gate_loss = expected_cost.mean()                     # scalar

        # logging 结构尽量贴近原 PL_LoFTR
        batch['loss'] = gate_loss
        batch['loss_scalars'] = {
            'loss_gate': gate_loss.detach(),
            'loss_cost_mean': costs_tensor.mean().detach(),
        }

        # 简单 log：当前 step 的平均退出层（基于 probs 的期望）
        exit_depth = (probs * torch.arange(L, device=probs.device).float().unsqueeze(0)).sum(dim=-1).mean()
        batch['loss_scalars']['avg_exit_layer'] = exit_depth.detach()

        # TensorBoard log（只在 rank 0）
        if self.trainer.global_rank == 0 and self.global_step % self.trainer.log_every_n_steps == 0:
            for k, v in batch['loss_scalars'].items():
                self.logger.experiment.add_scalar(f'train/{k}', v, self.global_step)

        return {'loss': gate_loss}

    def training_epoch_end(self, outputs):
        avg_loss = torch.stack([x['loss'] for x in outputs]).mean()
        if self.trainer.global_rank == 0:
            self.logger.experiment.add_scalar(
                'train/avg_gate_loss_on_epoch', avg_loss, global_step=self.current_epoch
            )

    # ============== Validation: 用 gate 做真实 early-exit 推理 + AUC ==============

    def _compute_metrics(self, batch):
        """
        与原 PL_LoFTR 保持一致：根据 batch 中的匹配结果计算 epi_errs / pose / AUC 等。
        """
        compute_symmetrical_epipolar_errors(batch)  # compute epi_errs for each match
        compute_pose_errors(batch, self.config)  # compute R_errs, t_errs, pose_errs for each pair

        rel_pair_names = list(zip(*batch['pair_names']))
        bs = batch['image0'].size(0)
        metrics = {
            # 去掉 DistributedSampler 带来的 duplicate pairs
            'identifiers': ['#'.join(rel_pair_names[b]) for b in range(bs)],
            'epi_errs': [(batch['epi_errs'].reshape(-1, 1))[batch['m_bids'] == b].reshape(-1).cpu().numpy()
                         for b in range(bs)],
            'R_errs': batch['R_errs'],
            't_errs': batch['t_errs'],
            'inliers': batch['inliers'],
            'num_matches': [batch['mconf'].shape[0]],  # batch size = 1 only
        }
        ret_dict = {'metrics': metrics}
        return ret_dict, rel_pair_names

    def _inference_with_gate_policy(self, batch):
        """
        用 Gate 的决策真正做一次 early-exit 推理：
          1) 先跑 full LoFTR 拿 layer_desc & gate probs；
          2) 根据 probs 决策一个 exit_layer（当前实现是对 batch 取平均后 argmax）；
          3) 再用 forward_with_exit_layer 只跑到该层，得到真正匹配结果。
        """
        raw_batch = batch

        # 1. full LoFTR，拿 layer_desc，供 gate 决策
        with torch.no_grad():
            batch_for_gate = self._clone_batch_shallow(raw_batch)

            with torch.autocast(enabled=False, device_type='cuda'):
                compute_supervision_coarse(batch_for_gate, self.config)

            with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
                self.matcher(batch_for_gate)  # 写入 layer_desc

        layer_desc = batch_for_gate['layer_desc']  # [B, L, 2C]
        B, L, _ = layer_desc.shape

        logits = self.gate(layer_desc)         # [B, L]
        probs = torch.softmax(logits, dim=-1)  # [B, L]

        # 2. 选择退出层策略：
        #    当前实现：对 batch 求平均概率，再在层维度上 argmax → 统一的 exit_layer
        probs_mean = probs.mean(dim=0)         # [L]
        exit_layer = int(probs_mean.argmax().item())

        # 3. 用 early-exit 跑一次真正的匹配 pipeline
        batch_infer = self._clone_batch_shallow(raw_batch)

        with torch.autocast(enabled=False, device_type='cuda'):
            compute_supervision_coarse(batch_infer, self.config)

        with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
            self.matcher.forward_with_exit_layer(batch_infer, exit_cross_idx=exit_layer)

        with torch.autocast(enabled=False, device_type='cuda'):
            compute_supervision_fine(batch_infer, self.config, self.logger)

        # 这里不算 loss，只需要匹配结果用于 metrics
        # 额外返回一个 avg_exit_layer 方便 log：按 probs 的期望算
        exit_depth_expectation = (probs * torch.arange(L, device=probs.device).float().unsqueeze(0)).sum(dim=-1).mean()

        return batch_infer, exit_layer, exit_depth_expectation.detach()

    def on_validation_epoch_start(self):
        # 跟原版一样，val 时开启 fine_matching 的 validate 模式
        self.matcher.fine_matching.validate = True

    def validation_step(self, batch, batch_idx):
        """
        使用 Gate 决策的 early-exit 版本进行真正的推理，然后基于此计算 AUC / pose。
        """
        # 1. Gate 决策 + early-exit 推理
        batch_ee, exit_layer, exit_depth_expect = self._inference_with_gate_policy(batch)

        # 2. 用 early-exit 的结果算 metrics（AUC 就是 layer-selection 版本）
        ret_dict, _ = self._compute_metrics(batch_ee)

        # 3. 准备 figures（和原 PL_LoFTR 一样）
        val_plot_interval = max(self.trainer.num_val_batches[0] // self.n_vals_plot, 1)
        figures = {self.config.TRAINER.PLOT_MODE: []}
        if batch_idx % val_plot_interval == 0:
            figures = make_matching_figures(batch_ee, self.config, mode=self.config.TRAINER.PLOT_MODE)

        # 4. loss_scalars 这边我们主要 log 一下 val 阶段的 avg_exit_layer
        loss_scalars = {
            'avg_exit_layer': exit_depth_expect
        }

        return {
            **ret_dict,
            'loss_scalars': loss_scalars,
            'figures': figures,
        }

    def validation_epoch_end(self, outputs):
        self.matcher.fine_matching.validate = False

        # handle multiple validation sets
        multi_outputs = [outputs] if not isinstance(outputs[0], (list, tuple)) else outputs
        multi_val_metrics = defaultdict(list)

        for valset_idx, outputs in enumerate(multi_outputs):
            # since pl performs sanity_check at the very begining of the training
            cur_epoch = self.trainer.current_epoch
            if not self.trainer.resume_from_checkpoint and self.trainer.running_sanity_check:
                cur_epoch = -1

            # 1. loss_scalars: dict of list, on cpu
            _loss_scalars = [o['loss_scalars'] for o in outputs]
            loss_scalars = {k: flattenList(all_gather([_ls[k] for _ls in _loss_scalars])) for k in _loss_scalars[0]}

            # 2. val metrics: dict of list, numpy
            _metrics = [o['metrics'] for o in outputs]
            metrics = {k: flattenList(all_gather(flattenList([_me[k] for _me in _metrics]))) for k in _metrics[0]}
            # NOTE: all ranks need to `aggregate_metrics`, but only log at rank-0
            val_metrics_4tb = aggregate_metrics(metrics, self.config.TRAINER.EPI_ERR_THR, config=self.config)
            for thr in [5, 10, 20]:
                multi_val_metrics[f'auc@{thr}'].append(val_metrics_4tb[f'auc@{thr}'])

            # 3. figures
            _figures = [o['figures'] for o in outputs]
            figures = {k: flattenList(gather(flattenList([_me[k] for _me in _figures]))) for k in _figures[0]}

            # tensorboard records only on rank 0
            if self.trainer.global_rank == 0:
                # (1) 记录 avg_exit_layer 等
                for k, v in loss_scalars.items():
                    mean_v = torch.stack(v).mean()
                    self.logger.experiment.add_scalar(f'val_{valset_idx}/avg_{k}', mean_v, global_step=cur_epoch)

                # (2) 记录 early-exit 版本的 AUC / pose metrics
                for k, v in val_metrics_4tb.items():
                    self.logger.experiment.add_scalar(f"metrics_{valset_idx}/{k}", v, global_step=cur_epoch)

                # (3) 记录匹配可视化
                for k, v in figures.items():
                    for plot_idx, fig in enumerate(v):
                        self.logger.experiment.add_figure(
                            f'val_match_{valset_idx}/{k}/pair-{plot_idx}', fig, cur_epoch, close=True)
            plt.close('all')

        # log on all ranks for ModelCheckpoint callback to work properly
        for thr in [5, 10, 20]:
            self.log(
                f'auc@{thr}',
                torch.tensor(np.mean(multi_val_metrics[f'auc@{thr}']))
            )
