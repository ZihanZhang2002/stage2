# configs/loftr/eloftr_gate_stage2.py

"""
Stage2: LoFTR + Gate 配置
- 直接复用 eloftr_full 的 LOFTR 结构和超参（保证与 Stage1 teacher 完全一致）
- 只额外添加 / 修改 Stage2 训练 Gate 相关的超参，如 LAMBDA_DEPTH / 学习率 / 轮数等
"""

from .eloftr_full import get_cfg as get_eloftr_full_cfg


def get_cfg():
    """
    返回一个用于 Stage2 Gate 训练的全局 config（yacs.CfgNode）
    结构与 eloftr_full 完全一致，只是在此基础上做了一些小修改。
    """
    cfg = get_eloftr_full_cfg()  # 这是你原来训练 ELoFTR 的配置

    # 先 defrost，避免 eloftr_full 里已经 freeze 导致不能改
    if hasattr(cfg, "defrost"):
        cfg.defrost()

    # ---------- Stage2 专用超参 ----------
    # 1) Gate 对深层的惩罚项 λ（出现在 PL_LoFTRGate.__init__ 里）
    #    在 lightning_loftr_gate.py 里会这样读：
    #       self.lambda_depth = getattr(self.config, "LAMBDA_DEPTH", 0.1)
    cfg.LAMBDA_DEPTH = 0.1   # 你可以之后在命令行 / 其他脚本里再改

    # 2) 训练 epoch / 学习率等可以和 Stage1 不一样（视你需要）
    #    下面是一个示例，你可以按需要调整或删除：
    cfg.TRAINER.N_EPOCHS = 5          # Gate 通常不需要太久
    cfg.TRAINER.TRUE_LR = 1e-4        # 可以比 Stage1 小一点
    cfg.TRAINER.WARMUP_STEP = 500     # 看你原来是多少，适当缩短

    # 也可以再单独为 Gate 留一块 namespace，例如：
    #   cfg.GATE.HIDDEN_DIM / DROPOUT / NUM_LAYERS
    # 目前 lightning_loftr_gate.py 里是 hardcode 的：
    #   self.gate = LayerGate(in_dim=2*d_model, hidden_dim=128, num_layers=2, dropout=0.1)
    # 如果你以后想从 config 里读，就可以在这里加：
    # ---
    # from yacs.config import CfgNode as CN
    # if not hasattr(cfg, "GATE"):
    #     from yacs.config import CfgNode as CN
    #     cfg.GATE = CN()
    # cfg.GATE.HIDDEN_DIM = 128
    # cfg.GATE.NUM_LAYERS = 2
    # cfg.GATE.DROPOUT = 0.1
    # ---

    # 最后再 freeze 回去，保持和原始 config 行为一致
    if hasattr(cfg, "freeze"):
        cfg.freeze()

    return cfg
