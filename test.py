import torch
from sklearn.metrics import roc_auc_score


def auc(labels: torch.Tensor, logits: torch.Tensor) -> float:
    """
    计算二分类任务的AUC指标（labels为0/1）
    :param logits: 模型输出的预测分数，形状为[N, ]
    :param labels: 真实标签（1表示正样本，0表示负样本）,形状为[N, ]
    :return auc: 计算得到的AUC值，范围在[0,1]
    """
    pos_num = torch.sum(torch.eq(labels, 1)).item()
    neg_num = torch.sum(torch.eq(labels, 0)).item()

    if pos_num == 0 or neg_num == 0:
        return 0.0

    logits = logits.float()
    labels = labels.float()

    # 修正：按logits从大到小排序（降序）
    sorted_indices = torch.argsort(logits, descending=True)  # 改为 descending=True
    sorted_labels = labels[sorted_indices]

    ranks = torch.arange(1, len(sorted_indices) + 1, dtype=torch.float)
    pos_mask = (sorted_labels == 1)

    pos_ranks_sum = torch.sum(ranks * pos_mask)

    auc_value = (pos_ranks_sum - pos_num * (pos_num + 1) / 2) / (pos_num * neg_num)

    # 确保AUC在合理范围内
    auc_value = torch.clamp(auc_value, 0.0, 1.0)

    return 1.0 - float(auc_value)


if __name__ == '__main__':
    # 真实标签 (labels)：包含0和1的二分类标签
    labels = torch.tensor([0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0], dtype=torch.float32)

    # 预测分数 (logits)：模型输出的连续概率/分数
    logits = torch.tensor([0.5, 0.3, 0.6, 0.1, 0.8, 0.4, 0.9, 0.5, 0.5, 0.66, 0.789], dtype=torch.float32)

    tAUC = roc_auc_score(labels, logits)
    pAUC = auc(labels, logits)

    print(f"预期正确AUC值：{tAUC:.6f}")
    print(f"代码计算AUC值：{pAUC:.6f}")
    print(f"结果是否一致：{abs(tAUC - pAUC) < 1e-6}")