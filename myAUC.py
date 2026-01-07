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

    # logits = logits.detach().cpu().numpy()
    # labels = labels.detach().cpu().numpy()
    logits = logits.float()
    labels = labels.float()

    # 按logits排序（从大到小）
    sorted_indices = torch.argsort(logits, descending=False)
    sorted_logits = logits[sorted_indices]
    sorted_labels = labels[sorted_indices]

    ranks = torch.arange(1, len(sorted_indices) + 1, dtype=torch.float)

    # 处理相同logits值情况
    unique_logits, inverse_indices, counts = torch.unique(
        sorted_logits, return_inverse=True, return_counts=True
    )
    for i in range(len(unique_logits)):
        if counts[i] > 1:
            mask = (inverse_indices == i)
            avg_rank = ranks[mask].mean()
            ranks[mask] = avg_rank

    pos_mask = (sorted_labels == 1)

    pos_ranks_sum = torch.sum(ranks * pos_mask)

    auc = (pos_ranks_sum - pos_num * (pos_num + 1) / 2) / (pos_num * neg_num)

    return float(auc)


if __name__ == '__main__':
    # 真实标签 (labels)：包含0和1的二分类标签
    labels = torch.tensor([0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0], dtype=torch.float32)

    # 预测分数 (logits)：模型输出的连续概率/分数
    logits = torch.tensor([0.5, 0.3, 0.6, 0.1, 0.8, 0.4, 0.9, 0.5, 0.5, 0.66, 0.789], dtype=torch.float32)
    # logits = torch.tensor([0.2, 0.3, 0.6, 0.1, 0.8, 0.4, 0.9, 0.5, 0.65, 0.66, 0.789], dtype=torch.float32)

    tAUC = roc_auc_score(labels, logits)
    pAUC = auc(labels, logits)

    print(f"预期正确AUC值：{tAUC:.6f}")
    print(f"代码计算AUC值：{pAUC:.6f}")
    print(f"结果是否一致：{abs(tAUC - pAUC) < 1e-6}")