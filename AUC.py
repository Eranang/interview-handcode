import torch
from sklearn.metrics import roc_auc_score

def auc(labels: torch.Tensor, logits: torch.Tensor) -> float:
    """
    计算二分类任务的AUC指标（labels为0/1）
    :param logits: 模型输出的预测分数，形状为[N, ]
    :param labels: 真实标签（1表示正样本，0表示负样本）,形状为[N, ]
    :return auc: 计算得到的AUC值，范围在[0,1]
    """
    pos_num = torch.sum(torch.eq(labels, 1))
    neg_num = torch.sum(torch.eq(labels, 0))

    if pos_num == 0 or neg_num == 0:
        return 0.0

    logits = logits.detach().cpu().numpy()
    labels = labels.detach().cpu().numpy()

    logit_label = [(lo, la) for lo, la in zip(logits, labels)]
    logit_label = sorted(logit_label, key=lambda x: x[0])

    neg_num_now = 0 # 当前已遍历的负样本数
    pair_num = 0 # 严格大于的对数（正>负）
    tie_pair_num = 0 # 相等的对数（正=负）

    for i in range(len(logit_label)):
        logit, label = logit_label[i]
        if label == 0:
            neg_num_now += 1
        else:
            pair_num += neg_num_now # 统计严格大于的对数

            j = i + 1 # 统计后续等于的样本
            while j < len(logit_label) and logit_label[j][0] == logit_label[i][0]:
                if logit_label[j][1] == 0:
                    tie_pair_num += 1
                j += 1

    auc = (pair_num + 0.5 * tie_pair_num) / (neg_num * pos_num)
    print("pair_num:", pair_num)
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