import pandas as pd
from sklearn.metrics import roc_auc_score
import numpy as np

def GAUC(y_true, y_pred, group_key):
    '''
    计算分组AUC
    :param y_true: 真实标签，二分类
    :param y_pred: 预测概率
    :param group_key: 分组键，由于标识每个样本所属的分组
    :return: 加权平均后的GAUC值
    '''
    df = pd.DataFrame({
        'y_true': y_true,
        'y_pred': y_pred,
        'group_key': group_key,
    })

    group_auc_list = []
    group_size_list = []

    for group, group_df in df.groupby('group_key'):
        y_true_group = group_df['y_true'].values
        y_pred_group = group_df['y_pred'].values

        unique_labels = np.unique(y_true_group)
        if len(unique_labels) < 2:
            continue

        try:
            auc = roc_auc_score(y_true_group, y_pred_group)
            group_auc_list.append(auc)
            group_size_list.append(len(group_df))
        except Exception as e:
            print(f"分组{group}计算AUC失败：{e}")
            continue

    if not group_auc_list:
        return 0.5

    total_sum = sum(group_auc_list)
    gauc = np.average(group_auc_list, weights=group_size_list)

    return gauc


if __name__ == "__main__":
    # 构造测试数据
    y_true = [1, 0, 1, 0, 1, 0, 1, 1]
    y_pred = [0.8, 0.1, 0.7, 0.2, 0.3, 0.6, 0.9, 0.8]
    group_key = ['A', 'A', 'A', 'A', 'B', 'B', 'C', 'C']

    # 计算GAUC
    gauc = GAUC(y_true, y_pred, group_key)
    # print(f"计算得到的GAUC值: {gauc:.4f}")
    print(f"预期正确AUC值：0.6667")
    print(f"代码计算AUC值：{gauc:.4f}")
    print(f"结果是否一致：{abs(gauc - 0.6667) < 1e-4}")