import os

import numpy as np
import torch


def prepare_labels(graphs, device):


    paper_y = graphs.paper_y
    if paper_y is None:
        raise ValueError("graphs.paper_y 为空，无法做节点分类任务，请检查 build_graph.py。")

    py = torch.as_tensor(paper_y)


    if py.dim() == 1:
        y = py.long().to(device)
        uniq = torch.unique(y)
        num_classes = int(y.max().item() + 1)
        print(f"[End2End] 识别为 1D 单标签，task=multiclass, num_classes={num_classes}, unique={uniq.tolist()}")
        if num_classes <= 1:
            raise ValueError(
                f"[End2End] 1D 标签只有 {num_classes} 个类别，unique={uniq.tolist()}，"
                "请检查数据预处理是否把多类挤没了。"
            )
        return y, num_classes, "multiclass"


    if py.dim() == 2 and py.size(1) == 1:
        y = py.squeeze(1).long().to(device)
        uniq = torch.unique(y)
        num_classes = int(y.max().item() + 1)
        print(f"[End2End] 识别为 [N,1] 单标签，task=multiclass, num_classes={num_classes}, unique={uniq.tolist()}")
        if num_classes <= 1:
            raise ValueError(
                f"[End2End] [N,1] 标签只有 {num_classes} 个类别，unique={uniq.tolist()}，"
                "很可能是构图/读标签时出了问题（例如把所有节点都标成同一类）。"
            )
        return y, num_classes, "multiclass"


    if py.dim() == 2:
        num_classes = int(py.size(1))
        py_long = py.long()


        is_binary_matrix = bool(torch.all((py_long == 0) | (py_long == 1)).item())
        if is_binary_matrix:
            row_sum = py_long.sum(dim=1)
            max_pos = int(row_sum.max().item()) if row_sum.numel() > 0 else 0
            min_pos = int(row_sum.min().item()) if row_sum.numel() > 0 else 0


            if bool(torch.all(row_sum == 1).item()):
                y = py_long.argmax(dim=1).to(device)
                uniq = torch.unique(y)
                print(
                    f"[End2End] 识别为 [N,C] one-hot 单标签，task=multiclass, "
                    f"num_classes={num_classes}, unique={uniq.tolist()}"
                )
                return y, num_classes, "multiclass"


            y = py_long.to(device)
            multi_rows = int((row_sum > 1).sum().item())
            zero_rows = int((row_sum == 0).sum().item())
            print(
                f"[End2End] 识别为 [N,C] multi-hot 多标签，task=multilabel, "
                f"num_classes={num_classes}, rowsum_min={min_pos}, rowsum_max={max_pos}, "
                f"multi_rows={multi_rows}, zero_rows={zero_rows}"
            )
            return y, num_classes, "multilabel"


        positive_cnt = (py > 0).sum(dim=1)
        if bool(torch.all(positive_cnt == 1).item()):
            y = py.argmax(dim=1).long().to(device)
            uniq = torch.unique(y)
            print(
                f"[End2End] 识别为 [N,C] 单峰分布标签，task=multiclass, "
                f"num_classes={num_classes}, unique={uniq.tolist()}"
            )
            return y, num_classes, "multiclass"

        raise ValueError(
            f"[End2End] 无法安全识别 2D 标签格式: shape={tuple(py.shape)}。"
            "既不是 one-hot，也不是标准 multi-hot，请检查 node-labels.txt 的构造方式。"
        )

    raise ValueError(f"[End2End] 不支持的 paper_y 形状: {tuple(py.shape)}")


def _to_indices(x):
    x = np.array(x)
    if x.dtype == bool:
        return np.where(x)[0]
    return x


def load_nc_split(data_dir: str, dataset: str, split_id: int, device: torch.device):
    dataset_dir = os.path.join(data_dir, dataset)


    split_dir = os.path.join(dataset_dir, "split")
    train_npy = os.path.join(split_dir, f"{split_id}_train.npy")
    val_npy = os.path.join(split_dir, f"{split_id}_val.npy")
    test_npy = os.path.join(split_dir, f"{split_id}_test.npy")

    if os.path.exists(train_npy) and os.path.exists(val_npy) and os.path.exists(test_npy):
        train_idx = _to_indices(np.load(train_npy))
        val_idx = _to_indices(np.load(val_npy))
        test_idx = _to_indices(np.load(test_npy))

        train_idx = torch.from_numpy(train_idx).long().to(device)
        val_idx = torch.from_numpy(val_idx).long().to(device)
        test_idx = torch.from_numpy(test_idx).long().to(device)

        print(f"[End2End] 使用 split 目录下的 npy 划分: split_id={split_id}")
        print(f"         {train_npy}")
        print(f"         {val_npy}")
        print(f"         {test_npy}")
        print(f"[End2End] train/val/test 大小 = {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")
        return train_idx, val_idx, test_idx


    splits_dir = os.path.join(dataset_dir, "splits")
    train_txt = os.path.join(splits_dir, f"train_idx_nc_{split_id}.txt")
    val_txt = os.path.join(splits_dir, f"val_idx_nc_{split_id}.txt")
    test_txt = os.path.join(splits_dir, f"test_idx_nc_{split_id}.txt")

    if os.path.exists(train_txt) and os.path.exists(val_txt) and os.path.exists(test_txt):
        def _load_txt(path):
            arr = np.loadtxt(path, dtype=int)
            return arr if arr.ndim == 1 else arr[:, 0]

        train_idx = _load_txt(train_txt)
        val_idx = _load_txt(val_txt)
        test_idx = _load_txt(test_txt)

        train_idx = torch.from_numpy(train_idx).long().to(device)
        val_idx = torch.from_numpy(val_idx).long().to(device)
        test_idx = torch.from_numpy(test_idx).long().to(device)

        print(f"[End2End] 使用 splits 目录下的 txt 划分: split_id={split_id}")
        print(f"         {train_txt}")
        print(f"         {val_txt}")
        print(f"         {test_txt}")
        print(f"[End2End] train/val/test 大小 = {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")
        return train_idx, val_idx, test_idx

    msg = (
        "[End2End] 没有找到划分文件，请检查：\n"
        f"  1) 是否存在: {train_npy}, {val_npy}, {test_npy}\n"
        f"  或 2) 是否存在: {train_txt}, {val_txt}, {test_txt}\n"
    )
    raise FileNotFoundError(msg)
