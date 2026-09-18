import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from tqdm.auto import tqdm

# 让 pandas 不再给你 silent downcast 警告
pd.set_option('future.no_silent_downcasting', True)

# =============== 配置部分 ===============

BASE_DIR = os.environ.get("GLUCOSE_DATA_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TRAIN_PATH = os.path.join(BASE_DIR, "train.csv")
TEST_PATH = os.path.join(BASE_DIR, "test.csv")
SUB_PATH = os.path.join(BASE_DIR, "sample_submission.csv")
ACT_PATH = os.path.join(BASE_DIR, "activities.txt")

# BFE 时每个特征子集训练多少 epoch（数值越大越准但越慢）
SELECTION_EPOCHS = 6
SELECTION_LR = 1e-3
SELECTION_BATCH_SIZE = 256

# 最终模型训练参数
FINAL_EPOCHS = 35
FINAL_LR = 1e-3
FINAL_BATCH_SIZE = 256

GRAD_CLIP = 1.0  # 梯度裁剪上限
EARLY_STOP_PATIENCE = 8  # 最终模型的 early stopping


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.backends.mps.is_available():
        print("Using Apple MPS device")
        return torch.device("mps")
    elif torch.cuda.is_available():
        print("Using CUDA device")
        return torch.device("cuda")
    else:
        print("Using CPU device")
        return torch.device("cpu")


# =============== 数据预处理 ===============

def activity_dict_gen(path: str = ACT_PATH):
    """
    读取 activities.txt，把每一种运动映射到整数 id：
    NaN -> 0，第一行 -> 1，第二行 -> 2，...
    """
    activity_dict = {np.nan: 0}
    count = 1
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            activity_dict[line.rstrip("\n")] = count
            count += 1
    return activity_dict


def time2sec(x: str) -> int:
    h, m, s = x.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def none_filler(df: pd.DataFrame,
                method: str,
                col_prefix: str,
                replace_dict: dict = {},
                val_set: bool = False) -> pd.DataFrame:
    if not val_set:
        label = df["bg+1:00"]
        df_mod = df.drop("bg+1:00", axis=1)
    else:
        df_mod = df

    if method == "interpolate":
        df_poi = df_mod.loc[:, df_mod.columns.str.startswith(col_prefix)]
        df_poi = df_poi.interpolate(method="linear", axis=1)
        df_poi = df_poi.bfill(axis=1)
        if col_prefix == "hr":
            df_poi = df_poi.fillna(80)
        if col_prefix == "cals":
            df_poi = df_poi.fillna(4)
        df_mod.loc[:, df_mod.columns.str.startswith(col_prefix)] = df_poi

    elif method == "zero":
        df_poi = df_mod.loc[:, df_mod.columns.str.startswith(col_prefix)]
        df_poi = df_poi.fillna(0)
        df_mod.loc[:, df_mod.columns.str.startswith(col_prefix)] = df_poi

    elif method == "dict" and replace_dict != {}:
        df_poi = df_mod.loc[:, df_mod.columns.str.startswith(col_prefix)]
        df_poi = df_poi.replace(replace_dict)
        df_poi = df_poi.replace(regex=r"\D+", value=1)
        df_mod.loc[:, df_mod.columns.str.startswith(col_prefix)] = df_poi

    else:
        raise ValueError(f"Unknown method {method}")

    if not val_set:
        df_mod["bg+1:00"] = label

    return df_mod


def preprocess_df(df: pd.DataFrame,
                  activity_dict: dict,
                  is_val: bool) -> pd.DataFrame:
    df = df.copy()
    df["time"] = df["time"].apply(time2sec)

    df = none_filler(df, "interpolate", "bg", val_set=is_val)
    df = none_filler(df, "zero", "insulin", val_set=is_val)
    df = none_filler(df, "zero", "carbs", val_set=is_val)
    df = none_filler(df, "interpolate", "hr", val_set=is_val)
    df = none_filler(df, "zero", "steps", val_set=is_val)
    df = none_filler(df, "interpolate", "cals", val_set=is_val)
    df = none_filler(df, "dict", "activity", activity_dict, val_set=is_val)

    df = df.fillna(0)
    return df


# =============== Dataset 定义 ===============

class MedDataset(Dataset):
    """
    每个样本 -> (L, 8) 序列：
      维度顺序固定为：
      [0] time_offset
      [1] bg
      [2] insulin
      [3] carbs
      [4] hr
      [5] steps
      [6] cals
      [7] activity
    只保留最近 1.5 小时（-1:30 ~ 0:00）的 19 个时间步。
    """

    def __init__(self, df: pd.DataFrame, val_set: bool = False):
        super().__init__()
        self.val_set = val_set
        self.df = df
        self.tag_seq = ["bg", "insulin", "carbs", "hr", "steps", "cals", "activity"]

        self.time_block = df["time"].to_numpy()

        if not val_set:
            self.labels = torch.tensor(df["bg+1:00"].values, dtype=torch.float32)
        else:
            self.labels = None

        self.features = self._build_features()

    def _build_features(self) -> torch.Tensor:
        df = self.df
        time_block = self.time_block
        tag_seq = self.tag_seq

        data_slices = []

        for h in range(5, -1, -1):
            for m in range(55, -1, -5):
                minutes = h * 60 + m
                if minutes > 90:
                    continue  # 丢掉 -6h ~ -1.5h

                time_slice = []
                offset_seconds = minutes * 60
                time_slice.append(time_block - offset_seconds)

                minute_str = f"{m:02d}"
                for tag in tag_seq:
                    col_name = f"{tag}-{h}:{minute_str}"
                    vals = df[col_name].to_numpy()
                    time_slice.append(vals)

                data_slices.append(time_slice)

        # (L, 8, N) -> (N, L, 8)
        data_block = np.array(data_slices, dtype=np.float32)
        data_block = np.transpose(data_block, (2, 0, 1))
        return torch.from_numpy(data_block)

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, idx):
        x = self.features[idx]  # (L, 8)
        if self.labels is None:
            return x
        else:
            y = self.labels[idx]
            return x, y


class FeatureSubsetDataset(Dataset):
    """
    包装一个已有的 Dataset，只在特征维度上选择部分 feature index。
    用于 BFE 时不同特征子集的实验。
    """

    def __init__(self, base_dataset: Dataset, feature_indices, has_labels: bool = True):
        super().__init__()
        self.base = base_dataset
        self.feature_indices = feature_indices
        self.has_labels = has_labels

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        data = self.base[idx]
        if self.has_labels:
            x, y = data
            x = x[:, self.feature_indices]
            return x, y
        else:
            x = data
            x = x[:, self.feature_indices]
            return x


# =============== Conv1D 模型定义 ===============

class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, dropout: float = 0.2):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels,
                               kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels,
                               kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.resample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels else None
        )

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.resample is not None:
            residual = self.resample(residual)
        out = self.relu(out + residual)
        return out


class Conv1DRegressor(nn.Module):
    def __init__(self,
                 input_dim: int = 8,
                 channels: int = 64,
                 num_blocks: int = 4,
                 kernel_size: int = 3,
                 dropout: float = 0.3):
        super().__init__()
        blocks = []
        in_ch = input_dim
        for i in range(num_blocks):
            out_ch = channels
            blocks.append(ConvBlock(in_ch, out_ch,
                                    kernel_size=kernel_size,
                                    dropout=dropout))
            in_ch = out_ch
        self.net = nn.Sequential(*blocks)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(channels, 1),
        )

    def forward(self, x):
        x = x.float()            # (B, L, D)
        x = x.permute(0, 2, 1)   # (B, D, L)
        out = self.net(x)        # (B, C, L)
        out = self.global_pool(out).squeeze(-1)  # (B, C)
        out = self.fc(out).squeeze(-1)          # (B,)
        return out


# =============== 训练 & 评估函数 ===============

def train_and_eval_short(model: nn.Module,
                         train_loader: DataLoader,
                         val_loader: DataLoader,
                         device: torch.device,
                         num_epochs: int,
                         lr: float,
                         grad_clip: float = 1.0) -> float:
    """
    用于 BFE 的短训练版本。返回 best_val_loss。
    不保存 ckpt。
    """
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_val_loss = float("inf")

    for epoch in range(1, num_epochs + 1):
        # train
        model.train()
        train_loss_sum = 0.0
        train_samples = 0
        for X, y in train_loader:
            X = X.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            y_pred = model(X)
            loss = criterion(y_pred, y)
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            batch_size = X.size(0)
            train_loss_sum += loss.item() * batch_size
            train_samples += batch_size

        train_loss = train_loss_sum / train_samples

        # val
        model.eval()
        val_loss_sum = 0.0
        val_samples = 0
        with torch.no_grad():
            for X, y in val_loader:
                X = X.to(device)
                y = y.to(device)
                y_pred = model(X)
                loss = criterion(y_pred, y)
                batch_size = X.size(0)
                val_loss_sum += loss.item() * batch_size
                val_samples += batch_size
        val_loss = val_loss_sum / val_samples
        scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss

        print(f"[BFE] Epoch {epoch:02d}/{num_epochs:02d} "
              f"| train_loss={train_loss:.4f} "
              f"| val_loss={val_loss:.4f}")

    return best_val_loss


def train_model_final(model: nn.Module,
                      train_loader: DataLoader,
                      val_loader: DataLoader,
                      device: torch.device,
                      num_epochs: int,
                      lr: float,
                      ckpt_path: str,
                      grad_clip: float = 1.0,
                      patience: int = EARLY_STOP_PATIENCE):
    """
    用于最终模型训练，有 early stopping + ckpt 保存。
    """
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_val_loss = float("inf")
    no_improve = 0

    for epoch in range(1, num_epochs + 1):
        # train
        model.train()
        train_loss_sum = 0.0
        train_samples = 0
        pbar = tqdm(train_loader,
                    desc=f"Epoch {epoch}/{num_epochs} [Train]",
                    leave=False)
        for X, y in pbar:
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            y_pred = model(X)
            loss = criterion(y_pred, y)
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            batch_size = X.size(0)
            train_loss_sum += loss.item() * batch_size
            train_samples += batch_size

        train_loss = train_loss_sum / train_samples

        # val
        model.eval()
        val_loss_sum = 0.0
        val_samples = 0
        with torch.no_grad():
            for X, y in val_loader:
                X = X.to(device)
                y = y.to(device)
                y_pred = model(X)
                loss = criterion(y_pred, y)
                batch_size = X.size(0)
                val_loss_sum += loss.item() * batch_size
                val_samples += batch_size
        val_loss = val_loss_sum / val_samples
        scheduler.step()

        current_lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch:02d}/{num_epochs:02d} "
              f"| train_loss={train_loss:.4f} "
              f"| val_loss={val_loss:.4f} "
              f"| lr={current_lr:.6f}")

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            state = {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
            }
            torch.save(state, ckpt_path)
            print(f"  -> New best model saved to {ckpt_path}")
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch} "
                  f"(no improvement for {patience} epochs).")
            break


def predict_on_loader(model: nn.Module,
                      data_loader: DataLoader,
                      device: torch.device) -> np.ndarray:
    model.to(device)
    model.eval()
    preds_list = []
    with torch.no_grad():
        for X in data_loader:
            X = X.to(device)
            y_pred = model(X)
            preds_list.append(y_pred.cpu().numpy())
    preds = np.concatenate(preds_list, axis=0)
    return preds


# =============== Backward Feature Elimination ===============

def backward_feature_elimination(train_base: Dataset,
                                 val_base: Dataset,
                                 device: torch.device):
    """
    使用 Conv1D + 短训练做后向特征消除。
    特征组：
      time, bg, insulin, carbs, hr, steps, cals, activity
    """

    # 8 个特征对应的 index（跟 MedDataset 里顺序对齐）
    feature_groups = {
        "time": [0],
        "bg": [1],
        "insulin": [2],
        "carbs": [3],
        "hr": [4],
        "steps": [5],
        "cals": [6],
        "activity": [7],
    }

    def indices_from_names(names):
        idx = []
        for n in names:
            idx.extend(feature_groups[n])
        return sorted(idx)

    def eval_feature_set(active_names):
        idxs = indices_from_names(active_names)
        print(f"  -> Evaluating feature set: {active_names} (dims={len(idxs)})")

        train_ds = FeatureSubsetDataset(train_base, idxs, has_labels=True)
        val_ds = FeatureSubsetDataset(val_base, idxs, has_labels=True)

        train_loader = DataLoader(train_ds,
                                  batch_size=SELECTION_BATCH_SIZE,
                                  shuffle=True)
        val_loader = DataLoader(val_ds,
                                batch_size=SELECTION_BATCH_SIZE,
                                shuffle=False)

        model = Conv1DRegressor(
            input_dim=len(idxs),
            channels=64,
            num_blocks=4,
            kernel_size=3,
            dropout=0.3,
        )
        best_val = train_and_eval_short(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            num_epochs=SELECTION_EPOCHS,
            lr=SELECTION_LR,
            grad_clip=GRAD_CLIP,
        )
        print(f"  -> Best val_loss with {active_names}: {best_val:.4f}")
        return best_val

    active_names = list(feature_groups.keys())
    print("=== BFE: Initial evaluation with all features ===")
    current_best = eval_feature_set(active_names)
    print(f"Initial val_loss with all features: {current_best:.4f}")

    while True:
        print("\n=== BFE: New iteration ===")
        print(f"Current active features: {active_names}")
        improved = False
        best_candidate_loss = current_best
        best_feature_to_remove = None

        for name in active_names:
            candidate = [n for n in active_names if n != name]
            if not candidate:
                continue
            print(f"\nTry removing feature group: {name}")
            val_loss = eval_feature_set(candidate)
            if val_loss < best_candidate_loss - 1e-3:  # 容差
                improved = True
                best_candidate_loss = val_loss
                best_feature_to_remove = name

        if not improved:
            print("\nNo removal leads to improvement. Stopping BFE.")
            break

        print(f"\nRemove feature group '{best_feature_to_remove}' "
              f"-> val_loss improved from {current_best:.4f} to {best_candidate_loss:.4f}")
        active_names.remove(best_feature_to_remove)
        current_best = best_candidate_loss

    selected_indices = indices_from_names(active_names)
    print("\n=== BFE Finished ===")
    print(f"Selected feature groups: {active_names}")
    print(f"Best val_loss during selection: {current_best:.4f}")
    print(f"Selected feature indices: {selected_indices}")
    return active_names, selected_indices, current_best


# =============== 主函数 ===============

def main():
    set_seed(2024)
    device = get_device()

    print("Loading CSVs...")
    train_df_raw = pd.read_csv(TRAIN_PATH, index_col="id")
    test_df_raw = pd.read_csv(TEST_PATH, index_col="id")

    print("Preprocessing...")
    activity_dict = activity_dict_gen(ACT_PATH)
    train_df = preprocess_df(train_df_raw, activity_dict, is_val=False)
    test_df = preprocess_df(test_df_raw, activity_dict, is_val=True)

    full_train_dataset = MedDataset(train_df, val_set=False)
    print(f"Full train dataset size: {len(full_train_dataset)}")

    # 固定一次 train/val 划分，BFE 过程中一直用这同一划分
    num_samples = len(full_train_dataset)
    train_size = int(0.8 * num_samples)
    val_size = num_samples - train_size
    train_base, val_base = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    print(f"Train subset size for BFE: {len(train_base)}")
    print(f"Val subset size for BFE:   {len(val_base)}")

    # 1. 做 Backward Feature Elimination
    selected_names, selected_indices, bfe_best_loss = backward_feature_elimination(
        train_base=train_base,
        val_base=val_base,
        device=device,
    )

    # 2. 用 BFE 得到的特征，再训练一个正式 Conv1D 模型（同样用这 80/20 划分）
    print("\n=== Training final Conv1D with selected features ===")
    print(f"Selected feature groups: {selected_names}")
    print(f"Selected feature indices: {selected_indices}")

    train_final_ds = FeatureSubsetDataset(train_base, selected_indices, has_labels=True)
    val_final_ds = FeatureSubsetDataset(val_base, selected_indices, has_labels=True)

    train_loader = DataLoader(train_final_ds,
                              batch_size=FINAL_BATCH_SIZE,
                              shuffle=True)
    val_loader = DataLoader(val_final_ds,
                            batch_size=FINAL_BATCH_SIZE,
                            shuffle=False)

    model = Conv1DRegressor(
        input_dim=len(selected_indices),
        channels=64,
        num_blocks=4,
        kernel_size=3,
        dropout=0.3,
    )
    ckpt_path = os.path.join(BASE_DIR, "conv1d_bfe_best.ckpt")

    train_model_final(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_epochs=FINAL_EPOCHS,
        lr=FINAL_LR,
        ckpt_path=ckpt_path,
        grad_clip=GRAD_CLIP,
        patience=EARLY_STOP_PATIENCE,
    )

    # 3. 用最优 BFE Conv1D 模型在 test.csv 上推理，生成提交
    print("\n=== Inference on test set with selected features ===")
    best_state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(best_state["model_state"])

    test_full = MedDataset(test_df, val_set=True)
    test_final_ds = FeatureSubsetDataset(test_full, selected_indices, has_labels=False)
    test_loader = DataLoader(test_final_ds,
                             batch_size=FINAL_BATCH_SIZE,
                             shuffle=False)

    preds = predict_on_loader(model, test_loader, device)

    sub_df = pd.read_csv(SUB_PATH, index_col="id")
    sub_df["bg+1:00"] = preds
    out_name = "out_conv1d_bfe_1p5h.csv"
    out_path = os.path.join(BASE_DIR, out_name)
    sub_df.to_csv(out_path)
    print(f"Submission file saved to: {out_path}")


if __name__ == "__main__":
    main()
