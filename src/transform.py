import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm.auto import tqdm

# =========================
# 0. 基本配置
# =========================

# 你的本地数据目录（如果你以后挪位置，只改这里就行）
BASE_DIR = os.environ.get("GLUCOSE_DATA_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TRAIN_PATH = os.path.join(BASE_DIR, "train.csv")
TEST_PATH = os.path.join(BASE_DIR, "test.csv")
SUB_PATH = os.path.join(BASE_DIR, "sample_submission.csv")
ACT_PATH = os.path.join(BASE_DIR, "activities.txt")


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    # 优先用 Apple MPS（M2 / M1 系列）
    if torch.backends.mps.is_available():
        print("Using Apple MPS device")
        return torch.device("mps")
    elif torch.cuda.is_available():
        print("Using CUDA device")
        return torch.device("cuda")
    else:
        print("Using CPU device")
        return torch.device("cpu")


# =========================
# 1. 数据预处理相关函数
# =========================

def activity_dict_gen(path: str = ACT_PATH):
    """
    读取 activities.txt，把每一种运动映射到整数 id：
    NaN -> 0，第一行 -> 1，第二行 -> 2，...
    """
    activity_dict = {np.nan: 0}
    count = 1  # 0 留给 None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            activity_dict[line.rstrip("\n")] = count
            count += 1
    return activity_dict


def time2sec(x: str) -> int:
    """
    "HH:MM:SS" -> 当天第几秒
    """
    h, m, s = x.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def none_filler(df: pd.DataFrame,
                method: str,
                col_prefix: str,
                replace_dict: dict = {},
                val_set: bool = False) -> pd.DataFrame:
    """
    填补缺失值：
      - "interpolate": 沿着时间轴线性插值 + bfill
      - "zero": 用 0 填
      - "dict": 使用 replace_dict（针对 activity）
    注意：训练集里有标签 bg+1:00，要临时拿出来再放回去。
    """
    if not val_set:
        label = df["bg+1:00"]
        df_mod = df.drop("bg+1:00", axis=1)
    else:
        df_mod = df

    if method == "interpolate":
        df_poi = df_mod.loc[:, df_mod.columns.str.startswith(col_prefix)]
        df_poi = df_poi.interpolate(method="linear", axis=1)
        df_poi = df_poi.bfill(axis=1)

        # 对少数还填不上的再给个默认值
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
        # 不是数字的（奇怪字符）全部替成 1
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
    """
    对 train/test 都执行同一套路的预处理。
    is_val=True 时说明没有标签（test.csv）。
    """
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


# =========================
# 2. Dataset：只保留最近 1.5 小时
# =========================

class MedDataset(Dataset):
    """
    把一整行扁平特征（bg-5:55 ~ bg-0:00 等） -> (L, 8) 序列：
        8 维 = [time_offset, bg, insulin, carbs, hr, steps, cals, activity]
    我们只保留最近 1.5 小时：[-1:30, ..., -0:00]，总共 19 个时间步。
    """

    def __init__(self, df: pd.DataFrame, val_set: bool = False):
        super().__init__()
        self.val_set = val_set
        self.df = df
        self.tag_seq = ["bg", "insulin", "carbs", "hr", "steps", "cals", "activity"]

        # time_block: 所有样本的 time（秒）
        self.time_block = df["time"].to_numpy()

        if not val_set:
            self.labels = torch.tensor(df["bg+1:00"].values, dtype=torch.float32)
        else:
            self.labels = None

        # 预先把所有特征算好：形状 (N, L, 8)
        self.features = self._build_features()

    def _build_features(self) -> torch.Tensor:
        df = self.df
        time_block = self.time_block
        tag_seq = self.tag_seq

        # data_slices 用 list 堆，最后一次性转成 numpy
        data_slices = []

        # 原始是 h: 5..0; m: 55..0，每 5 分钟一个点，共 72 个时间步
        # 我们只保留 h*60 + m <= 90 的部分，也就是最近 1.5 小时
        for h in range(5, -1, -1):
            for m in range(55, -1, -5):
                minutes = h * 60 + m
                if minutes > 90:
                    continue  # 丢掉 -6h 到 -1.5h 之前的历史

                time_slice = []

                # 把 time 特征统一成“秒”为单位：time (sec) - offset (sec)
                offset_seconds = minutes * 60
                time_slice.append(time_block - offset_seconds)

                # 对应时刻的 bg/insulin/.../activity
                minute_str = f"{m:02d}"
                for tag in tag_seq:
                    col_name = f"{tag}-{h}:{minute_str}"
                    vals = df[col_name].to_numpy()
                    time_slice.append(vals)

                data_slices.append(time_slice)

        # data_slices: list 长度 L，每个元素形状 (8, N)
        data_block = np.array(data_slices, dtype=np.float32)  # (L, 8, N)

        # 转成 (N, L, 8)
        data_block = np.transpose(data_block, (2, 0, 1))  # (样本数, 时间步, 特征数)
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


# =========================
# 3. 模型定义：LSTM & Transformer
# =========================

class LSTMRegressor(nn.Module):
    def __init__(self,
                 input_dim: int = 8,
                 hidden_dim: int = 128,
                 mlp_hidden_dim: int = 256,
                 num_layers: int = 1,
                 bidirectional: bool = True,
                 dropout: float = 0.4):
        super().__init__()

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )

        fc_input_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc = nn.Sequential(
            nn.Linear(fc_input_dim, mlp_hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, 1),
        )

    def forward(self, x):
        """
        x: (B, L, input_dim)
        """
        x = x.float()
        _, (h_n, _) = self.lstm(x)  # h_n: (num_layers * num_directions, B, H)

        if self.lstm.bidirectional:
            # 最后一层前向 + 后向拼起来
            last_fwd = h_n[-2]  # (B, H)
            last_bwd = h_n[-1]  # (B, H)
            h_cat = torch.cat([last_fwd, last_bwd], dim=1)  # (B, 2H)
        else:
            h_cat = h_n[-1]  # (B, H)

        out = self.fc(h_cat).squeeze(-1)  # (B,)
        return out


class TransformerRegressor(nn.Module):
    def __init__(
        self,
        input_dim: int = 8,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        max_len: int = 72,  # 位置编码最大长度，19 << 72，安全
    ):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, d_model)

        # 简单可学习的位置编码：(1, max_len, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_len, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,  # 输入输出都是 (B, L, D)
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.fc = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, 1),
        )

    def forward(self, x):
        """
        x: (B, L, input_dim) 或 (L, input_dim) 单样本
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)

        x = x.float()
        B, L, _ = x.shape

        h = self.input_proj(x)  # (B, L, d_model)

        # 位置编码：只取前 L 个
        pos = self.pos_embedding[:, :L, :]
        h = h + pos

        # Transformer Encoder
        h = self.encoder(h)  # (B, L, d_model)

        # 对时间维平均池化
        pooled = h.mean(dim=1)  # (B, d_model)

        out = self.fc(pooled).squeeze(-1)  # (B,)
        return out


# =========================
# 4. 训练 & 推理
# =========================

def train_model(model: nn.Module,
                train_loader: DataLoader,
                val_loader: DataLoader,
                device: torch.device,
                num_epochs: int = 10,
                lr: float = 1e-3,
                ckpt_path: str = None):
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_val_loss = float("inf")

    for epoch in range(1, num_epochs + 1):
        # -------- Train --------
        model.train()
        train_loss_sum = 0.0
        train_samples = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs} [Train]", leave=False)
        for X, y in pbar:
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            y_pred = model(X)
            loss = criterion(y_pred, y)
            loss.backward()
            optimizer.step()

            batch_size = X.size(0)
            train_loss_sum += loss.item() * batch_size
            train_samples += batch_size

        train_loss = train_loss_sum / train_samples

        # -------- Validation --------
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

        # 保存最优模型
        if ckpt_path is not None and val_loss < best_val_loss:
            best_val_loss = val_loss
            state = {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
            }
            torch.save(state, ckpt_path)
            print(f"  -> New best model saved to {ckpt_path}")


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


# =========================
# 5. 主函数：加载数据 -> 训练 -> 生成提交
# =========================

def main():
    set_seed(2024)
    device = get_device()

    # ---------- 读取原始数据 ----------
    print("Loading CSVs...")
    train_df_raw = pd.read_csv(TRAIN_PATH, index_col="id")
    test_df_raw = pd.read_csv(TEST_PATH, index_col="id")

    # ---------- 预处理 ----------
    print("Preprocessing...")
    activity_dict = activity_dict_gen(ACT_PATH)
    train_df = preprocess_df(train_df_raw, activity_dict, is_val=False)
    test_df = preprocess_df(test_df_raw, activity_dict, is_val=True)

    # ---------- 构建 Dataset & DataLoader ----------
    train_dataset = MedDataset(train_df, val_set=False)
    test_dataset = MedDataset(test_df, val_set=True)

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Test dataset  size: {len(test_dataset)}")

    # 8:2 划分 train / val
    num_samples = len(train_dataset)
    train_size = int(0.8 * num_samples)
    val_size = num_samples - train_size

    train_ds, val_ds = random_split(
        train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    batch_size = 128
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # ---------- 选择模型：LSTM 或 Transformer ----------
    # 你可以在这里改成 "lstm" 看对比效果
    model_type = "transformer"  # "transformer" or "lstm"

    if model_type == "transformer":
        model = TransformerRegressor(
            input_dim=8,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.1,
            max_len=72,
        )
        ckpt_path = os.path.join(BASE_DIR, "transformer_best.ckpt")
        lr = 1e-3
        num_epochs = 15
    else:
        model = LSTMRegressor(
            input_dim=8,
            hidden_dim=128,
            mlp_hidden_dim=256,
            num_layers=1,
            bidirectional=True,
            dropout=0.4,
        )
        ckpt_path = os.path.join(BASE_DIR, "lstm_best.ckpt")
        lr = 1e-3
        num_epochs = 15

    print(f"Using model: {model_type}")
    print(model)

    # ---------- 训练 ----------
    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_epochs=num_epochs,
        lr=lr,
        ckpt_path=ckpt_path,
    )

    # ---------- 用最优模型在 test.csv 上做预测并生成提交 ----------
    make_submission = True
    if make_submission:
        print("Loading best checkpoint and running inference on test set...")
        best_state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(best_state["model_state"])

        preds = predict_on_loader(model, test_loader, device)

        sub_df = pd.read_csv(SUB_PATH, index_col="id")
        sub_df["bg+1:00"] = preds

        out_name = f"out_{model_type}.csv"
        out_path = os.path.join(BASE_DIR, out_name)
        sub_df.to_csv(out_path)
        print(f"Submission file saved to: {out_path}")


if __name__ == "__main__":
    main()
