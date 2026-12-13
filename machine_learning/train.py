from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

BASE_DIR = Path(__file__).resolve().parent
TRAIN_CSV_PATH = BASE_DIR / "train_data" / "train.csv"
MODEL_PATH = BASE_DIR / "model" / "priority_model.joblib"


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["text", "priority"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["priority"] = df["priority"].astype(str).str.strip()
    df = df[df["text"] != ""]
    df = df[df["priority"] != ""]
    if df.empty:
        raise ValueError("訓練資料清理後為空，請檢查 train.csv 的 text 與 priority 欄位。")
    return df


def build_vectorizer() -> HashingVectorizer:
    return HashingVectorizer(
        analyzer="char_wb",
        ngram_range=(1, 3),
        n_features=2**16,
        alternate_sign=False,
    )


def build_class_weight_dict(all_classes: np.ndarray, y_series: pd.Series) -> dict:
    # 針對 y_series 中實際出現的類別計算 balanced 權重，未出現的類別給 1.0
    present_classes = np.array(sorted(y_series.unique()))
    weights = compute_class_weight(
        class_weight="balanced",
        classes=present_classes,
        y=y_series.to_numpy(),
    )
    weight_map = {str(c): 1.0 for c in all_classes}
    for c, w in zip(present_classes, weights):
        weight_map[str(c)] = float(w)
    return weight_map


def main():
    if not TRAIN_CSV_PATH.exists():
        raise FileNotFoundError(f"找不到訓練資料檔：{TRAIN_CSV_PATH}")

    df = load_and_clean_data(TRAIN_CSV_PATH)
    X = df["text"]
    y = df["priority"]

    if MODEL_PATH.exists():
        print(f"偵測到舊模型檔，載入中：{MODEL_PATH}")
        bundle = joblib.load(MODEL_PATH)
        vectorizer = bundle["vectorizer"]
        clf = bundle["model"]
        known_classes = np.array(
            sorted(set(str(c) for c in clf.classes_).union(set(y.unique())))
        )
        clf.class_weight = build_class_weight_dict(known_classes, y)
        is_continuing = True
    else:
        print("未偵測到舊模型檔，將建立新模型並從頭訓練。")
        vectorizer = build_vectorizer()
        known_classes = np.array(sorted(y.unique()))
        class_weight_dict = build_class_weight_dict(known_classes, y)
        clf = SGDClassifier(
            loss="log_loss",
            class_weight=class_weight_dict,
            random_state=42,
        )
        is_continuing = False

    num_classes = y.nunique()
    min_class_count = y.value_counts().min()

    if len(df) >= num_classes * 2 and min_class_count >= 2:
        val_size = max(num_classes, int(round(len(df) * 0.2)))
        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=val_size,
            random_state=42,
            stratify=y,
        )
        X_train_vec = vectorizer.transform(X_train)
        X_val_vec = vectorizer.transform(X_val)

        for _ in range(5):
            clf.partial_fit(X_train_vec, y_train, classes=known_classes)

        val_preds = clf.predict(X_val_vec)
        print("=== 驗證集評估報告 ===")
        print(classification_report(y_val, val_preds, zero_division=0))

        X_full_vec = vectorizer.transform(X)
        for _ in range(3):
            clf.partial_fit(X_full_vec, y, classes=known_classes)
    else:
        print("資料量較少，直接使用全部訓練資料更新模型。")
        X_full_vec = vectorizer.transform(X)
        for _ in range(5):
            clf.partial_fit(X_full_vec, y, classes=known_classes)

    joblib.dump(
        {
            "vectorizer": vectorizer,
            "model": clf,
            "classes": clf.classes_,
        },
        MODEL_PATH,
    )
    mode_text = "接續訓練完成" if is_continuing else "全新模型建立完成"
    print(f"{mode_text}，已輸出模型檔")

if __name__ == "__main__":
    main()