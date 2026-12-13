from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "priority_model.joblib"
TEST_CSV_PATH = BASE_DIR / "test_data" / "test.csv"
OUTPUT_CSV_PATH = BASE_DIR / "target_data" / "predictions.csv"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"找不到模型檔：{MODEL_PATH}。請先執行訓練程式產生模型檔。"
        )

    if not TEST_CSV_PATH.exists():
        raise FileNotFoundError(f"找不到測試資料檔：{TEST_CSV_PATH}")

    # 1. 載入訓練好的模型與向量器
    bundle = joblib.load(MODEL_PATH)
    vectorizer = bundle["vectorizer"]
    clf = bundle["model"]

    # 2. 讀取 test.csv
    test_df = pd.read_csv(TEST_CSV_PATH)
    if "text" not in test_df.columns:
        raise ValueError("test.csv 缺少 'text' 欄位，請確認欄位名稱。")

    # 保留原始資料列，僅對非空文字做轉換
    texts = test_df["text"].fillna("").astype(str)
    X_test_vec = vectorizer.transform(texts)

    # 3. 預測優先級別
    preds = clf.predict(X_test_vec)
    test_df["predicted_priority"] = preds

    # 若模型支援 predict_proba，順便附上最高類別的信心機率（方便人工抽查）
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X_test_vec)
        test_df["confidence"] = probs.max(axis=1).round(4)

    # 4. 輸出結果 CSV
    test_df.to_csv(OUTPUT_CSV_PATH, index=False, encoding="utf-8-sig")
    print(f"預測完成，已輸出結果檔案")

if __name__ == "__main__":
    main()