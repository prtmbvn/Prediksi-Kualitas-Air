# train-evaluate-models/train_and_save.py
import argparse, os, re, json, math
from typing import List, Optional, Tuple, Dict
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
import joblib

LABEL_CANDIDATES = ["status_mutu_air", "status", "label", "kelas", "kualitas"]

# -------------------------- IO & Parsing --------------------------

def read_csv_safe(path: str, sep: Optional[str], encoding: Optional[str]) -> pd.DataFrame:
    """Baca CSV dengan opsi manual atau fallback toleran."""
    kwargs = dict(engine="python", on_bad_lines="skip")
    if sep: kwargs["sep"] = sep
    if encoding: kwargs["encoding"] = encoding
    try:
        return pd.read_csv(path, **kwargs)
    except Exception as e:
        # fallback tanpa sep (biar auto-detector mencoba), tetap toleran
        kwargs.pop("sep", None)
        try:
            return pd.read_csv(path, **kwargs)
        except Exception as e2:
            raise RuntimeError(f"Gagal membaca CSV: {e}\nFallback error: {e2}")

# -------------------------- Helpers --------------------------

def convert_mixed_number(s):
    """Konversi angka dengan variasi pemisah ribuan/desimal → float; selain itu → NaN."""
    if pd.isna(s): return np.nan
    x = str(s).strip()
    if x == "" or x.lower() in {"nan", "none", "null"}: return np.nan
    x = x.replace(" ", "")
    # 1.234,56 -> 1234.56
    if re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+,\d+", x):
        x = x.replace(".", "").replace(",", ".")
    # 12,5 -> 12.5
    elif re.fullmatch(r"-?\d+,\d+", x):
        x = x.replace(",", ".")
    # 1,234.56 -> 1234.56
    elif re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", x):
        x = x.replace(",", "")
    try:
        val = float(x)
        if math.isinf(val):  # ubah inf/-inf jadi NaN
            return np.nan
        return val
    except Exception:
        return np.nan

def detect_label(df: pd.DataFrame, override: Optional[str]) -> str:
    if override and override in df.columns:
        return override
    for c in LABEL_CANDIDATES:
        if c in df.columns:
            return c
    # fallback: object low-cardinality
    for c in df.columns:
        if df[c].dtype == "object" and df[c].nunique() <= max(10, int(0.05 * len(df))):
            return c
    raise ValueError("Kolom label tidak ditemukan. Gunakan --label untuk tentukan target.")

def select_numeric_like(df: pd.DataFrame, label: str) -> List[str]:
    X = df.drop(columns=[label], errors="ignore")
    cols = []
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            cols.append(c)
        else:
            v = X[c].dropna().astype(str)
            if len(v) > 0 and (v.str.contains(r"\d").mean() >= 0.5):
                cols.append(c)
    if not cols:
        raise ValueError("Tidak ada fitur numerik terdeteksi.")
    return cols

def drop_all_nan_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Hapus baris yang semua fitur NaN (sebelum imputer)."""
    return frame.dropna(axis=0, how="all")

def check_label_validity(y: pd.Series) -> None:
    n_classes = y.nunique()
    if n_classes < 2:
        raise ValueError(f"Jumlah kelas target harus >= 2, ditemukan {n_classes}.")
    # Warning ringan untuk imbalance berat
    counts = y.value_counts(normalize=True)
    if counts.iloc[0] > 0.8:
        print(f"[WARN] Imbalance berat: kelas terbanyak {counts.index[0]} = {counts.iloc[0]*100:.1f}%")

# -------------------------- Training Core --------------------------

def main(args):
    # 1) Load
    df = read_csv_safe(args.train_csv, sep=args.sep, encoding=args.encoding)

    # 2) Label & fitur
    label = detect_label(df, args.label)
    num_cols = select_numeric_like(df, label)

    # 3) Konversi angka (koma/titik → float) & bersihkan nilai mustahil (opsional: bisa tambahkan batas fisik)
    for c in num_cols:
        df[c] = df[c].map(convert_mixed_number)

    # 4) Bersihkan target
    df[label] = df[label].astype(str).str.strip()
    df = df[df[label].notna() & (df[label] != "")].copy()

    # 5) Buang baris fitur all-NaN lalu cast numerik aman
    X = df[num_cols].copy()
    X = drop_all_nan_rows(X)
    # Samakan y setelah drop baris di X
    df = df.loc[X.index]
    y_raw = df[label]

    # Validasi label
    check_label_validity(y_raw)

    # 6) Encode label
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    # 7) Split (stratify jika memungkinkan)
    try:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=args.test_size, random_state=args.seed, stratify=y
        )
    except ValueError:
        print("[WARN] Stratify gagal → split biasa.")
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=args.test_size, random_state=args.seed)

    # 8) Preprocess + Models
    pre = ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler())
        ]), num_cols)
    ])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=300, multi_class="auto"),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    }

    os.makedirs(args.models_dir, exist_ok=True)
    metrics: Dict[str, Dict] = {}

    for name, clf in models.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(Xtr, ytr)
        yhat = pipe.predict(Xte)

        acc = accuracy_score(yte, yhat)
        f1m = f1_score(yte, yhat, average="macro")
        cm = confusion_matrix(yte, yhat)
        cr = classification_report(yte, yhat, target_names=le.classes_, zero_division=0, output_dict=True)

        print("\n==============================")
        print(name)
        print(f"Accuracy : {acc:.4f} | F1-macro : {f1m:.4f}")
        print("Confusion Matrix:\n", cm)
        # ringkas print
        print(f"Macro F1 detail: precision={cr['macro avg']['precision']:.3f}, recall={cr['macro avg']['recall']:.3f}")

        payload = {
            "pipeline": pipe,
            "label_encoder": le,
            "classes": le.classes_,
            "num_features": num_cols,
            "label_col": label,
        }
        joblib.dump(payload, os.path.join(args.models_dir, f"{name.replace(' ', '_').lower()}.joblib"))

        metrics[name] = {
            "accuracy": float(acc),
            "f1_macro": float(f1m),
            "cm": cm.tolist(),
            "report": cr,  # simpan per-kelas juga
        }

    # 9) Simpan metadata global
    meta = {
        "label_col": label,
        "num_features": num_cols,
        "classes": le.classes_.tolist(),
        "test_size": args.test_size,
        "random_state": args.seed,
        "models": {n: f"{n.replace(' ', '_').lower()}.joblib" for n in models},
        "metrics": metrics
    }
    with open(os.path.join(args.models_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n✅ Selesai. Artefak di folder:", os.path.abspath(args.models_dir))

# -------------------------- CLI --------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", required=True, help="Path ke dataset training (.csv)")
    ap.add_argument("--label", default=None, help="Nama kolom target (opsional, auto-detect jika kosong)")
    ap.add_argument("--sep", default=None, help="Delimiter CSV (opsional, contoh: , ; \\t)")
    ap.add_argument("--encoding", default=None, help="Encoding CSV (opsional, contoh: utf-8, latin-1)")
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models_dir", default="models")
    args = ap.parse_args()
    main(args)
