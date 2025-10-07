import io
import pandas as pd

def load_csv_safely(file_like, encodings=("utf-8-sig","utf-8","latin-1"),
                    seps=(",", ";", "\t", "|")):
    """
    Coba beberapa encoding & delimiter sampai kolom > 1.
    NOTE: ini hanya pembacaan aman untuk EDA awal (belum cleaning berat).
    """
    content = file_like.read()
    raw = content if isinstance(content, (bytes, bytearray)) else str(content).encode("utf-8", errors="ignore")
    last_err = None
    used_enc = None
    used_sep = None
    for enc in encodings:
        try:
            txt = raw.decode(enc, errors="ignore")
        except Exception as e:
            last_err = e
            continue
        for sep in seps:
            try:
                df = pd.read_csv(io.StringIO(txt), sep=sep, engine="python")
                if df.shape[1] > 1:  # sanity minimal
                    used_enc, used_sep = enc, sep
                    info = {"rows": len(df), "cols": df.shape[1], "encoding": used_enc, "sep": used_sep}
                    return df, info
            except Exception as e:
                last_err = e
                continue
    raise RuntimeError(f"Gagal membaca CSV. Error terakhir: {last_err}")

def basic_profile(df: pd.DataFrame):
    return {
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "columns": list(df.columns),
        "nulls": {c: int(df[c].isna().sum()) for c in df.columns}
    }
