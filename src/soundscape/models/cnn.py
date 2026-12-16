"""Log-Mel spektrogramlar üzerinde küçük bir CNN (deney; uygulama SVM'i kullanır).

Kurulum:     pip install -r requirements-cnn.txt   (PyTorch; CPU yeterli)
Çalıştırma:  python -m soundscape.models.cnn

SVM, elle tasarlanmış 264 özellikle (MFCC ortalamaları vb.) çalışır. CNN ise
spektrogramı bir görüntü gibi alır ve hangi desenlere bakacağını kendisi
öğrenir. Deneyin sorusu: bu veri boyutunda (yaklaşık 1 000 eğitim kaydı)
derin öğrenme, özellik mühendisliğini geçebilir mi?

1. ``features.npz`` içindeki her kayıt için 64 bantlı log-Mel spektrogram
   çıkarılır ve ``data/features/logmel.npz`` olarak saklanır (bir kez).
2. ``train.py`` ile AYNI grup bölmesi kullanılır; sonuçlar doğrudan
   karşılaştırılabilir.
3. Ağ eğitim verisiyle eğitilir; doğrulama makro F1 değeri en yüksek tur
   saklanır (erken durdurma). Test verisi en sonda yalnızca bir kez kullanılır.
4. Sonuçlar ``docs/sonuclar/cnn.json`` ve ``cnn_karisiklik_matrisi.png``
   olarak yazılır, ``ozet.md`` güncellenir. Ağırlıklar ``models/cnn.pt``
   (git'e eklenmez).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import librosa
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import classification_report

from soundscape.audio.preprocess import load_audio
from soundscape.config import CLASSES, FEATURES_DIR, MODELS_DIR, PROJECT_ROOT, RESULTS_DIR, SAMPLE_RATE
from soundscape.models.evaluate import plot_confusion_matrix
from soundscape.models.summary import save_json, write_summary

N_MELS = 64
HOP = 512
FRAMES = 431  # 10 sn, 22 050 Hz, 512 örnek adım
LOGMEL_PATH = FEATURES_DIR / "logmel.npz"
SEED = 42


# --- Girdi: log-Mel spektrogram (PyTorch gerektirmez) --------------------------------
def logmel(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """dB cinsinden log-Mel spektrogram, boyutu (N_MELS, FRAMES).

    Uygulamadaki grafiğin aksine her kaydın en yüksek değerine göre değil,
    sabit bir referansa göre ölçülür: sesin genel yüksekliği de bir ipucu.
    """
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=HOP, n_mels=N_MELS)
    return fix_length(librosa.power_to_db(mel, ref=1.0, top_db=None).astype(np.float32))


def fix_length(S: np.ndarray, frames: int = FRAMES) -> np.ndarray:
    """Zaman eksenini ``frames`` uzunluğuna keser ya da sessizlikle doldurur."""
    if S.shape[1] >= frames:
        return S[:, :frames]
    return np.pad(S, ((0, 0), (0, frames - S.shape[1])), constant_values=S.min())


def build_logmel_table(paths: np.ndarray, out: Path = LOGMEL_PATH) -> np.ndarray:
    """Her dosyanın log-Mel spektrogramını çıkarır ve önbelleğe yazar."""
    def one(p: str) -> np.ndarray:
        y, sr = load_audio(PROJECT_ROOT / p)
        return logmel(y, sr)

    specs = Parallel(n_jobs=-1)(delayed(one)(p) for p in paths)
    S = np.stack(specs).astype(np.float16)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, S=S, paths=np.asarray(paths))
    return S


def load_logmel(paths: np.ndarray) -> np.ndarray:
    if LOGMEL_PATH.exists():
        with np.load(LOGMEL_PATH, allow_pickle=False) as d:
            if np.array_equal(d["paths"], paths):
                return d["S"].astype(np.float32)
    print(f"Log-Mel spektrogramlar çıkarılıyor ({len(paths)} dosya, bir kez yapılır)...")
    return build_logmel_table(paths).astype(np.float32)


# --- Ağ ---------------------------------------------------------------------------------
def build_model(n_classes: int):
    """Dört evrişim bloğu (16-32-64-128 kanal) + genel ortalama havuzlama."""
    from torch import nn

    def block(cin: int, cout: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.1),
        )

    return nn.Sequential(
        block(1, 16), block(16, 32), block(32, 64), block(64, 128),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes),
    )


def _augment(xb, rng: np.random.Generator):
    """Zamanda kaydırma ve SpecAugment benzeri maskeler (yalnızca eğitimde)."""
    import torch

    xb = xb.clone()
    for i in range(xb.shape[0]):
        xb[i] = torch.roll(xb[i], int(rng.integers(xb.shape[-1])), dims=-1)
        f = int(rng.integers(0, 9))
        f0 = int(rng.integers(0, N_MELS - f + 1))
        xb[i, :, f0:f0 + f, :] = 0
        t = int(rng.integers(0, 41))
        t0 = int(rng.integers(0, xb.shape[-1] - t + 1))
        xb[i, :, :, t0:t0 + t] = 0
    return xb


def _predict(model, X, batch: int = 64) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(torch.softmax(model(torch.from_numpy(X[i:i + batch])), dim=1).numpy())
    return np.concatenate(out)


def _macro_f1(y_true, y_pred) -> tuple[float, float]:
    r = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return r["macro avg"]["f1-score"], r["accuracy"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Log-Mel spektrogram üzerinde CNN deneyi")
    parser.add_argument("--epochs", type=int, default=60, help="en fazla tur sayısı")
    parser.add_argument("--patience", type=int, default=12, help="iyileşme olmazsa kaç turda durulsun")
    args = parser.parse_args(argv)

    try:
        import torch
    except ImportError as exc:
        raise SystemExit("PyTorch kurulu değil: pip install -r requirements-cnn.txt") from exc

    from soundscape.data.features_table import load_feature_table
    from soundscape.models.train import check_split, group_split

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    data = load_feature_table()
    y_all, groups, paths = data["y"], data["groups"], data["paths"]
    train, val, test = group_split(groups)
    check_split(y_all, groups, train, val, test)

    S = load_logmel(paths)
    mean = S[train].mean(axis=(0, 2), keepdims=True)
    std = S[train].std(axis=(0, 2), keepdims=True) + 1e-6
    X = ((S - mean) / std)[:, None, :, :].astype(np.float32)

    classes = np.array(sorted(set(y_all)))
    index = {c: i for i, c in enumerate(classes)}
    y = np.array([index[c] for c in y_all])
    counts = np.bincount(y[train], minlength=len(classes))
    weights = torch.tensor(len(train) / (len(classes) * counts), dtype=torch.float32)

    model = build_model(len(classes))
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    print(f"CNN: {n_params:,} parametre; eğitim {len(train)}, doğrulama {len(val)}, test {len(test)} kayıt")
    best = {"f1": -1.0}
    start = time.perf_counter()
    epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(train)
        for i in range(0, len(order), 32):
            idx = order[i:i + 32]
            xb = _augment(torch.from_numpy(X[idx]), rng)
            loss = loss_fn(model(xb), torch.from_numpy(y[idx]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_pred = _predict(model, X[val]).argmax(axis=1)
        f1, acc = _macro_f1(y[val], val_pred)
        improved = f1 > best["f1"]
        if improved:
            best = {"f1": f1, "acc": acc, "epoch": epoch,
                    "state": {k: v.clone() for k, v in model.state_dict().items()}}
        print(f"tur {epoch:>2} | doğrulama makro F1 {f1:.3f} | doğruluk {acc:.3f}"
              f"{'  *' if improved else ''} | {time.perf_counter() - start:.0f} sn")
        if epoch - best["epoch"] >= args.patience:
            print(f"{args.patience} turdur iyileşme yok, duruluyor.")
            break
    train_seconds = time.perf_counter() - start

    model.load_state_dict(best["state"])
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best["state"], "classes": classes.tolist(), "mean": mean, "std": std},
               MODELS_DIR / "cnn.pt")

    t0 = time.perf_counter()
    test_proba = _predict(model, X[test])
    ms_per_clip = 1000 * (time.perf_counter() - t0) / len(test)
    test_pred = classes[test_proba.argmax(axis=1)]
    report = classification_report(y_all[test], test_pred, output_dict=True, zero_division=0)

    labels = [c for c in CLASSES if c in index]
    fig = plot_confusion_matrix(y_all[test], test_pred, labels,
                                title=f"CNN (Log-Mel) · test verisi ({len(test)} kayıt)")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / "cnn_karisiklik_matrisi.png", facecolor="white")

    test_f1 = report["macro avg"]["f1-score"]
    svm_path = RESULTS_DIR / "sonuclar.json"
    note = ""
    if svm_path.exists():
        svm = json.loads(svm_path.read_text(encoding="utf-8"))
        svm_f1, name = svm["metrics"]["test"]["macro avg"]["f1-score"], svm["model_name"]
        if test_f1 < svm_f1:
            note = (f"Bu veri boyutunda CNN, elle tasarlanmış özelliklerle çalışan {name} modelini "
                    "geçemedi. Derin ağlar genellikle çok daha fazla veriyle üstünlük kazanır; "
                    "burada her ortam için yalnızca birkaç düzine farklı kayıt yeri var. "
                    "Uygulama bu yüzden ve daha hafif olduğu için " + name + " kullanıyor.")
        else:
            note = (f"CNN, {name} modelinden daha iyi sonuç verdi. Uygulama yine de {name} "
                    "kullanıyor: PyTorch yaklaşık 200 MB ek kurulum gerektiriyor ve çevrimiçi "
                    "demoyu ağırlaştırıyor. Daha fazla veriyle CNN'e geçmek değerlendirilebilir.")
        note += (" Not: CNN doğrulama verisini erken durdurma için kullandı; "
                 f"{name} ise eğitim + doğrulama verisiyle yeniden eğitildi.")

    results = {
        "model": "CNN (Log-Mel)",
        "parameters": n_params,
        "epochs_run": epoch,
        "best_epoch": best["epoch"],
        "val_macro_f1": round(best["f1"], 4),
        "val_accuracy": round(best["acc"], 4),
        "test_accuracy": round(report["accuracy"], 4),
        "test_macro_f1": round(test_f1, 4),
        "test_f1": {c: round(report[c]["f1-score"], 4) for c in labels},
        "train_seconds": round(train_seconds, 1),
        "ms_per_clip": round(ms_per_clip, 2),
        "torch_version": torch.__version__,
        "note": note,
    }
    save_json(RESULTS_DIR / "cnn.json", results)
    write_summary(RESULTS_DIR)
    print(f"En iyi tur {best['epoch']}: doğrulama makro F1 {best['f1']:.3f}")
    print(f"Test doğruluğu {report['accuracy']:.3f} | test makro F1 {test_f1:.3f}")
    print(note)


if __name__ == "__main__":
    main()
