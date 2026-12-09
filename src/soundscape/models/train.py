"""Model eğitimi ve modellerin karşılaştırılması (sorumlu: 2. kişi).

Çalıştırma:  python -m soundscape.models.train

Adımlar:
1. ``data = load_feature_table()`` X, y ve groups değerlerini verir.
2. Veri eğitim / doğrulama / test olarak GRUBA GÖRE (kayıt yerine göre)
   bölünür, asla rastgele bölünmez: rastgele bölmede aynı kaydın parçaları
   iki tarafa da düşer ve doğruluk yanıltıcı biçimde yüksek çıkar.
3. ``make_candidates()`` içindeki her aday
   ``GridSearchCV(cv=GroupKFold(5), scoring="f1_macro")`` ile ayarlanır;
   ``fit`` çağrısına ``groups=`` verilir.
4. Adaylar doğrulama verisinde karşılaştırılır: makro F1, karışıklık matrisi,
   tahmin süresi (bkz. ``evaluate.py``).
5. Kazanan model eğitim + doğrulama verisiyle yeniden eğitilir, test
   verisinde YALNIZCA BİR KEZ değerlendirilir, sonra
   ``save_model_bundle(best, metrics=..., params=...)`` ile kaydedilir.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42


def make_candidates() -> dict[str, tuple[Pipeline, dict]]:
    """Başlangıç için model hatları (pipeline) ve arama ızgaraları; istediğiniz gibi değiştirin.

    Ölçekleyiciyi (scaler) her zaman pipeline'ın İÇİNDE tutun: böylece
    kaydedilen model uygulamada da tam olarak aynı ölçeklemeyi uygular.
    """
    svm = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced",
                        random_state=RANDOM_STATE)),
        ]
    )
    svm_grid = {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.001]}

    rf = Pipeline(
        [
            ("clf", RandomForestClassifier(class_weight="balanced", n_jobs=-1,
                                           random_state=RANDOM_STATE)),
        ]
    )
    rf_grid = {
        "clf__n_estimators": [200, 500],
        "clf__max_depth": [None, 20],
        "clf__min_samples_leaf": [1, 2],
    }
    return {"svm": (svm, svm_grid), "random_forest": (rf, rf_grid)}


def group_split(
    groups: np.ndarray, val_size: float = 0.15, test_size: float = 0.15, seed: int = RANDOM_STATE
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(eğitim, doğrulama, test)`` indisleri; hiçbir grup birden fazla kümede yer almaz.

    YAPILACAK (2. kişi): iki kez ``GroupShuffleSplit`` uygula; üç kümenin
    gruplarının ortak olmadığını ve her sınıfın her kümede bulunduğunu kontrol et.
    """
    raise NotImplementedError("YAPILACAK (2. kişi)")


def main() -> None:
    raise NotImplementedError("YAPILACAK (2. kişi): modül açıklamasındaki adımları uygula.")


if __name__ == "__main__":
    main()
