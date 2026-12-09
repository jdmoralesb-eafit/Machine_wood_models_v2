"""Aporte de cada caracter a cada modelo V4 (Gradient Boosting, Random Forest, SVM, KNN), en las 4 configuraciones.

Dos medidas:
  * importancia_modelo: feature_importances_ del modelo final (reduccion de impureza, suma 1).
    Solo existe en Gradient Boosting y Random Forest; SVM y KNN solo tienen permutacion.
  * permutacion: caida de la exactitud balanceada T1.1/T1.2 al desordenar el caracter en el pliegue de prueba
    (StratifiedGroupKFold por especie, con los hiperparametros elegidos en cada pliegue; 10 repeticiones).

Salida en <tipo>_<umbral>/Machine/<modelo>/: importancia_caracteres.csv y .png
Uso: python3 importancia_caracteres.py [modelo ...]
"""
import os
import sys
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import Machine_models as M  # noqa: E402

TOP = 20


def main():
    for modelo in sys.argv[1:] or list(M.MODELOS):
      for tipo in ["characteristics", "characters"]:
        for umbral in [60, 80]:
            base = os.path.join(HERE, f"{tipo}_{umbral}", "Machine")
            out = os.path.join(base, modelo)
            with open(os.path.join(out, "mejores_parametros.json"), encoding="utf-8") as f:
                params = json.load(f)["por_pliegue_externo"]
            X, y, groups, le, features, _ = M.build_dataset(tipo, umbral)
            Xn = X.to_numpy()

            outer = StratifiedGroupKFold(n_splits=M.N_OUTER, shuffle=True, random_state=M.SEED)
            caidas, pred = [], np.full(len(y), -1)
            for p, (tr, te) in zip(params, outer.split(Xn, y, groups)):
                m = M.pipe(M.MODELOS[modelo][0](**p)).fit(Xn[tr], y[tr])
                pred[te] = m.predict(Xn[te])
                r = permutation_importance(m, Xn[te], y[te], scoring=M.SCORER, n_repeats=10,
                                           random_state=M.SEED, n_jobs=-1)
                caidas.append(r.importances_mean)

            # Control: las predicciones deben reproducir la exactitud publicada en cv_metricas.csv
            ref = pd.read_csv(os.path.join(base, "cv_metricas.csv"))
            ref = ref[(ref.modelo == modelo) & (ref.version == "V4_afinado")].bal_acc_T11_T12.iloc[0]
            obtenida = M.bal_acc_principal(y, pred)
            print(f"[{modelo} {tipo} {umbral}] exactitud balanceada publicada={ref:.4f} reproducida={obtenida:.4f}")

            final = joblib.load(os.path.join(out, "model.joblib"))
            d = pd.DataFrame({"caracter": [c.replace("¬µ", "µ").replace("R√©", "Ré") for c in features],
                              "permutacion_media": np.mean(caidas, axis=0),
                              "permutacion_desv_pliegues": np.std(caidas, axis=0)})
            interna = getattr(final.named_steps["clf"], "feature_importances_", None)
            if interna is not None:
                d.insert(1, "importancia_modelo", interna)
            if tipo == "characteristics":  # presencia/ausencia: indica hacia que bioma apunta el caracter
                for i, c in enumerate(le.classes_):
                    d[f"pct_presente_{c}"] = 100 * Xn[y == i].mean(axis=0)
            d = d.sort_values("importancia_modelo" if interna is not None else "permutacion_media", ascending=False)
            d.to_csv(os.path.join(out, "importancia_caracteres.csv"), index=False)

            top = d.head(TOP).iloc[::-1]
            n = 2 if interna is not None else 1
            fig, ax = plt.subplots(1, n, figsize=(7 * n + 1, 0.35 * len(top) + 1.5), sharey=True, squeeze=False)
            ax = ax[0]
            if interna is not None:
                ax[0].barh(top.caracter, top.importancia_modelo)
                ax[0].set_title("Importancia en el modelo final")
            ax[-1].barh(top.caracter, top.permutacion_media, xerr=top.permutacion_desv_pliegues)
            ax[-1].set_title("Permutación (especies no vistas)")
            ax[-1].set_xlabel("Caída de exactitud balanceada T1.1/T1.2")
            fig.suptitle(f"{modelo.replace('_', ' ')} | {tipo} | umbral {umbral} %")
            fig.tight_layout()
            fig.savefig(os.path.join(out, "importancia_caracteres.png"), dpi=150)
            plt.close(fig)
            print(d.head(5)[["caracter", "permutacion_media", "permutacion_desv_pliegues"]].to_string(index=False))


if __name__ == "__main__":
    main()
