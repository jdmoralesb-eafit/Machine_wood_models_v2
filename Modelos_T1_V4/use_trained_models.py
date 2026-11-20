"""Simple interface to use the V4 models.

Choose the model, the data type (characteristics / characters) and the threshold (60 / 80 %); the best one according
to cv_metricas.csv (balanced accuracy T1.1/T1.2, species-wise validation) is selected by default. Select the input
file (.csv or .xlsx) and the predictions are saved. The output file keeps all input columns and adds
Predicted_Biome, Prediction_Confidence (probability of the chosen class) and Probabilities (all three classes).
SVM, Random Forest and Gradient Boosting are used in their calibrated version (create it with calibrar_modelos.py);
KNN returns the fraction of neighbours of each class. CSV with ';' separator in UTF-8, or .xlsx.

Usage: python3 use_trained_models.py
"""
import os
import sys
import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # los modelos guardados referencian v4_estimators
import v4_estimators  # noqa: F401,E402

MODELOS = ["SVM", "Random_Forest", "Gradient_Boosting", "KNN"]
CALIBRADOS = {"SVM", "Random_Forest", "Gradient_Boosting"}
TIPOS = {"Characteristics (InsideWood)": "characteristics", "Characters (WoodAnatomy + 636)": "characters_plus636"}
UMBRALES = [60, 80]


def mejor_modelo(tipo):
    """(threshold, model) with the highest balanced accuracy T1.1/T1.2 (V4_afinado) for that data type."""
    d = pd.concat(pd.read_csv(os.path.join(HERE, f"{tipo}_{u}", "Machine", "cv_metricas.csv")) for u in UMBRALES)
    d = d[(d.version == "V4_afinado") & (d.tipo == tipo)].sort_values("bal_acc_T11_T12", ascending=False)
    return int(d.iloc[0]["umbral"]), d.iloc[0]["modelo"]


def _imputador(pipe):
    """First pipeline step (in the calibrated models it lives inside the calibrator)."""
    if hasattr(pipe, "calibrated_classifiers_"):
        pipe = pipe.calibrated_classifiers_[0].estimator
    return pipe.steps[0][1]

def _arreglar_imputadores(pipe):
    """Make the SimpleImputer(strategy="constant") of every pipeline robust across scikit-learn versions.

    The saved imputers have statistics_ with dtype object; some versions take the fill dtype from it and then fail
    with "The dtype of the filling value (i.e. dtype('O')) cannot be cast to the input data...". Casting statistics_
    to the dtype seen in fit avoids it."""
    pipes = [c.estimator for c in pipe.calibrated_classifiers_] if hasattr(pipe, "calibrated_classifiers_") else [pipe]
    for p in pipes:
        imp = p.steps[0][1]
        dt = getattr(imp, "_fit_dtype", None)
        st = getattr(imp, "statistics_", None)
        if dt is not None and st is not None and st.dtype != dt and dt.kind in "iuf":
            imp.statistics_ = st.astype(dt)
    return pipe


# Training labels (V3/V4) -> biome
BIOMAS = {"T1.1": "Tropical humid forest", "T1.2": "Tropical dry forest", "T1.3": "Tropical montane"}


def _pct(x):
    return f"{100 * x:.1f} %"


def leer_entrada(path, features):
    """Read .csv/.xlsx. For CSV it tries ';' and ',' (and UTF-8 / latin-1) and keeps the one matching most columns."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xls", ".xlsx"):
        return pd.read_excel(path)
    if ext != ".csv":
        raise ValueError(f"Unsupported format ({ext}). Use .csv or .xlsx")
    mejor, mejor_n = None, -1
    for enc in ("utf-8", "latin-1"):
        for sep in (";", ","):
            try:
                df = pd.read_csv(path, sep=sep, encoding=enc)
            except Exception:
                continue
            n = sum(c.strip() in set(features) for c in df.columns)
            if n > mejor_n:
                mejor, mejor_n = df, n
        if mejor_n > 0:
            break
    if mejor is None:
        raise ValueError("Could not read the CSV file.")
    return mejor


def cargar_modelo(modelo, tipo, umbral):
    base = os.path.join(HERE, f"{tipo}_{umbral}", "Machine")
    ruta = os.path.join(base, modelo, "model_calibrado.joblib" if modelo in CALIBRADOS else "model.joblib")
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"File not found: {ruta}" + (". Run calibrar_modelos.py first" if modelo in CALIBRADOS else ""))
    pipe = _arreglar_imputadores(joblib.load(ruta))
    le = joblib.load(os.path.join(base, "label_encoder.joblib"))
    with open(os.path.join(base, "feature_names.txt"), encoding="utf-8") as f:
        features = [l.rstrip("\r") for l in f.read().split("\n") if l.strip()]
    return pipe, le, features


def predecir(path_entrada, modelo, tipo, umbral):
    """Return (output_dataframe, summary_text)."""
    pipe, le, features = cargar_modelo(modelo, tipo, umbral)
    original = leer_entrada(path_entrada, features)
    datos = original.copy()
    datos.columns = [str(c).strip() for c in datos.columns]
    faltan = [c for c in features if c not in datos.columns]
    if len(faltan) == len(features):
        raise ValueError("No column in the file matches those used by the model. "
                         "Check that you chose the right data type (characteristics or characters).")
    for c in faltan:  # as in the original script: missing columns are taken as 0
        datos[c] = 0
    X = datos[features].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()

    imp = _imputador(pipe)
    X = X.astype(getattr(imp, "_fit_dtype", X.dtype))  # the imputer requires the same dtype as in fit
    proba = pipe.predict_proba(X)
    clases = list(le.classes_)
    codigos = [clases[j] for j in proba.argmax(1)]
    salida = original.copy()
    salida["Predicted_Biome"] = [f"{BIOMAS.get(c, c)} ({c})" for c in codigos]
    salida["Prediction_Confidence"] = [_pct(p) for p in proba.max(1)]
    salida["Probabilities"] = [" | ".join(f"{BIOMAS.get(c, c)}: {_pct(p)}" for c, p in zip(clases, fila))
                                for fila in proba]

    lineas = [f"Model: {modelo} | {tipo} | threshold {umbral} %",
              f"Rows processed: {len(salida)}",
              f"Model columns: {len(features)} (missing in the file and set to 0: {len(faltan)})"]
    if faltan:
        lineas.append("  First missing: " + "; ".join(faltan[:3]))
    lineas.append("Prediction summary:")
    for k, v in salida["Predicted_Biome"].value_counts().items():
        lineas.append(f"  {k}: {v}")
    lineas.append(f"Rows with confidence < 70 %: {int((proba.max(1) < 0.7).sum())} (review carefully)")
    return salida, "\n".join(lineas)


def guardar(salida, path_salida):
    ext = os.path.splitext(path_salida)[1].lower()
    if ext == ".csv":
        salida.to_csv(path_salida, sep=";", index=False, encoding="utf-8")
    elif ext in (".xls", ".xlsx"):
        salida.to_excel(path_salida, index=False, engine="openpyxl")
    else:
        raise ValueError(f"Unsupported output format ({ext}). Use .csv or .xlsx")


# ---------------- interface ----------------
def main():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    root = tk.Tk()
    root.title("Biome classification - V4 models")
    root.geometry("640x520")
    frm = ttk.Frame(root, padding=12)
    frm.pack(fill="both", expand=True)

    v_tipo = tk.StringVar(value=list(TIPOS)[0])
    v_modelo = tk.StringVar(value=MODELOS[0])
    v_umbral = tk.IntVar(value=80)
    v_archivo = tk.StringVar(value="")

    ttk.Label(frm, text="Data type").grid(row=0, column=0, sticky="w", pady=4)
    ttk.Combobox(frm, textvariable=v_tipo, values=list(TIPOS), state="readonly", width=32).grid(row=0, column=1, sticky="w")

    ttk.Label(frm, text="Model").grid(row=1, column=0, sticky="w", pady=4)
    ttk.Combobox(frm, textvariable=v_modelo, values=MODELOS, state="readonly", width=24).grid(row=1, column=1, sticky="w")

    ttk.Label(frm, text="Biome threshold").grid(row=2, column=0, sticky="w", pady=4)
    fu = ttk.Frame(frm)
    fu.grid(row=2, column=1, sticky="w")
    for u in UMBRALES:
        ttk.Radiobutton(fu, text=f"{u} %", value=u, variable=v_umbral).pack(side="left", padx=(0, 12))

    nota = ttk.Label(frm, foreground="#555", wraplength=600, justify="left")
    nota.grid(row=3, column=0, columnspan=3, sticky="w", pady=(2, 6))

    def mejor(*_):
        u, m = mejor_modelo(TIPOS[v_tipo.get()])
        v_modelo.set(m)
        v_umbral.set(u)

    def actualiza_nota(*_):
        u, m = mejor_modelo(TIPOS[v_tipo.get()])
        nota.config(text=f"Best model for this data type: {m}, threshold {u} % (selected when the type changes). "
                         "All models return the confidence of each prediction (calibrated except KNN).")
    v_tipo.trace_add("write", lambda *_: (mejor(), actualiza_nota()))
    mejor()
    actualiza_nota()

    def elegir():
        p = filedialog.askopenfilename(title="Select the input file",
                                       filetypes=[("CSV or Excel", "*.csv *.xlsx *.xls"), ("All files", "*.*")])
        if p:
            v_archivo.set(p)

    ttk.Button(frm, text="Select input file…", command=elegir).grid(row=4, column=0, columnspan=2, sticky="w")
    ttk.Label(frm, textvariable=v_archivo, wraplength=600, foreground="#333").grid(row=5, column=0, columnspan=3, sticky="w", pady=4)

    log = tk.Text(frm, height=14, wrap="word", state="disabled")
    log.grid(row=8, column=0, columnspan=3, sticky="nsew", pady=(8, 0))
    frm.rowconfigure(8, weight=1)
    frm.columnconfigure(2, weight=1)

    def escribe(txt):
        log.config(state="normal")
        log.delete("1.0", "end")
        log.insert("end", txt)
        log.config(state="disabled")

    def ejecutar():
        if not v_archivo.get():
            messagebox.showwarning("Missing file", "Please select the input file first.")
            return
        try:
            salida, resumen = predecir(v_archivo.get(), v_modelo.get(), TIPOS[v_tipo.get()], v_umbral.get())
        except Exception as e:
            escribe(f"Error: {e}")
            messagebox.showerror("Error", str(e))
            return
        base = os.path.splitext(os.path.basename(v_archivo.get()))[0]
        destino = filedialog.asksaveasfilename(
            title="Save results as", initialfile=f"predictions_{base}.csv", defaultextension=".csv",
            filetypes=[("CSV (; separator)", "*.csv"), ("Excel", "*.xlsx")])
        if not destino:
            escribe(resumen + "\n\n(Not saved: the save dialog was cancelled.)")
            return
        try:
            guardar(salida, destino)
        except Exception as e:
            escribe(f"Error while saving: {e}")
            messagebox.showerror("Error while saving", str(e))
            return
        escribe(resumen + f"\n\nResults saved to:\n{destino}")

    ttk.Button(frm, text="Predict and save…", command=ejecutar).grid(row=6, column=0, columnspan=2, sticky="w", pady=(8, 0))
    root.mainloop()


if __name__ == "__main__":
    main()
