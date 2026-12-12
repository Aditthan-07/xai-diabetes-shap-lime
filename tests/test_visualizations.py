"""Non-interactive visualization and plot export tests for SHAP & LIME charts."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import FEATURE_NAMES, get_train_test_split
from src.explainers.lime_engine import LIMETabularEngine
from src.explainers.shap_engine import TreeSHAPEngine
from src.explainers.visualization import plot_shap_vs_lime
from src.model import build_pipeline


def test_shap_and_lime_plots_render_and_save_cleanly(tmp_path: Path):
    X_train, X_test, y_train, y_test = get_train_test_split(test_size=0.2, random_state=42)
    pipeline = build_pipeline(n_estimators=12, random_state=42)
    pipeline.fit(X_train, y_train)
    X_train_imp = pipeline.named_steps["imputer"].transform(X_train)
    X_test_imp = pipeline.named_steps["imputer"].transform(X_test)

    shap_engine = TreeSHAPEngine(pipeline, feature_names=FEATURE_NAMES)
    shap_vals = shap_engine.compute_shap_values(X_test_imp[:10])
    class_vals = shap_engine.get_class_shap_values(shap_vals, class_idx=1)

    bar_path = tmp_path / "bar.png"
    fig_bar, imp_df = shap_engine.plot_feature_importance_bar(shap_vals, save_path=bar_path, show=False)
    assert bar_path.exists()
    assert len(imp_df) == len(FEATURE_NAMES)
    plt.close(fig_bar)

    wf_path = tmp_path / "waterfall.png"
    fig_wf = shap_engine.plot_waterfall(
        patient_idx=0,
        shap_values=shap_vals,
        X=X_test_imp[:10],
        pred_prob=0.55,
        pred_label=1,
        true_label=int(y_test[0]),
        save_path=wf_path,
        show=False,
    )
    assert wf_path.exists()
    plt.close(fig_wf)

    lime_engine = LIMETabularEngine(X_train_imp, feature_names=FEATURE_NAMES, random_state=42)
    exp = lime_engine.explain_instance(X_test_imp[0], pipeline.predict_proba, num_features=5, num_samples=80)
    comp_path = tmp_path / "compare.png"
    fig_comp, comp_df = plot_shap_vs_lime(
        patient_idx=0,
        shap_patient_values=class_vals[0],
        lime_explanation=exp,
        feature_names=FEATURE_NAMES,
        top_n=5,
        save_path=comp_path,
        show=False,
    )
    assert comp_path.exists()
    assert not comp_df.empty
    plt.close(fig_comp)
