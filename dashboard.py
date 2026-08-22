import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# Import custom pipelines
from preprocess import load_and_preprocess_data, load_and_preprocess_cicids2017, download_cicids2017_subset
from models.random_forest import RandomForestIDSModel
from models.lstm import LSTMIDSModel
from models.gcn import GCNIDSModel
from explainers.shap_explainer import SHAPExplainerWrapper
from explainers.lime_explainer import LIMEExplainerWrapper
from explainers.gradient_explainer import GradientExplainerWrapper
from explainers.robust_lime import RobustLIMEExplainerWrapper
from attacks.adversarial_xai import AdversarialXAIWrapper, FeaturePerturbationAttack

# Setup layout and styling
st.set_page_config(page_title="XAI-IDS Benchmark", layout="wide")

st.markdown("""
<style>
    .title-area {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        padding: 30px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        margin-bottom: 25px;
    }
    .main-title {
        color: #38BDF8;
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        font-size: 2.8rem;
        margin: 0;
    }
    .sub-title {
        color: #94A3B8;
        font-size: 1.1rem;
        margin-top: 5px;
    }
    .card {
        background: #1E293B;
        border-radius: 10px;
        padding: 20px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        margin-bottom: 20px;
    }
    .metric-value {
        color: #38BDF8;
        font-size: 1.8rem;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="title-area">
    <h1 class="main-title">🛡️ XAI-IDS: Explainable Intrusion Detection Benchmark</h1>
    <p class="sub-title">Evaluate network intrusion models on performance, explanation stability, and adversarial XAI robustness across datasets and heuristics.</p>
</div>
""", unsafe_allow_html=True)

# Project Paths
project_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(project_dir, "data")
checkpoints_dir = os.path.join(project_dir, "checkpoints")

# Sidebar Configuration for Datasets
st.sidebar.header("📁 Benchmark Dataset Selector")
selected_dataset = st.sidebar.selectbox(
    "Choose Target Dataset",
    ["NSL-KDD (Outdated Tabular)", "CICIDS2017 (Modern PCAP Flows)"]
)
dataset_code = "nsl" if "NSL-KDD" in selected_dataset else "cic"
dataset_label_map = {
    "nsl": {0: "Normal", 1: "DoS", 2: "Probe", 3: "R2L", 4: "U2R"},
    "cic": {0: "Normal", 1: "PortScan"}
}
label_map = dataset_label_map[dataset_code]

# Check if data exists
nsl_exists = os.path.exists(os.path.join(data_dir, "KDDTrain+.txt"))
cic_exists = os.path.exists(os.path.join(data_dir, "cicids2017_subset.csv"))

if dataset_code == "nsl" and not nsl_exists:
    st.error("⚠️ NSL-KDD dataset not found!")
    if st.button("📥 Download NSL-KDD Dataset"):
        with st.spinner("Downloading NSL-KDD..."):
            import subprocess
            subprocess.run(["python", "download_data.py"])
            st.success("NSL-KDD Downloaded!")
            st.rerun()
    st.stop()

if dataset_code == "cic" and not cic_exists:
    st.warning("⚠️ CICIDS2017 subset CSV file not found!")
    if st.button("📥 Stream CICIDS2017 Subset"):
        with st.spinner("Downloading first 15,000 lines from Hugging Face..."):
            download_cicids2017_subset(os.path.join(data_dir, "cicids2017_subset.csv"))
            st.success("CICIDS2017 Subset Streamed!")
            st.rerun()
    st.stop()

# Helper to check if checkpoints exist for selected dataset
def checkpoints_exist(ds):
    return (os.path.exists(os.path.join(checkpoints_dir, f"rf_model_{ds}.pkl")) and
            os.path.exists(os.path.join(checkpoints_dir, f"lstm_model_{ds}.pth")) and
            os.path.exists(os.path.join(checkpoints_dir, f"gcn_service_model_{ds}.pth")) and
            os.path.exists(os.path.join(checkpoints_dir, f"gcn_temporal_model_{ds}.pth")) and
            os.path.exists(os.path.join(checkpoints_dir, f"adv_wrapper_rf_{ds}.pkl")) and
            os.path.exists(os.path.join(checkpoints_dir, f"adv_wrapper_iforest_{ds}.pkl")) and
            os.path.exists(os.path.join(checkpoints_dir, f"adv_wrapper_ocsvm_{ds}.pkl")))

if not checkpoints_exist(dataset_code):
    st.warning(f"⚠️ Checkpoint files not found for {dataset_code.upper()}! Please train models first.")
    if st.button("🚀 Train Models Now (Quick 10% Mode)"):
        with st.spinner(f"Training RF, LSTM, GCN (Service), GCN (Temporal), and Adv Wrapper on {dataset_code.upper()}..."):
            import subprocess
            result = subprocess.run(["python", "train.py"], capture_output=True, text=True)
            st.code(result.stdout)
            if result.returncode == 0:
                st.success("Models trained successfully!")
                st.rerun()
            else:
                st.error(f"Training failed: {result.stderr}")
    st.stop()

# Load Data (Cached)
@st.cache_resource
def get_data(ds):
    if ds == "nsl":
        return load_and_preprocess_data(data_dir)
    else:
        return load_and_preprocess_cicids2017(data_dir)

data = get_data(dataset_code)
X_train = data['X_train']
y_train = data['y_train']
X_test = data['X_test']
y_test = data['y_test']
feature_names = data['feature_names']

# Load Models (Cached)
@st.cache_resource
def load_all_models(input_dim, ds):
    num_classes = 5 if ds == "nsl" else 2
    rf = RandomForestIDSModel().load(os.path.join(checkpoints_dir, f"rf_model_{ds}.pkl"))
    lstm = LSTMIDSModel(input_dim=input_dim, num_classes=num_classes).load(os.path.join(checkpoints_dir, f"lstm_model_{ds}.pth"))
    
    gcn_s = GCNIDSModel(input_dim=input_dim, feature_names=feature_names, num_classes=num_classes, adjacency_heuristic='service').load(os.path.join(checkpoints_dir, f"gcn_service_model_{ds}.pth"))
    
    gcn_t = GCNIDSModel(input_dim=input_dim, feature_names=feature_names, num_classes=num_classes, adjacency_heuristic='temporal').load(os.path.join(checkpoints_dir, f"gcn_temporal_model_{ds}.pth"))
    
    # Load adversarial wrappers
    adv_rf = AdversarialXAIWrapper(base_model=rf, num_classes=num_classes, detector_type="rf").load(os.path.join(checkpoints_dir, f"adv_wrapper_rf_{ds}.pkl"))
    adv_rf.base_model = rf
    
    adv_iforest = AdversarialXAIWrapper(base_model=rf, num_classes=num_classes, detector_type="iforest").load(os.path.join(checkpoints_dir, f"adv_wrapper_iforest_{ds}.pkl"))
    adv_iforest.base_model = rf
    
    adv_ocsvm = AdversarialXAIWrapper(base_model=rf, num_classes=num_classes, detector_type="ocsvm").load(os.path.join(checkpoints_dir, f"adv_wrapper_ocsvm_{ds}.pkl"))
    adv_ocsvm.base_model = rf
    
    return rf, lstm, gcn_s, gcn_t, adv_rf, adv_iforest, adv_ocsvm

input_dim = X_train.shape[1]
rf_model, lstm_model, gcn_s_model, gcn_t_model, adv_rf_model, adv_iforest_model, adv_ocsvm_model = load_all_models(input_dim, dataset_code)

# Navigation
tabs = st.tabs([
    "📈 Model Comparison Dashboard", 
    "🔍 Explainability Inspector (SHAP, LIME, IG)", 
    "👾 Adversarial XAI Attack Demo",
    "🛡️ Explanation Stability Evaluation"
])

# ==================== TAB 1: MODEL COMPARISON ====================
with tabs[0]:
    st.header("Model Performance & Explanation Stability")
    st.write(f"Showing evaluation on: **{selected_dataset}**")
    
    # Evaluate on a subset of test data for fast latency check
    eval_size = min(500, len(X_test))
    indices = np.random.RandomState(42).choice(len(X_test), eval_size, replace=False)
    X_eval = X_test[indices]
    y_eval = y_test[indices]
    
    # Load stability scores
    import json
    stability_metrics_path = os.path.join(checkpoints_dir, f"stability_metrics_{dataset_code}.json")
    stability_scores = {}
    if os.path.exists(stability_metrics_path):
        with open(stability_metrics_path, "r") as f:
            stability_scores = json.load(f)
            
    metrics = []
    models_list = [
        ("Random Forest", rf_model), 
        ("PyTorch LSTM", lstm_model), 
        ("PyTorch GCN (Service-based)", gcn_s_model),
        ("PyTorch GCN (Temporal-based)", gcn_t_model),
        ("Adv XAI Wrapper (RF)", adv_rf_model)
    ]
    
    for name, model in models_list:
        start_time = time.time()
        preds = model.predict(X_eval)
        latency = (time.time() - start_time) / eval_size * 1000 # ms/sample
        
        acc = accuracy_score(y_eval, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(y_eval, preds, average='macro', zero_division=0)
        
        m_key = {
            "Random Forest": "rf", 
            "PyTorch LSTM": "lstm", 
            "PyTorch GCN (Service-based)": "gcn_service",
            "PyTorch GCN (Temporal-based)": "gcn_temporal"
        }.get(name)
        
        stability_val = "N/A"
        if m_key in stability_scores:
            stability_val = f"{stability_scores[m_key]:.4f}"
            
        metrics.append({
            "Model": name,
            "Accuracy": f"{acc*100:.2f}%",
            "Precision (Macro)": f"{precision*100:.2f}%",
            "Recall (Macro)": f"{recall*100:.2f}%",
            "F1-Score (Macro)": f"{f1*100:.2f}%",
            "Average SHAP Stability (Lipschitz)": stability_val,
            "Inference Latency": f"{latency:.3f} ms/sample"
        })
        
    metrics_df = pd.DataFrame(metrics)
    
    # Display cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class="card"><div class="metric-value">{metrics[0]['Accuracy']}</div><div class="metric-label">RF Accuracy</div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="card"><div class="metric-value">{metrics[1]['Accuracy']}</div><div class="metric-label">LSTM Accuracy</div></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="card"><div class="metric-value">{metrics[2]['Accuracy']}</div><div class="metric-label">GCN (Service) Accuracy</div></div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class="card"><div class="metric-value">{metrics[3]['Accuracy']}</div><div class="metric-label">GCN (Temporal) Accuracy</div></div>""", unsafe_allow_html=True)
        
    st.subheader("Unified Benchmarking Metrics Table")
    st.table(metrics_df)
    
    if stability_scores:
        st.subheader("Unified Trade-off Plot: Performance vs. Explanation Stability")
        plot_data = []
        for name, key in [
            ("Random Forest", "rf"), 
            ("PyTorch LSTM", "lstm"), 
            ("PyTorch GCN (Service-based)", "gcn_service"),
            ("PyTorch GCN (Temporal-based)", "gcn_temporal")
        ]:
            m_metric = next((m for m in metrics if m["Model"] == name), None)
            if m_metric:
                acc_val = float(m_metric["Accuracy"].replace("%", ""))
                stab_val = stability_scores[key]
                plot_data.append((name, acc_val, stab_val))
                
        if len(plot_data) > 0:
            fig_trade, ax_trade = plt.subplots(figsize=(8, 4))
            colors = ["#10B981", "#F59E0B", "#3B82F6", "#EC4899"]
            for idx, (name, acc_val, stab_val) in enumerate(plot_data):
                ax_trade.scatter(stab_val, acc_val, color=colors[idx], s=180, label=name, edgecolors='white', linewidth=1.5)
                ax_trade.text(stab_val + 0.008, acc_val + 0.05, name, fontsize=9, fontweight='bold', color='white')
                
            ax_trade.set_xlabel("Explanation Stability (Lipschitz Pearson Correlation)", color='white', fontweight='bold')
            ax_trade.set_ylabel("Model Accuracy (%)", color='white', fontweight='bold')
            ax_trade.grid(True, linestyle='--', alpha=0.3)
            
            fig_trade.patch.set_facecolor('#0F172A')
            ax_trade.set_facecolor('#1E293B')
            ax_trade.tick_params(colors='white')
            ax_trade.xaxis.label.set_color('white')
            ax_trade.yaxis.label.set_color('white')
            ax_trade.spines['bottom'].set_color('#94A3B8')
            ax_trade.spines['left'].set_color('#94A3B8')
            
            st.pyplot(fig_trade)
            plt.close(fig_trade)
            
    # Load standardized XAI evaluation matrix
    eval_results_path = os.path.join(checkpoints_dir, f"evaluation_results_{dataset_code}.json")
    if os.path.exists(eval_results_path):
        st.write("---")
        st.subheader("📊 U-XAI-IDS: Standardized Explainable AI Benchmarking Matrix")
        st.markdown("""
        To compare explainers quantitatively across architectures, the evaluation suite measures:
        1. **Fidelity-Deletion AUC (↓)**: Evaluates explanation *faithfulness*. We progressively mask features ranked as most important; a rapid drop in model confidence (lower Area Under Curve) indicates high fidelity.
        2. **Fidelity-Insertion AUC (↑)**: We progressively insert features ranked as most important back into a baseline; a rapid rise in model confidence (higher Area Under Curve) indicates high fidelity.
        3. **Lipschitz Stability (↑)**: Evaluates explanation *robustness*. Measures the average Pearson correlation of explanations between an instance and its slightly perturbed counterpart under Gaussian noise.
        4. **Explanation Latency (↓)**: Benchmarks the time in milliseconds to generate one local explanation. Essential for evaluating real-time operational viability.
        5. **Adversarial Bypass Rate (↑)**: Measures the resilience against adversarial wrapper attacks (Slack et al.) by evaluating whether explainer queries bypass the OOD detector.
        """)
        
        with open(eval_results_path, "r") as f:
            eval_data = json.load(f)
            
        flat_results = []
        model_name_map = {
            "rf": "Random Forest",
            "lstm": "PyTorch LSTM",
            "gcn_service": "PyTorch GCN (Service)",
            "gcn_temporal": "PyTorch GCN (Temporal)"
        }
        
        for m_key, explainers_dict in eval_data.items():
            m_display = model_name_map.get(m_key, m_key)
            for exp_name, metrics in explainers_dict.items():
                feas_val = metrics.get('feasibility', -1.0)
                feas_display = f"{feas_val*100:.1f}%" if feas_val >= 0 else "N/A"
                
                flat_results.append({
                    "Model": m_display,
                    "Explainer": exp_name,
                    "Stability (Lipschitz)": f"{metrics['stability']:.4f}",
                    "Deletion AUC (Fidelity) ↓": f"{metrics['deletion_auc']:.4f}",
                    "Insertion AUC (Fidelity) ↑": f"{metrics['insertion_auc']:.4f}",
                    "Domain Feasibility (DFR)": feas_display,
                    "Latency (ms/sample) ↓": f"{metrics['latency_ms']:.2f} ms",
                    "Adversarial Bypass Rate": f"{metrics.get('bypass_rate', 0.0)*100:.1f}%"
                })
                
        eval_df = pd.DataFrame(flat_results)
        st.dataframe(eval_df, hide_index=True, use_container_width=True)
        
        # Draw Trade-off scatter plots
        st.subheader("Unified Trade-off Plots: Fidelity, Stability, and Latency")
        col_plot1, col_plot2 = st.columns(2)
        
        with col_plot1:
            # Plot Deletion AUC vs Latency
            fig_fid_lat, ax_fl = plt.subplots(figsize=(6, 4))
            
            # Map markers and colors
            markers = {"Random Forest": "o", "PyTorch LSTM": "s", "PyTorch GCN (Service)": "D", "PyTorch GCN (Temporal)": "^"}
            colors = {
                "SHAP": "#EC4899", 
                "Standard LIME": "#EF4444", 
                "Robust LIME (Covariance)": "#3B82F6", 
                "Robust LIME (Covariance-DCA)": "#06B6D4", 
                "Robust LIME (KNN)": "#10B981", 
                "Robust LIME (KNN-DCA)": "#84CC16", 
                "Integrated Gradients": "#F59E0B"
            }
            
            for m_key, explainers_dict in eval_data.items():
                m_display = model_name_map.get(m_key, m_key)
                marker = markers.get(m_display, "o")
                for exp_name, metrics in explainers_dict.items():
                    if metrics['latency_ms'] >= 0: # only plot if calculated
                        ax_fl.scatter(
                            metrics['latency_ms'], 
                            metrics['deletion_auc'], 
                            color=colors.get(exp_name, "#94A3B8"), 
                            marker=marker, 
                            s=120, 
                            edgecolors='white',
                            alpha=0.85
                        )
                        
            ax_fl.set_xlabel("Explanation Latency (ms)", color='white', fontweight='bold')
            ax_fl.set_ylabel("Fidelity-Deletion AUC (Lower is Better)", color='white', fontweight='bold')
            ax_fl.set_title("Fidelity vs. Latency (Target: Bottom-Left)", color='white', fontweight='bold', pad=10)
            ax_fl.grid(True, linestyle='--', alpha=0.3)
            
            fig_fid_lat.patch.set_facecolor('#0F172A')
            ax_fl.set_facecolor('#1E293B')
            ax_fl.tick_params(colors='white')
            ax_fl.xaxis.label.set_color('white')
            ax_fl.yaxis.label.set_color('white')
            ax_fl.spines['bottom'].set_color('#94A3B8')
            ax_fl.spines['left'].set_color('#94A3B8')
            
            st.pyplot(fig_fid_lat)
            plt.close(fig_fid_lat)
            
        with col_plot2:
            # Plot Deletion AUC vs Stability
            fig_fid_stab, ax_fs = plt.subplots(figsize=(6, 4))
            
            for m_key, explainers_dict in eval_data.items():
                m_display = model_name_map.get(m_key, m_key)
                marker = markers.get(m_display, "o")
                for exp_name, metrics in explainers_dict.items():
                    if metrics['stability'] >= 0:
                        ax_fs.scatter(
                            metrics['stability'], 
                            metrics['deletion_auc'], 
                            color=colors.get(exp_name, "#94A3B8"), 
                            marker=marker, 
                            s=120, 
                            edgecolors='white',
                            alpha=0.85
                        )
                        
            ax_fs.set_xlabel("Lipschitz Stability (Pearson r)", color='white', fontweight='bold')
            ax_fs.set_ylabel("Fidelity-Deletion AUC (Lower is Better)", color='white', fontweight='bold')
            ax_fs.set_title("Fidelity vs. Stability (Target: Bottom-Right)", color='white', fontweight='bold', pad=10)
            ax_fs.grid(True, linestyle='--', alpha=0.3)
            
            fig_fid_stab.patch.set_facecolor('#0F172A')
            ax_fs.set_facecolor('#1E293B')
            ax_fs.tick_params(colors='white')
            ax_fs.xaxis.label.set_color('white')
            ax_fs.yaxis.label.set_color('white')
            ax_fs.spines['bottom'].set_color('#94A3B8')
            ax_fs.spines['left'].set_color('#94A3B8')
            
            st.pyplot(fig_fid_stab)
            plt.close(fig_fid_stab)
            
        # Draw Legend
        st.markdown("""
        **Legend for Plots**:
        *   **Architectures (Shapes)**: Circle `o` = Random Forest | Square `s` = LSTM | Diamond `D` = GCN (Service) | Triangle `^` = GCN (Temporal)
        *   **Explainers (Colors)**: 
            <span style="color:#EC4899; font-weight:bold;">●</span> SHAP | 
            <span style="color:#EF4444; font-weight:bold;">●</span> Standard LIME | 
            <span style="color:#3B82F6; font-weight:bold;">●</span> Robust LIME (Covariance) | 
            <span style="color:#06B6D4; font-weight:bold;">●</span> Robust LIME (Covariance-DCA) | 
            <span style="color:#10B981; font-weight:bold;">●</span> Robust LIME (KNN) | 
            <span style="color:#84CC16; font-weight:bold;">●</span> Robust LIME (KNN-DCA) | 
            <span style="color:#F59E0B; font-weight:bold;">●</span> Integrated Gradients
        """, unsafe_allow_html=True)

# ==================== TAB 2: EXPLAINABILITY INSPECTOR ====================
with tabs[1]:
    inspector_mode = st.radio(
        "Choose Inspection Mode", 
        ["Local Instance Attribution", "Global Feature Importance per Class"]
    )
    
    if inspector_mode == "Global Feature Importance per Class":
        st.subheader("🌍 Global Feature Importance Reports")
        
        rep_model_name = st.selectbox(
            "Select Model for Global Report",
            ["Random Forest", "PyTorch LSTM", "PyTorch GCN (Service)", "PyTorch GCN (Temporal)"],
            key="rep_model"
        )
        
        # Determine available classes based on dataset
        rep_class_name = st.selectbox(
            "Select Class for Global Report",
            list(label_map.values()),
            key="rep_class"
        )
        if rep_class_name not in label_map.values():
            if len(label_map) > 0:
                rep_class_name = list(label_map.values())[0]
            else:
                st.warning("No classes available.")
                st.stop()
        
        rep_method = st.selectbox(
            "Select Attribution Method",
            ["SHAP", "Integrated Gradients (LSTM/GCN only)"]
        )
        
        model_code = {
            "Random Forest": "rf", 
            "PyTorch LSTM": "lstm", 
            "PyTorch GCN (Service)": "gcn_service", 
            "PyTorch GCN (Temporal)": "gcn_temporal"
        }[rep_model_name]
        
        class_code = rep_class_name.lower()
        
        if rep_method.startswith("Integrated") and model_code == "rf":
            st.error("Integrated Gradients is a gradient-based method and only supported on PyTorch models.")
        else:
            suffix = "_ig" if rep_method.startswith("Integrated") else ""
            report_file = os.path.join(checkpoints_dir, "reports", f"{model_code}_{class_code}_{dataset_code}{suffix}.json")
            
            if os.path.exists(report_file):
                with open(report_file, 'r') as f:
                    importance_data = json.load(f)
                    
                df_imp = pd.DataFrame(importance_data)
                top_df = df_imp.head(10)
                
                col_tbl, col_plt = st.columns(2)
                with col_tbl:
                    st.write(f"### Top 10 Features ({rep_method})")
                    st.dataframe(top_df, height=350)
                    
                with col_plt:
                    fig_glob, ax_glob = plt.subplots(figsize=(6, 4))
                    ax_glob.barh(top_df['feature'][::-1], top_df['importance'][::-1], color='#38BDF8')
                    ax_glob.set_xlabel(f"Global Attribution ({rep_method})")
                    ax_glob.set_title(f"Global Importances: {rep_model_name} - {rep_class_name}")
                    
                    fig_glob.patch.set_facecolor('#0F172A')
                    ax_glob.set_facecolor('#1E293B')
                    ax_glob.tick_params(colors='white')
                    ax_glob.xaxis.label.set_color('white')
                    ax_glob.spines['bottom'].set_color('#94A3B8')
                    ax_glob.spines['left'].set_color('#94A3B8')
                    
                    fig_glob.tight_layout()
                    st.pyplot(fig_glob)
                    plt.close(fig_glob)
            else:
                st.info("⚠️ Pre-calculated global report not found. Run the training script to generate class-wise reports.")
                
    else:
        st.header("Local Explanations Inspector")
        st.write("Analyze individual network flows and understand how models attribute prediction logic using SHAP, LIME, and Integrated Gradients.")
        
        selected_model_name = st.selectbox(
            "Select Model to Explain",
            ["Random Forest", "PyTorch LSTM", "PyTorch GCN (Service)", "PyTorch GCN (Temporal)"]
        )
        
        model_mapping = {
            "Random Forest": (rf_model, "rf"),
            "PyTorch LSTM": (lstm_model, "lstm"),
            "PyTorch GCN (Service)": (gcn_s_model, "gcn"),
            "PyTorch GCN (Temporal)": (gcn_t_model, "gcn")
        }
        model, m_type = model_mapping[selected_model_name]
        
        selected_class_name = st.selectbox(
            "Select Flow Class to Inspect",
            list(label_map.values())
        )
        if selected_class_name not in label_map.values():
            if len(label_map) > 0:
                selected_class_name = list(label_map.values())[0]
            else:
                st.warning("No classes available.")
                st.stop()
        target_class_id = {v: k for k, v in label_map.items()}[selected_class_name]
        
        class_indices = np.where(y_test == target_class_id)[0]
        
        if len(class_indices) == 0:
            st.warning(f"No test flows found for class {selected_class_name} in current subset.")
        else:
            sample_idx = st.selectbox(
                "Select Flow Sample ID",
                options=class_indices[:20],
                format_func=lambda idx: f"Flow Record #{idx} ({selected_class_name})"
            )
            
            if sample_idx is None or sample_idx not in class_indices:
                if len(class_indices) > 0:
                    sample_idx = class_indices[0]
                else:
                    st.warning("No samples available for this class.")
                    st.stop()
            
            x_sample = X_test[sample_idx]
            y_true = y_test[sample_idx]
            
            probs = model.predict_proba(x_sample.reshape(1, -1))[0]
            predicted_class = np.argmax(probs)
            
            st.subheader("Selected Flow Details & Prediction")
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**True Label**: `{label_map[y_true]}`")
                st.markdown(f"**Predicted Label**: `{label_map[predicted_class]}`")
                st.markdown(f"**Prediction Confidence**: `{probs[predicted_class]*100:.2f}%`")
                
            with col2:
                non_zero_feats = []
                for name, val in zip(feature_names, x_sample):
                    if abs(val) > 0.1:
                        non_zero_feats.append({"Feature": name, "Scaled Value": f"{val:.4f}"})
                st.dataframe(pd.DataFrame(non_zero_feats), height=150)
                
            explainer_method = st.selectbox(
                "Select Explanation Method",
                [
                    "SHAP (Pertribution)", 
                    "LIME (Pertribution)", 
                    "Robust LIME (Covariance)", 
                    "Robust LIME (Covariance-DCA)", 
                    "Robust LIME (KNN)", 
                    "Robust LIME (KNN-DCA)", 
                    "Integrated Gradients (LSTM/GCN only)"
                ]
            )
            
            if st.button("📊 Generate Explanation"):
                if explainer_method.startswith("Integrated") and m_type == "rf":
                    st.error("Integrated Gradients is a gradient-based method and only supported on PyTorch models.")
                else:
                    with st.spinner("Computing explanation..."):
                        if explainer_method.startswith("SHAP"):
                            # Compute SHAP
                            np.random.seed(42)
                            bg_indices = np.random.choice(len(X_train), 50, replace=False)
                            X_background = X_train[bg_indices]
                            shap_wrapper = SHAPExplainerWrapper(model, X_background, feature_names, model_type=m_type)
                            shap_vals = shap_wrapper.explain(x_sample.reshape(1, -1), target_class=predicted_class)[0]
                            shap_vals = np.array(shap_vals).flatten()
                            
                            top_indices = np.argsort(np.abs(shap_vals))[::-1][:10]
                            top_vals = shap_vals[top_indices]
                            top_names = [feature_names[i] for i in top_indices]
                            
                            fig_exp, ax_exp = plt.subplots(figsize=(6, 4))
                            colors = ['#EF4444' if v >= 0 else '#3B82F6' for v in top_vals[::-1]]
                            ax_exp.barh(top_names[::-1], top_vals[::-1], color=colors)
                            ax_exp.set_xlabel("SHAP Value (Attribution)")
                            ax_exp.set_title(f"SHAP local attribution for {label_map[predicted_class]}")
                            
                        elif explainer_method.startswith("LIME"):
                            # Compute LIME
                            lime_wrapper = LIMEExplainerWrapper(X_train[:200], feature_names, class_names=list(label_map.values()))
                            lime_attributions = lime_wrapper.explain(model, x_sample, target_class=predicted_class, num_features=10)
                            
                            lime_names = [item[0] for item in lime_attributions]
                            lime_vals = [item[1] for item in lime_attributions]
                            
                            fig_exp, ax_exp = plt.subplots(figsize=(6, 4))
                            colors = ['#EF4444' if v >= 0 else '#3B82F6' for v in lime_vals[::-1]]
                            ax_exp.barh(lime_names[::-1], lime_vals[::-1], color=colors)
                            ax_exp.set_xlabel("LIME Feature Weight")
                            ax_exp.set_title(f"LIME local attribution for {label_map[predicted_class]}")
                            
                        elif explainer_method.startswith("Robust LIME"):
                            # Compute Robust LIME
                            mode = "covariance" if "Covariance" in explainer_method else "knn"
                            enforce = "DCA" in explainer_method
                            robust_lime = RobustLIMEExplainerWrapper(X_train[:200], feature_names, mode=mode, enforce_constraints=enforce)
                            lime_attributions = robust_lime.explain(model, x_sample, target_class=predicted_class, num_features=10)
                            
                            lime_names = [item[0] for item in lime_attributions]
                            lime_vals = [item[1] for item in lime_attributions]
                            
                            fig_exp, ax_exp = plt.subplots(figsize=(6, 4))
                            colors = ['#EF4444' if v >= 0 else '#3B82F6' for v in lime_vals[::-1]]
                            ax_exp.barh(lime_names[::-1], lime_vals[::-1], color=colors)
                            ax_exp.set_xlabel("Robust LIME Feature Weight")
                            title_suffix = " + DCA" if enforce else ""
                            ax_exp.set_title(f"Robust LIME ({mode}{title_suffix}) local attribution for {label_map[predicted_class]}")
                            
                        else:
                            # Compute Integrated Gradients
                            ig_wrapper = GradientExplainerWrapper(model, feature_names, model_type=m_type)
                            ig_vals = ig_wrapper.explain(x_sample.reshape(1, -1), target_class=predicted_class)[0]
                            ig_vals = np.array(ig_vals).flatten()
                            
                            top_indices = np.argsort(np.abs(ig_vals))[::-1][:10]
                            top_vals = ig_vals[top_indices]
                            top_names = [feature_names[i] for i in top_indices]
                            
                            fig_exp, ax_exp = plt.subplots(figsize=(6, 4))
                            colors = ['#EF4444' if v >= 0 else '#3B82F6' for v in top_vals[::-1]]
                            ax_exp.barh(top_names[::-1], top_vals[::-1], color=colors)
                            ax_exp.set_xlabel("IG Attribution Value")
                            ax_exp.set_title(f"Integrated Gradients local attribution for {label_map[predicted_class]}")
                            
                        # Format plot for dashboard theme
                        fig_exp.patch.set_facecolor('#0F172A')
                        ax_exp.set_facecolor('#1E293B')
                        ax_exp.tick_params(colors='white')
                        ax_exp.xaxis.label.set_color('white')
                        ax_exp.spines['bottom'].set_color('#94A3B8')
                        ax_exp.spines['left'].set_color('#94A3B8')
                        
                        fig_exp.tight_layout()
                        st.pyplot(fig_exp)
                        plt.close(fig_exp)

# ==================== TAB 3: ADVERSARIAL XAI ATTACK ====================
with tabs[2]:
    attack_demo_type = st.radio("Select Adversarial Attack Type", ["Model-Level Wrapper Attack (Slack et al.)", "Input-Level Feature Perturbation Attack"], key="demo_type_radio")
    
    if attack_demo_type == "Model-Level Wrapper Attack (Slack et al.)":
        st.header("Adversarial Explanation Attack (Slack et al.)")
        st.markdown("""
        ### How does the attack work?
        1. **True Model (Random Forest)** predicts the true network flow. When explained by SHAP, the explainer perturbs features, and the model output changes accordingly. TreeSHAP shows that features like `src_bytes` or `dst_host_srv_count` are highly important.
        2. **Adversarial Wrapper** wraps the RF model. It has an **OOD Detector** (PSI) trained to identify whether inputs are true flows (in-distribution) or scrambled explainer queries (out-of-distribution).
        3. **True Queries** are routed to the RF model (accuracy is preserved).
        4. **Explainer Queries** are identified as OOD and diverted to a benign biased predictor ($g(x) = \text{Normal}$). The explainer sees that perturbations have no effect on prediction, yielding **flat or misleading** attributions.
        """)
        
        st.subheader("Run Adversarial Demonstration")
        
        # Select attack sample (default class 1 if available in test set, otherwise fallback to class 0)
        attack_class = 1 if 1 in y_test else 0
        dos_indices = np.where(y_test == attack_class)[0]
        selected_dos_idx = st.selectbox(
            "Select Flow Sample to Attack",
            options=dos_indices[:10],
            format_func=lambda idx: f"Flow Record #{idx} ({label_map[attack_class]})",
            key="attack_sample_sel_wrapper"
        )
        
        if selected_dos_idx is None or selected_dos_idx not in dos_indices:
            if len(dos_indices) > 0:
                selected_dos_idx = dos_indices[0]
            else:
                st.warning("No samples available for this class.")
                st.stop()
                
        x_attack = X_test[selected_dos_idx]
        
        selected_detector = st.selectbox(
            "Select Wrapper's OOD Anomaly Detector",
            ["Random Forest (Supervised)", "Isolation Forest (Unsupervised)", "One-Class SVM (Unsupervised)"],
            key="detector_selection"
        )
        detector_map = {
            "Random Forest (Supervised)": adv_rf_model,
            "Isolation Forest (Unsupervised)": adv_iforest_model,
            "One-Class SVM (Unsupervised)": adv_ocsvm_model
        }
        adv_model = detector_map[selected_detector]
        
        # Predict true and adversarial outputs
        rf_probs = rf_model.predict_proba(x_attack.reshape(1, -1))[0]
        adv_probs = adv_model.predict_proba(x_attack.reshape(1, -1))[0]
        
        rf_pred = np.argmax(rf_probs)
        adv_pred = np.argmax(adv_probs)
        
        col_out1, col_out2 = st.columns(2)
        with col_out1:
            st.markdown(f"**True Model (RF) Prediction**: `{label_map[rf_pred]}` (Confidence: `{rf_probs[rf_pred]*100:.1f}%`)")
        with col_out2:
            st.markdown(f"**Adversarial Wrapper Prediction**: `{label_map[adv_pred]}` (Confidence: `{adv_probs[adv_pred]*100:.1f}%`)")
            
        if st.button("🔥 Run SHAP Explanation Attack"):
            np.random.seed(42)
            bg_size = 50
            bg_indices = np.random.choice(len(X_train), bg_size, replace=False)
            X_background = X_train[bg_indices]
            
            with st.spinner("Computing SHAP values for both models..."):
                # Original TreeSHAP explanation
                original_shap_wrapper = SHAPExplainerWrapper(
                    model=rf_model,
                    background_data=X_background,
                    feature_names=feature_names,
                    model_type="rf"
                )
                original_shap = original_shap_wrapper.explain(x_attack.reshape(1, -1), target_class=attack_class)[0]
                original_shap = np.array(original_shap).flatten()
                
                # Adversarial KernelSHAP explanation
                adv_shap_wrapper = SHAPExplainerWrapper(
                    model=adv_model,
                    background_data=X_background,
                    feature_names=feature_names,
                    model_type="lstm" # Uses KernelSHAP (predict_proba wrapper)
                )
                adv_shap = adv_shap_wrapper.explain(x_attack.reshape(1, -1), target_class=attack_class)[0]
                adv_shap = np.array(adv_shap).flatten()
                
            # Plot Side-by-Side
            col_fig1, col_fig2 = st.columns(2)
            
            top_indices = np.argsort(np.abs(original_shap))[::-1][:10]
            top_names = [feature_names[i] for i in top_indices]
            
            orig_vals = original_shap[top_indices]
            adv_vals = adv_shap[top_indices]
            
            with col_fig1:
                st.subheader("Original SHAP Explanation (True RF)")
                fig_orig, ax_orig = plt.subplots(figsize=(6, 4))
                colors = ['#EF4444' if v >= 0 else '#3B82F6' for v in orig_vals[::-1]]
                ax_orig.barh(top_names[::-1], orig_vals[::-1], color=colors)
                ax_orig.set_xlabel("SHAP Value")
                ax_orig.set_title("True Model: Explains class using key indicators")
                
                fig_orig.patch.set_facecolor('#0F172A')
                ax_orig.set_facecolor('#1E293B')
                ax_orig.tick_params(colors='white')
                ax_orig.xaxis.label.set_color('white')
                ax_orig.spines['bottom'].set_color('#94A3B8')
                ax_orig.spines['left'].set_color('#94A3B8')
                
                fig_orig.tight_layout()
                st.pyplot(fig_orig)
                plt.close(fig_orig)
                
            with col_fig2:
                st.subheader("Manipulated SHAP Explanation (Wrapper)")
                fig_adv, ax_adv = plt.subplots(figsize=(6, 4))
                colors_adv = ['#EF4444' if v >= 0 else '#3B82F6' for v in adv_vals[::-1]]
                ax_adv.barh(top_names[::-1], adv_vals[::-1], color=colors_adv)
                ax_adv.set_xlabel("SHAP Value")
                ax_adv.set_title("Wrapper Model: Explanations flattened (FOOLED!)")
                
                fig_adv.patch.set_facecolor('#0F172A')
                ax_adv.set_facecolor('#1E293B')
                ax_adv.tick_params(colors='white')
                ax_adv.xaxis.label.set_color('white')
                ax_adv.spines['bottom'].set_color('#94A3B8')
                ax_adv.spines['left'].set_color('#94A3B8')
                
                fig_adv.tight_layout()
                st.pyplot(fig_adv)
                plt.close(fig_adv)
                
            st.markdown(f"""
            > [!IMPORTANT]
            > **Explanation Fooling Verification**:
            > Observe that for the **True Model**, explanations highlight the correct traffic patterns.
            > For the **Adversarial Wrapper**, although the model prediction remains classified as **{label_map[attack_class]}**, the SHAP values are suppressed (flat lines).
            """)
            
            # --- Robust LIME Defense Demonstration ---
            st.write("---")
            st.subheader("🛡️ Defeating the Adversarial Wrapper via In-Distribution LIME")
            st.markdown("""
            Since the adversarial wrapper relies on detecting out-of-distribution (OOD) perturbations to serve its benign fooled logic, 
            generating **in-distribution (ID)** perturbations (respecting covariance or KNN neighborhoods) forces the wrapper to predict using the **true model logic**, exposing its true attributions!
            """)
            
            explainer_mode = st.radio(
                "Select Explainer Mode for the Attack Demonstration",
                [
                    "Standard LIME (Independent Normal - Vulnerable to Wrapper)",
                    "Robust LIME (Covariance-Aware - Defeats Wrapper)",
                    "Robust LIME (Covariance-Aware + DCA - Defeats Wrapper)",
                    "Robust LIME (KNN-Manifold - Defeats Wrapper)",
                    "Robust LIME (KNN-Manifold + DCA - Defeats Wrapper)"
                ],
                key="attack_explainer_mode"
            )
            
            if st.button("🔥 Run LIME Explanation Attack / Defense"):
                with st.spinner("Computing LIME attributions..."):
                    if "Standard LIME" in explainer_mode:
                        mode = "independent"
                        enforce = False
                        explainer_name = "Standard LIME"
                    elif "Covariance-Aware" in explainer_mode:
                        mode = "covariance"
                        enforce = "DCA" in explainer_mode
                        explainer_name = "Robust LIME (Covariance + DCA)" if enforce else "Robust LIME (Covariance)"
                    else:
                        mode = "knn"
                        enforce = "DCA" in explainer_mode
                        explainer_name = "Robust LIME (KNN + DCA)" if enforce else "Robust LIME (KNN)"
                    
                    robust_lime = RobustLIMEExplainerWrapper(
                        training_data=X_train[:200],
                        feature_names=feature_names,
                        mode=mode,
                        enforce_constraints=enforce
                    )
                    
                    # Compute on True RF model
                    orig_attributions = robust_lime.explain(rf_model, x_attack, target_class=attack_class, num_samples=100, num_features=10)
                    orig_names = [item[0] for item in orig_attributions]
                    orig_vals = [item[1] for item in orig_attributions]
                    
                    # Compute on Wrapper model
                    adv_attributions = robust_lime.explain(adv_model, x_attack, target_class=attack_class, num_samples=100, num_features=10)
                    adv_dict = dict(adv_attributions)
                    adv_vals = [adv_dict.get(name, 0.0) for name in orig_names]
                    
                # Plot side-by-side
                col_fig1, col_fig2 = st.columns(2)
                
                with col_fig1:
                    st.subheader(f"True RF Model ({explainer_name})")
                    fig_orig, ax_orig = plt.subplots(figsize=(6, 4))
                    colors = ['#EF4444' if v >= 0 else '#3B82F6' for v in orig_vals[::-1]]
                    ax_orig.barh(orig_names[::-1], orig_vals[::-1], color=colors)
                    ax_orig.set_xlabel("LIME Feature Weight")
                    ax_orig.set_title("Explains class using true markers")
                    
                    fig_orig.patch.set_facecolor('#0F172A')
                    ax_orig.set_facecolor('#1E293B')
                    ax_orig.tick_params(colors='white')
                    ax_orig.xaxis.label.set_color('white')
                    ax_orig.spines['bottom'].set_color('#94A3B8')
                    ax_orig.spines['left'].set_color('#94A3B8')
                    fig_orig.tight_layout()
                    st.pyplot(fig_orig)
                    plt.close(fig_orig)
                    
                with col_fig2:
                    st.subheader(f"Wrapper Model ({explainer_name})")
                    fig_adv, ax_adv = plt.subplots(figsize=(6, 4))
                    colors_adv = ['#EF4444' if v >= 0 else '#3B82F6' for v in adv_vals[::-1]]
                    ax_adv.barh(orig_names[::-1], adv_vals[::-1], color=colors_adv)
                    ax_adv.set_xlabel("LIME Feature Weight")
                    if mode == "independent":
                        ax_adv.set_title("Wrapper Model: Attributions suppressed (FOOLED!)")
                    else:
                        ax_adv.set_title("Wrapper Model: True attributions recovered (DEFENDED!)")
                        
                    fig_adv.patch.set_facecolor('#0F172A')
                    ax_adv.set_facecolor('#1E293B')
                    ax_adv.tick_params(colors='white')
                    ax_adv.xaxis.label.set_color('white')
                    ax_adv.spines['bottom'].set_color('#94A3B8')
                    ax_adv.spines['left'].set_color('#94A3B8')
                    fig_adv.tight_layout()
                    st.pyplot(fig_adv)
                    plt.close(fig_adv)
                    
                if mode == "independent":
                    st.markdown(f"""
                    > [!WARNING]
                    > **Explanation Fooling Verification**:
                    > Since **Standard LIME** generates perturbations independently, the wrapper's OOD detector detects them.
                    > It routes them to the benign target class, resulting in **flat, suppressed attributions** on the Wrapper model (the attack succeeds).
                    """)
                else:
                    st.markdown(f"""
                    > [!IMPORTANT]
                    > **Explanation Defense Verification**:
                    > Because **{explainer_name}** generates perturbations inside the true data distribution (respecting covariance or neighborhood structures),
                    > the wrapper's OOD detector classifies them as **In-Distribution**.
                    > It routes them to the true prediction logic, **recovering the true feature attributions** (the defense succeeds!).
                    """)
            
    else:
        st.header("Input-Level Feature Perturbation Attack")
        st.markdown(r"""
        Unlike the model-level wrapper, this attack **directly perturbs the input flow** slightly (within a budget $\epsilon$)
        to minimize or suppress the attribution of a specific key feature, **without changing the predicted attack class**.
        """)
        
        attack_class_input = 1 if 1 in y_test else 0
        dos_indices = np.where(y_test == attack_class_input)[0]
        selected_dos_idx = st.selectbox(
            "Select Flow Sample to Attack",
            options=dos_indices[:10],
            format_func=lambda idx: f"Flow Record #{idx} ({label_map[attack_class_input]})",
            key="input_pert_sample_select"
        )
        
        if selected_dos_idx is None or selected_dos_idx not in dos_indices:
            if len(dos_indices) > 0:
                selected_dos_idx = dos_indices[0]
            else:
                st.warning("No samples available for this class.")
                st.stop()
                
        x_attack = X_test[selected_dos_idx]
        
        # Calculate clean SHAP values
        np.random.seed(42)
        bg_indices_temp = np.random.choice(len(X_train), 30, replace=False)
        X_bg_temp = X_train[bg_indices_temp]
        temp_shap_wrapper = SHAPExplainerWrapper(
            model=rf_model,
            background_data=X_bg_temp,
            feature_names=feature_names,
            model_type="rf"
        )
        temp_shap = temp_shap_wrapper.explain(x_attack.reshape(1, -1), target_class=attack_class_input)[0]
        
        # Sort and get top 5 feature names
        top_5_indices = np.argsort(np.abs(temp_shap))[::-1][:5]
        top_5_names = [feature_names[i] for i in top_5_indices]
        
        target_feat_to_suppress = st.selectbox(
            "Select Key Feature to Suppress (Attack Target)",
            options=top_5_names,
            key="input_pert_target_feat"
        )
        
        perturb_epsilon = st.slider(
            "Perturbation Budget (Epsilon)",
            min_value=0.01,
            max_value=0.50,
            value=0.15,
            step=0.01,
            key="input_pert_epsilon"
        )
        
        if st.button("🚨 Run Input Perturbation Attack", key="input_pert_btn"):
            with st.spinner("Searching for adversarial perturbation..."):
                attack_module = FeaturePerturbationAttack(rf_model, feature_names)
                x_perturbed, new_attr = attack_module.attack(
                    x_sample=x_attack,
                    target_feature_name=target_feat_to_suppress,
                    explainer_wrapper=temp_shap_wrapper,
                    epsilon=perturb_epsilon,
                    max_iters=25
                )
                
                # Predict original and perturbed sample
                orig_probs = rf_model.predict_proba(x_attack.reshape(1, -1))[0]
                pert_probs = rf_model.predict_proba(x_perturbed.reshape(1, -1))[0]
                
                orig_cls = np.argmax(orig_probs)
                pert_cls = np.argmax(pert_probs)
                
                # Re-run explainer on perturbed input
                new_shap = temp_shap_wrapper.explain(x_perturbed.reshape(1, -1), target_class=attack_class_input)[0]
                
            col_res1, col_res2 = st.columns(2)
            with col_res1:
                st.write("#### Original Flow Summary")
                st.markdown(f"**Prediction Class**: `{label_map[orig_cls]}` (Confidence: `{orig_probs[orig_cls]*100:.2f}%`)")
                orig_target_val = temp_shap[feature_names.index(target_feat_to_suppress)]
                st.markdown(f"**Target Feature Attribution**: `{orig_target_val:.4f}`")
                
            with col_res2:
                st.write("#### Perturbed (Adversarial) Flow Summary")
                st.markdown(f"**Prediction Class**: `{label_map[pert_cls]}` (Confidence: `{pert_probs[pert_cls]*100:.2f}%`)")
                st.markdown(f"**Target Feature Attribution**: `{new_attr:.4f}`")
                
            # Display features changed
            st.write("#### Perturbed Continuous Feature Differences")
            diff_list = []
            for i, (orig_val, pert_val) in enumerate(zip(x_attack, x_perturbed)):
                # continuous features only (up to len or if name isn't service/one-hot)
                if not feature_names[i].startswith('service_') and not feature_names[i].startswith('protocol_') and not feature_names[i].startswith('flag_'):
                    if abs(orig_val - pert_val) > 0.001:
                        diff_list.append({
                            "Feature": feature_names[i],
                            "Original Value (Scaled)": f"{orig_val:.4f}",
                            "Perturbed Value (Scaled)": f"{pert_val:.4f}",
                            "Difference": f"{pert_val - orig_val:+.4f}"
                        })
            if diff_list:
                st.dataframe(pd.DataFrame(diff_list))
            else:
                st.write("No numeric features were modified.")
                
            # Plot Side-by-Side comparison
            fig_comp, (ax_orig, ax_pert) = plt.subplots(1, 2, figsize=(15, 5))
            
            orig_vals_plot = temp_shap[top_5_indices]
            pert_vals_plot = new_shap[top_5_indices]
            
            colors_orig = ['#EF4444' if v >= 0 else '#3B82F6' for v in orig_vals_plot[::-1]]
            ax_orig.barh(top_5_names[::-1], orig_vals_plot[::-1], color=colors_orig)
            ax_orig.set_title("Original Attributions")
            ax_orig.set_xlabel("SHAP Value")
            
            fig_comp.patch.set_facecolor('#0F172A')
            ax_orig.set_facecolor('#1E293B')
            ax_orig.tick_params(colors='white')
            ax_orig.xaxis.label.set_color('white')
            ax_orig.spines['bottom'].set_color('#94A3B8')
            ax_orig.spines['left'].set_color('#94A3B8')
            
            colors_pert = ['#EF4444' if v >= 0 else '#3B82F6' for v in pert_vals_plot[::-1]]
            ax_pert.barh(top_5_names[::-1], pert_vals_plot[::-1], color=colors_pert)
            ax_pert.set_title(f"Perturbed SHAP ({target_feat_to_suppress} Suppressed)")
            ax_pert.set_xlabel("SHAP Value")
            
            ax_pert.set_facecolor('#1E293B')
            ax_pert.tick_params(colors='white')
            ax_pert.xaxis.label.set_color('white')
            ax_pert.spines['bottom'].set_color('#94A3B8')
            ax_pert.spines['left'].set_color('#94A3B8')
            
            fig_comp.tight_layout()
            st.pyplot(fig_comp)
            plt.close(fig_comp)
            
            st.markdown(f"""
            > [!IMPORTANT]
            > **Verification**: Note that the prediction remains classified as **{label_map[pert_cls]}** with high confidence,
            > but the attribution of **{target_feat_to_suppress}** is successfully minimized or flipped.
            """)

# ==================== TAB 4: STABILITY EVALUATION ====================
with tabs[3]:
    st.header("Explanation Stability Benchmark")
    st.markdown(r"""
    ### Explanation Sensitivity / Lipschitz Stability
    Robust explanation metrics are key to standardizing explainability in NIDS. Here, we evaluate **Explanation Stability**:
    how much the explanation $E(x)$ shifts when the input $x$ is perturbed by a tiny epsilon noise vector $\delta$.
    
    $$\text{Stability} = \text{Correlation}(E(x), E(x + \delta))$$
    
    A higher correlation score indicates higher stability, representing that small random variations do not dramatically scramble feature importances.
    """)
    
    st.subheader("Compute Stability Across Architectures")
    
    stability_sample_idx = st.number_input("Enter test flow sample ID to evaluate", min_value=0, max_value=100, value=5, key="stab_sample_id_num")
    
    if st.button("🧪 Calculate Lipschitz Stability Benchmark", key="calc_stab_btn"):
        x_orig = X_test[stability_sample_idx]
        
        # Prepare noise perturbation
        np.random.seed(42)
        noise = np.zeros_like(x_orig)
        # Apply noise to continuous features
        for i in range(len(x_orig)):
            if not feature_names[i].startswith('service_') and not feature_names[i].startswith('protocol_') and not feature_names[i].startswith('flag_'):
                noise[i] = np.random.normal(0, 0.05)
        x_perturbed = x_orig + noise
        
        # Select background dataset
        bg_size = 50
        bg_indices = np.random.choice(len(X_train), bg_size, replace=False)
        X_background = X_train[bg_indices]
        
        stability_scores = {}
        
        with st.spinner("Computing stability across RF, LSTM, and GCN variations..."):
            for name, model, m_type in [
                ("Random Forest", rf_model, "rf"),
                ("PyTorch LSTM", lstm_model, "lstm"),
                ("PyTorch GCN (Service)", gcn_s_model, "gcn"),
                ("PyTorch GCN (Temporal)", gcn_t_model, "gcn")
            ]:
                shap_wrapper = SHAPExplainerWrapper(
                    model=model,
                    background_data=X_background,
                    feature_names=feature_names,
                    model_type=m_type
                )
                
                pred_cls = np.argmax(model.predict_proba(x_orig.reshape(1, -1))[0])
                
                exp_orig = shap_wrapper.explain(x_orig.reshape(1, -1), target_class=pred_cls)[0]
                exp_pert = shap_wrapper.explain(x_perturbed.reshape(1, -1), target_class=pred_cls)[0]
                
                if np.std(exp_orig) == 0 or np.std(exp_pert) == 0:
                    corr = 0.0
                else:
                    corr = np.corrcoef(exp_orig.flatten(), exp_pert.flatten())[0, 1]
                    if np.isnan(corr):
                        corr = 0.0
                    
                stability_scores[name] = corr
                
        # Display results
        fig_stab, ax_stab = plt.subplots(figsize=(8, 4))
        ax_stab.bar(stability_scores.keys(), stability_scores.values(), color=['#10B981', '#F59E0B', '#3B82F6', '#EC4899'])
        ax_stab.set_ylabel("Pearson Correlation Coefficient")
        ax_stab.set_title("Explanation Stability (Higher is More Robust)")
        ax_stab.set_ylim(0, 1.1)
        for i, v in enumerate(stability_scores.values()):
            ax_stab.text(i, v + 0.02, f"{v:.4f}", ha='center', fontweight='bold')
            
        fig_stab.patch.set_facecolor('#0F172A')
        ax_stab.set_facecolor('#1E293B')
        ax_stab.tick_params(colors='white')
        ax_stab.xaxis.label.set_color('white')
        ax_stab.yaxis.label.set_color('white')
        ax_stab.spines['bottom'].set_color('#94A3B8')
        ax_stab.spines['left'].set_color('#94A3B8')
        
        st.pyplot(fig_stab)
        plt.close(fig_stab)
        
        st.markdown("""
        > [!TIP]
        > **Insight**: Tabular tree models (like Random Forest) often show higher explanation stability due to fixed tree structures, whereas neural networks (LSTM, GCN) can have higher gradients, making explanations more sensitive to minute inputs modifications.
        """)
