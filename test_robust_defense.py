import os
import sys
import numpy as np

# Add project root to path
project_dir = r"c:\Users\Tushar\.gemini\antigravity-ide\scratch\xai-ids-benchmark"
sys.path.append(project_dir)

from preprocess import load_and_preprocess_data
from models.random_forest import RandomForestIDSModel
from attacks.adversarial_xai import AdversarialXAIWrapper
from explainers.robust_lime import RobustLIMEExplainerWrapper

def verify():
    data_dir = os.path.join(project_dir, "data")
    checkpoints_dir = os.path.join(project_dir, "checkpoints")
    
    # Load data
    data = load_and_preprocess_data(data_dir)
    X_train = data['X_train']
    X_test = data['X_test']
    feature_names = data['feature_names']
    
    # Load Models
    rf_model = RandomForestIDSModel().load(os.path.join(checkpoints_dir, "rf_model_nsl.pkl"))
    adv_model = AdversarialXAIWrapper(base_model=rf_model, num_classes=5).load(os.path.join(checkpoints_dir, "adv_wrapper_nsl.pkl"))
    adv_model.base_model = rf_model
    
    # Select a test sample that has label 1 (DoS)
    y_test = data['y_test']
    dos_indices = np.where(y_test == 1)[0]
    sample_idx = dos_indices[0]
    x_sample = X_test[sample_idx]
    
    print(f"Verifying sample {sample_idx}...")
    
    # Check the percentage of perturbed samples classified as In-Distribution (ID = 1) by the OOD detector (psi)
    
    # 1. Standard LIME
    standard_lime = RobustLIMEExplainerWrapper(X_train[:200], feature_names, mode="independent")
    std_pert = standard_lime._generate_perturbations(x_sample, num_samples=100)
    std_id_preds = adv_model.psi.predict(std_pert) == 1
    std_id_pct = np.mean(std_id_preds) * 100
    print(f"Standard LIME - Percentage of perturbations classified as In-Distribution: {std_id_pct:.2f}%")
    
    # 2. Robust LIME (Covariance)
    robust_lime_cov = RobustLIMEExplainerWrapper(X_train[:200], feature_names, mode="covariance")
    cov_pert = robust_lime_cov._generate_perturbations(x_sample, num_samples=100)
    cov_id_preds = adv_model.psi.predict(cov_pert) == 1
    cov_id_pct = np.mean(cov_id_preds) * 100
    print(f"Robust LIME (Covariance) - Percentage of perturbations classified as In-Distribution: {cov_id_pct:.2f}%")
    
    # 3. Robust LIME (KNN)
    robust_lime_knn = RobustLIMEExplainerWrapper(X_train[:200], feature_names, mode="knn")
    knn_pert = robust_lime_knn._generate_perturbations(x_sample, num_samples=100)
    knn_id_preds = adv_model.psi.predict(knn_pert) == 1
    knn_id_pct = np.mean(knn_id_preds) * 100
    print(f"Robust LIME (KNN) - Percentage of perturbations classified as In-Distribution: {knn_id_pct:.2f}%")
    
    # Assertions
    # We expect Standard LIME perturbations to be heavily flagged as OOD (low ID percentage, e.g., < 45%)
    # We expect KNN-Manifold perturbations to be mostly classified as ID (high ID percentage, e.g., > 90%)
    assert std_id_pct < 45, f"Standard LIME should have low ID percentage, got {std_id_pct}%"
    assert knn_id_pct > 90, f"KNN LIME should have high ID percentage, got {knn_id_pct}%"
    print("\nVerification successful! Robust KNN explainer successfully bypassed the wrapper's OOD detector.")

if __name__ == "__main__":
    verify()
