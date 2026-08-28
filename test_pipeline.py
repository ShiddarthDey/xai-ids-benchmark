import os
import unittest
import numpy as np
import torch
from preprocess import (
    load_and_preprocess_data,
    download_cicids2017_subset,
    load_and_preprocess_cicids2017
)
from models.random_forest import RandomForestIDSModel
from models.lstm import LSTMIDSModel
from models.gcn import GCNIDSModel
from explainers.shap_explainer import SHAPExplainerWrapper
from explainers.lime_explainer import LIMEExplainerWrapper
from explainers.gradient_explainer import GradientExplainerWrapper
from attacks.adversarial_xai import AdversarialXAIWrapper, FeaturePerturbationAttack
from explainers.robust_lime import RobustLIMEExplainerWrapper

class TestXAIIDSPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.project_dir = os.path.dirname(os.path.abspath(__file__))
        cls.data_dir = os.path.join(cls.project_dir, "data")
        
        # Load and subset data for fast testing
        cls.data = load_and_preprocess_data(cls.data_dir)
        cls.X_train = cls.data['X_train'][:200]
        cls.y_train = cls.data['y_train'][:200]
        cls.X_test = cls.data['X_test'][:50]
        cls.y_test = cls.data['y_test'][:50]
        cls.feature_names = cls.data['feature_names']
        
        cls.input_dim = cls.X_train.shape[1]
        
    def test_1_preprocessing(self):
        self.assertEqual(len(self.feature_names), self.input_dim)
        self.assertTrue(self.X_train.shape[0] > 0)
        self.assertTrue(self.X_test.shape[0] > 0)
        # Verify macro-labels fall within 0-4 range
        self.assertTrue(all(y >= 0 and y < 5 for y in self.y_train))
        
    def test_2_random_forest(self):
        rf = RandomForestIDSModel(n_estimators=10, max_depth=5)
        rf.fit(self.X_train, self.y_train)
        
        preds = rf.predict(self.X_test)
        self.assertEqual(preds.shape[0], self.X_test.shape[0])
        
        probs = rf.predict_proba(self.X_test)
        self.assertEqual(probs.shape, (self.X_test.shape[0], 5))
        
    def test_3_lstm(self):
        lstm = LSTMIDSModel(
            input_dim=self.input_dim,
            hidden_dim=16,
            epochs=2,
            batch_size=32,
            time_steps=5
        )
        lstm.fit(self.X_train, self.y_train)
        
        preds = lstm.predict(self.X_test)
        self.assertEqual(preds.shape[0], self.X_test.shape[0])
        
        probs = lstm.predict_proba(self.X_test)
        self.assertEqual(probs.shape, (self.X_test.shape[0], 5))
        
    def test_4_gcn(self):
        gcn = GCNIDSModel(
            input_dim=self.input_dim,
            feature_names=self.feature_names,
            hidden_dim=16,
            epochs=2,
            batch_size=32,
            adjacency_heuristic='service'
        )
        gcn.fit(self.X_train, self.y_train)
        
        preds = gcn.predict(self.X_test)
        self.assertEqual(preds.shape[0], self.X_test.shape[0])
        
        probs = gcn.predict_proba(self.X_test)
        self.assertEqual(probs.shape, (self.X_test.shape[0], 5))
        
    def test_5_explainers(self):
        # Setup small RF model to explain
        rf = RandomForestIDSModel(n_estimators=5, max_depth=3)
        rf.fit(self.X_train, self.y_train)
        
        # Test SHAP
        bg_data = self.X_train[:20]
        shap_wrapper = SHAPExplainerWrapper(rf, bg_data, self.feature_names, model_type="rf")
        
        x_sample = self.X_test[0]
        shap_vals = shap_wrapper.explain(x_sample.reshape(1, -1), target_class=1)
        self.assertEqual(shap_vals.shape, (1, self.input_dim))
        
        importance = shap_wrapper.get_feature_importance(x_sample.reshape(1, -1), target_class=1)
        self.assertEqual(len(importance), self.input_dim)
        
        # Test LIME
        lime_wrapper = LIMEExplainerWrapper(self.X_train[:50], self.feature_names)
        lime_att = lime_wrapper.explain(rf, x_sample, target_class=1, num_features=5)
        self.assertEqual(len(lime_att), 5)
        self.assertTrue(all(isinstance(item[0], str) and isinstance(item[1], float) for item in lime_att))
        
    def test_6_adversarial_wrapper(self):
        rf = RandomForestIDSModel(n_estimators=5, max_depth=3)
        rf.fit(self.X_train, self.y_train)
        
        adv = AdversarialXAIWrapper(base_model=rf, num_classes=5, target_bias_class=0)
        adv.fit(self.X_train, self.y_train)
        
        # Check standard test output
        preds = adv.predict(self.X_test)
        self.assertEqual(preds.shape[0], self.X_test.shape[0])
        
        probs = adv.predict_proba(self.X_test)
        self.assertEqual(probs.shape, (self.X_test.shape[0], 5))

    def test_7_input_perturbation_attack(self):
        rf = RandomForestIDSModel(n_estimators=5, max_depth=3)
        rf.fit(self.X_train, self.y_train)
        
        bg_data = self.X_train[:20]
        shap_wrapper = SHAPExplainerWrapper(rf, bg_data, self.feature_names, model_type="rf")
        
        # Select a sample where we want to suppress the most important feature
        x_sample = self.X_test[0]
        orig_explanation = shap_wrapper.explain(x_sample.reshape(1, -1), target_class=1)[0]
        top_feature_idx = np.argmax(np.abs(orig_explanation))
        target_feature_name = self.feature_names[top_feature_idx]
        
        attack_module = FeaturePerturbationAttack(rf, self.feature_names)
        x_perturbed, new_attr = attack_module.attack(
            x_sample, 
            target_feature_name, 
            shap_wrapper, 
            epsilon=0.2, 
            max_iters=10
        )
        
        # Verify prediction class didn't change
        orig_pred = rf.predict(x_sample.reshape(1, -1))[0]
        pert_pred = rf.predict(x_perturbed.reshape(1, -1))[0]
        self.assertEqual(orig_pred, pert_pred)
        
        # Verify attribution was updated (should be less than or equal in absolute magnitude)
        self.assertTrue(abs(new_attr) <= abs(orig_explanation[top_feature_idx]))

    def test_8_cicids2017_preprocessing(self):
        # Verify loading and preprocessing for CICIDS2017
        cic_csv_path = os.path.join(self.data_dir, "cicids2017_subset.csv")
        if not os.path.exists(cic_csv_path):
            download_cicids2017_subset(cic_csv_path, num_lines=1000)
            
        cic_data = load_and_preprocess_cicids2017(self.data_dir)
        self.assertIn('X_train', cic_data)
        self.assertIn('y_train', cic_data)
        self.assertIn('X_test', cic_data)
        self.assertIn('y_test', cic_data)
        self.assertIn('feature_names', cic_data)
        
        self.assertEqual(cic_data['X_train'].shape[1], len(cic_data['feature_names']))
        self.assertTrue(all(y in [0, 1] for y in cic_data['y_train']))

    def test_9_gcn_heuristics(self):
        # Service-based
        gcn_service = GCNIDSModel(
            input_dim=self.input_dim,
            feature_names=self.feature_names,
            hidden_dim=16,
            epochs=1,
            batch_size=32,
            adjacency_heuristic='service'
        )
        gcn_service.fit(self.X_train, self.y_train)
        preds_s = gcn_service.predict(self.X_test)
        self.assertEqual(preds_s.shape[0], self.X_test.shape[0])
        
        # Temporal-based
        gcn_temporal = GCNIDSModel(
            input_dim=self.input_dim,
            feature_names=self.feature_names,
            hidden_dim=16,
            epochs=1,
            batch_size=32,
            adjacency_heuristic='temporal'
        )
        gcn_temporal.fit(self.X_train, self.y_train)
        preds_t = gcn_temporal.predict(self.X_test)
        self.assertEqual(preds_t.shape[0], self.X_test.shape[0])

    def test_10_gradient_explainer(self):
        # Train a small GCN and a small LSTM model
        gcn = GCNIDSModel(
            input_dim=self.input_dim,
            feature_names=self.feature_names,
            hidden_dim=16,
            epochs=1,
            batch_size=32,
            adjacency_heuristic='temporal'
        )
        gcn.fit(self.X_train, self.y_train)
        
        lstm = LSTMIDSModel(
            input_dim=self.input_dim,
            hidden_dim=16,
            epochs=1,
            batch_size=32,
            time_steps=5
        )
        lstm.fit(self.X_train, self.y_train)
        
        # Test GCN IG Explainer
        gcn_explainer = GradientExplainerWrapper(gcn, self.feature_names, model_type='gcn')
        x_sample = self.X_test[0]
        attributions_gcn = gcn_explainer.explain(x_sample.reshape(1, -1), target_class=1, steps=5)
        self.assertEqual(attributions_gcn.shape, (1, self.input_dim))
        
        importance_gcn = gcn_explainer.get_feature_importance(x_sample.reshape(1, -1), target_class=1, steps=5)
        self.assertEqual(len(importance_gcn), self.input_dim)
        
        # Test LSTM IG Explainer
        lstm_explainer = GradientExplainerWrapper(lstm, self.feature_names, model_type='lstm')
        attributions_lstm = lstm_explainer.explain(x_sample.reshape(1, -1), target_class=1, steps=5)
        self.assertEqual(attributions_lstm.shape, (1, self.input_dim))
        
        importance_lstm = lstm_explainer.get_feature_importance(x_sample.reshape(1, -1), target_class=1, steps=5)
        self.assertEqual(len(importance_lstm), self.input_dim)

    def test_11_robust_lime(self):
        # Fit a small RandomForest model
        rf = RandomForestIDSModel(n_estimators=5, max_depth=3)
        rf.fit(self.X_train, self.y_train)
        
        # Instantiate Robust LIME explainer with constraints
        robust_lime = RobustLIMEExplainerWrapper(
            training_data=self.X_train[:100],
            feature_names=self.feature_names,
            K=3,
            beta=0.1,
            enforce_constraints=True
        )
        
        x_sample = self.X_test[0]
        
        # Validate all sampling modes
        for mode in ['independent', 'covariance', 'knn']:
            robust_lime.set_mode(mode)
            explanation = robust_lime.explain(rf, x_sample, target_class=1, num_samples=30, num_features=5)
            self.assertEqual(len(explanation), 5)
            self.assertTrue(all(isinstance(item[0], str) and isinstance(item[1], float) for item in explanation))
            
            # Verify one-hot constraints are perfectly satisfied in generated perturbations
            perts = robust_lime._generate_perturbations(x_sample, num_samples=10)
            from explainers.evaluation import calculate_domain_feasibility
            dfr = calculate_domain_feasibility(perts, self.feature_names)
            self.assertEqual(dfr, 1.0) # DCA must enforce 100% feasibility

    def test_12_evaluation_suite(self):
        from explainers.evaluation import calculate_fidelity_curves, calculate_lipschitz_stability, benchmark_xai_suite
        # Train a small RF model
        rf = RandomForestIDSModel(n_estimators=5, max_depth=3)
        rf.fit(self.X_train, self.y_train)
        
        x_sample = self.X_test[0]
        bg_means = np.mean(self.X_train[:50], axis=0)
        
        # Test Fidelity calculations
        dummy_attributions = np.random.normal(0, 1, self.input_dim)
        fidelity = calculate_fidelity_curves(
            model=rf,
            x_sample=x_sample,
            attributions=dummy_attributions,
            target_class=1,
            feature_names=self.feature_names,
            background_means=bg_means,
            steps=10
        )
        self.assertIn("deletion_auc", fidelity)
        self.assertIn("insertion_auc", fidelity)
        self.assertEqual(len(fidelity["deletion_probs"]), 11)
        self.assertEqual(len(fidelity["insertion_probs"]), 11)
        
        # Test Lipschitz Stability
        robust_lime = RobustLIMEExplainerWrapper(
            training_data=self.X_train[:50],
            feature_names=self.feature_names,
            mode='knn',
            K=3
        )
        stab_mean, stab_std = calculate_lipschitz_stability(
            model=rf,
            explainer_wrapper=robust_lime,
            x_sample=x_sample,
            target_class=1,
            feature_names=self.feature_names,
            noise_std=0.05,
            num_perturbations=3
        )
        self.assertTrue(isinstance(stab_mean, float))
        self.assertTrue(isinstance(stab_std, float))
        
        # Test XAI Suite benchmarking
        results = benchmark_xai_suite(
            model=rf,
            explainer_wrapper=robust_lime,
            X_eval=self.X_test[:5],
            y_eval=self.y_test[:5],
            feature_names=self.feature_names,
            background_means=bg_means,
            num_samples=2
        )
        self.assertIn("latency_ms", results)
        self.assertIn("stability_mean", results)
        self.assertIn("stability_std", results)
        self.assertIn("deletion_auc", results)
        self.assertIn("insertion_auc", results)
        self.assertIn("feasibility", results)
        self.assertIn("bypass_rate", results)

    def test_13_dfr_and_unsupervised_detectors(self):
        # 1. Test DFR on non-enforced perturbations
        lime_no_dca = RobustLIMEExplainerWrapper(
            training_data=self.X_train[:100],
            feature_names=self.feature_names,
            mode="independent",
            enforce_constraints=False
        )
        x_sample = self.X_test[0]
        perts_no_dca = lime_no_dca._generate_perturbations(x_sample, num_samples=50)
        from explainers.evaluation import calculate_domain_feasibility
        dfr_no_dca = calculate_domain_feasibility(perts_no_dca, self.feature_names)
        self.assertTrue(dfr_no_dca < 1.0) # standard LIME perturbations violate constraints
        
        # 2. Test unsupervised OOD detectors fit/predict/save/load
        rf = RandomForestIDSModel(n_estimators=5, max_depth=3)
        rf.fit(self.X_train, self.y_train)
        
        for det in ["iforest", "ocsvm"]:
            adv = AdversarialXAIWrapper(base_model=rf, num_classes=5, detector_type=det)
            adv.fit(self.X_train, self.y_train)
            
            # Predict and check output shape
            preds = adv.predict(self.X_test)
            self.assertEqual(preds.shape[0], self.X_test.shape[0])
            
            # Save and load checkpoint
            save_path = os.path.join(self.data_dir, f"test_adv_wrapper_{det}.pkl")
            adv.save(save_path)
            
            adv_loaded = AdversarialXAIWrapper(base_model=rf, num_classes=5, detector_type=det).load(save_path)
            self.assertEqual(adv_loaded.detector_type, det)
            
            # Clean up
            if os.path.exists(save_path):
                os.remove(save_path)

if __name__ == "__main__":
    unittest.main()
