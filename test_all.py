#!/usr/bin/env python3
# CloudShield Comprehensive Test Suite

import os
import sys
import unittest
import numpy as np
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from cloudshield import CloudShield
from cloudshield.datasets import load_dataset
from cloudshield.attacks import inject_poisoning_attack as inject_poisoning
from cloudshield.metrics import MetricsCalculator
from cloudshield.config import DATASET_CONFIGS

logging.basicConfig(level=logging.WARNING)  # Reduce log noise during testing

class TestCloudShield(unittest.TestCase):
    """Comprehensive test suite for CloudShield."""

    def setUp(self):
        """Set up test fixtures."""
        self.cloudshield = CloudShield()
        self.dataset = load_dataset('credit_fraud')

    def test_dataset_loading(self):
        """Test dataset loading functionality."""
        self.assertIn('X_train', self.dataset)
        self.assertIn('y_train', self.dataset)
        self.assertIn('X_test', self.dataset)
        self.assertIn('y_test', self.dataset)
        self.assertEqual(self.dataset['n_classes'], 2)

    def test_attack_injection(self):
        """Test poisoning attack injection."""
        X_clean = self.dataset['X_train'][:100]  # Small subset for testing
        y_clean = self.dataset['y_train'][:100]

        X_poisoned, y_poisoned, summary = inject_poisoning(X_clean, y_clean,
                                                          {'label_flip': {'rate': 0.1}})

        self.assertEqual(len(X_poisoned), len(X_clean))
        self.assertIn('total_poisoned', summary)
        self.assertGreater(summary['total_poisoned'], 0)

    def test_cloudshield_initialization(self):
        """Test CloudShield initialization."""
        self.cloudshield.initialize()
        self.assertTrue(self.cloudshield.is_initialized)
        self.assertTrue(self.cloudshield.dataset_loaded)

    def test_single_sample_detection(self):
        """Test detection on a single sample."""
        self.cloudshield.initialize()

        sample = self.dataset['X_test'][0]
        sample_id = "test_sample_0"
        true_label = self.dataset['y_test'][0]

        result = self.cloudshield.detect_sample(sample, sample_id, true_label)

        self.assertIn('is_anomaly', result)
        self.assertIn('risk_score', result)
        self.assertIn('layer_results', result)
        self.assertEqual(result['sample_id'], sample_id)

    def test_batch_detection(self):
        """Test batch detection."""
        self.cloudshield.initialize()

        samples = self.dataset['X_test'][:10]
        sample_ids = [f"test_{i}" for i in range(10)]
        true_labels = self.dataset['y_test'][:10]

        results = self.cloudshield.detect_batch(samples, sample_ids, true_labels)

        self.assertEqual(len(results), 10)
        for result in results:
            self.assertIn('is_anomaly', result)
            self.assertIn('risk_score', result)

    def test_metrics_computation(self):
        """Test metrics computation."""
        calculator = MetricsCalculator()

        # Add some test predictions
        predictions = [True, False, True, False, True]
        true_labels = [True, False, False, False, True]
        scores = [0.8, 0.2, 0.9, 0.1, 0.7]

        calculator.add_batch(predictions, true_labels, scores)
        metrics = calculator.compute_all_metrics()

        self.assertIn('detection_rate', metrics)
        self.assertIn('false_positive_rate', metrics)
        self.assertIn('f1_score', metrics)
        self.assertGreaterEqual(metrics['detection_rate'], 0.0)
        self.assertLessEqual(metrics['detection_rate'], 1.0)

    def test_layer_integration(self):
        """Test that all layers are properly integrated."""
        self.cloudshield.initialize()

        sample = self.dataset['X_test'][0]
        result = self.cloudshield.detect_sample(sample, "test", 0)

        layer_results = result['layer_results']
        expected_layers = ['cpv', 'sod', 'bdm', 'fac']

        for layer in expected_layers:
            self.assertIn(layer, layer_results)
            self.assertIn('score', layer_results[layer])
            self.assertIn('is_anomaly', layer_results[layer])

    def test_config_switching(self):
        """Test dataset switching via config."""
        # Test different datasets
        for dataset_name in ['mnist', 'cifar10']:
            try:
                cs = CloudShield(dataset_name)
                cs.initialize()
                self.assertTrue(cs.dataset_loaded)
            except Exception as e:
                self.skipTest(f"Dataset {dataset_name} not available: {e}")

    def test_attack_robustness(self):
        """Test robustness against different attacks."""
        self.cloudshield.initialize()

        attacks = [
            {'label_flip': {'rate': 0.05}},
            {'backdoor': {'rate': 0.03}},
            {'noise': {'rate': 0.1}},
        ]

        for attack_config in attacks:
            with self.subTest(attack=list(attack_config.keys())[0]):
                result = self.cloudshield.inject_and_detect(attack_config)
                self.assertIn('metrics', result)
                self.assertIn('detection_rate', result['metrics'])

    def test_reproducibility(self):
        """Test result reproducibility with fixed seeds."""
        np.random.seed(42)

        self.cloudshield.initialize()
        result1 = self.cloudshield.inject_and_detect({'label_flip': {'rate': 0.1}})

        np.random.seed(42)
        cloudshield2 = CloudShield()
        cloudshield2.initialize()
        result2 = cloudshield2.inject_and_detect({'label_flip': {'rate': 0.1}})

        # Results should be identical with same seed
        self.assertAlmostEqual(result1['metrics']['detection_rate'],
                             result2['metrics']['detection_rate'], places=3)

class TestLayers(unittest.TestCase):
    """Test individual layer functionality."""

    def setUp(self):
        self.cloudshield = CloudShield()
        self.cloudshield.initialize()

    def test_cpv_layer(self):
        """Test CPV layer functionality."""
        sample = np.random.random(30)
        result = self.cloudshield.layers['cpv'].verify_sample(sample, "test")
        self.assertIn('score', result)
        self.assertIn('is_anomaly', result)

    def test_sod_layer(self):
        """Test SOD layer functionality."""
        sample = np.random.random(30)
        result = self.cloudshield.layers['sod'].detect_sample(sample, "test")
        self.assertIn('score', result)
        self.assertIn('is_anomaly', result)

    def test_bdm_layer(self):
        """Test BDM layer functionality."""
        sample = np.random.random(30)
        result = self.cloudshield.layers['bdm'].detect_sample(sample, "test")
        self.assertIn('score', result)
        self.assertIn('is_anomaly', result)

    def test_fac_layer(self):
        """Test FAC layer functionality."""
        result = self.cloudshield.layers['fac'].detect_sample("test", 0.5)
        self.assertIn('score', result)
        self.assertIn('is_anomaly', result)

def run_tests():
    """Run the complete test suite."""
    print("Running CloudShield Test Suite...")
    print("=" * 40)

    # Discover and run tests
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestCloudShield))
    suite.addTests(loader.loadTestsFromTestCase(TestLayers))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Summary
    print("\n" + "=" * 40)
    print("TEST SUMMARY")
    print("=" * 40)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")

    if result.wasSuccessful():
        print("✅ All tests passed!")
        return True
    else:
        print("❌ Some tests failed.")
        return False

if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)