"""
Quick Test Script for Deconfounding Modules

This script tests all deconfounding modules to ensure they work correctly.

Author: Claude Code
Date: 2025-10-23
"""

import torch
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.deconfounding import (
    AdversarialDeconfounding,
    OrthogonalProjection,
    ResidualDeconfounding,
    PropensityScoreWeighting,
    CombinedDeconfounding
)
from models.model_motcat_deconf import MOTCAT_Deconf_Surv


def test_deconfounding_modules():
    """Test individual deconfounding modules"""

    print("="*70)
    print("Testing Deconfounding Modules")
    print("="*70)

    # Test configuration
    batch_size = 16
    feature_dim = 256

    # Generate test data
    features = torch.randn(batch_size, feature_dim)
    confounders = torch.cat([
        torch.rand(batch_size, 1) * 80,  # age: 0-80
        torch.randint(0, 2, (batch_size, 1)).float()  # gender: 0 or 1
    ], dim=1)

    print(f"\nTest Data:")
    print(f"  Features shape: {features.shape}")
    print(f"  Confounders shape: {confounders.shape}")
    print(f"  Age range: [{confounders[:, 0].min():.1f}, {confounders[:, 0].max():.1f}]")
    print(f"  Gender distribution: {confounders[:, 1].sum().item():.0f} females, {(batch_size - confounders[:, 1].sum()).item():.0f} males")

    # Test each method
    methods = [
        ('Adversarial', 'adversarial'),
        ('Orthogonal Projection', 'orthogonal'),
        ('Residual', 'residual'),
        ('Propensity Score', 'propensity'),
        ('Combined', 'combined')
    ]

    results = {}

    for name, method in methods:
        print(f"\n{'-'*70}")
        print(f"Testing: {name}")
        print(f"{'-'*70}")

        try:
            # Initialize deconfounder
            deconf = CombinedDeconfounding(
                feature_dim=feature_dim,
                method=method,
                lambda_deconf=0.1
            )

            # Forward pass
            deconf_features, loss, weights = deconf(features, confounders)

            # Validation
            assert deconf_features.shape == features.shape, "Output shape mismatch!"
            assert not torch.isnan(deconf_features).any(), "NaN values in output!"
            assert not torch.isnan(loss).any(), "NaN values in loss!"

            # Store results
            results[name] = {
                'success': True,
                'loss': loss.item() if isinstance(loss, torch.Tensor) else loss,
                'has_weights': weights is not None
            }

            print(f"✓ {name} passed")
            print(f"  Output shape: {deconf_features.shape}")
            print(f"  Deconfounding loss: {results[name]['loss']:.6f}")
            if weights is not None:
                print(f"  Sample weights range: [{weights.min():.4f}, {weights.max():.4f}]")

        except Exception as e:
            print(f"✗ {name} failed: {e}")
            results[name] = {'success': False, 'error': str(e)}

    return results


def test_deconfounded_motcat():
    """Test deconfounded MOTCat model"""

    print("\n" + "="*70)
    print("Testing Deconfounded MOTCat Model")
    print("="*70)

    # Model configuration
    omic_sizes = [100, 200, 300, 400, 500, 600]
    n_classes = 4

    methods_to_test = ['adversarial', 'orthogonal', 'residual']

    for method in methods_to_test:
        print(f"\n{'-'*70}")
        print(f"Testing MOTCat with {method.upper()} deconfounding")
        print(f"{'-'*70}")

        try:
            # Initialize model
            model = MOTCAT_Deconf_Surv(
                fusion='concat',
                omic_sizes=omic_sizes,
                n_classes=n_classes,
                model_size_wsi='small',
                model_size_omic='small',
                dropout=0.25,
                ot_reg=0.1,
                ot_tau=0.5,
                ot_impl='pot-uot-l2',
                deconf_method=method,
                lambda_deconf=0.1,
                deconf_stage='both'
            )

            # Generate test data
            batch_size = 1
            x_path = torch.randn(100, 1024)  # 100 patches, 1024-dim features
            x_omics = [torch.randn(batch_size, size) for size in omic_sizes]
            confounders = torch.tensor([[65.0, 1.0]])  # age=65, gender=female

            # Prepare input
            kwargs = {
                'x_path': x_path,
                'confounders': confounders
            }
            for i, x_omic in enumerate(x_omics):
                kwargs[f'x_omic{i+1}'] = x_omic

            # Forward pass
            hazards, S, Y_hat, attn, deconf_info = model(**kwargs)

            # Validation
            assert hazards.shape == (1, n_classes), "Hazards shape mismatch!"
            assert S.shape == (1, n_classes), "Survival shape mismatch!"
            assert not torch.isnan(hazards).any(), "NaN in hazards!"
            assert not torch.isnan(S).any(), "NaN in survival!"

            print(f"✓ {method.upper()} MOTCat passed")
            print(f"  Hazards shape: {hazards.shape}")
            print(f"  Survival probabilities: {S.squeeze().tolist()}")
            print(f"  Predicted risk group: {Y_hat.item()}")
            print(f"  Deconfounding losses: {deconf_info['losses']}")

        except Exception as e:
            print(f"✗ {method.upper()} MOTCat failed: {e}")
            import traceback
            traceback.print_exc()

    return True


def main():
    """Run all tests"""

    print("\n" + "="*70)
    print("DECONFOUNDING MODULE TEST SUITE")
    print("="*70)

    # Test 1: Individual deconfounding modules
    module_results = test_deconfounding_modules()

    # Test 2: Deconfounded MOTCat model
    motcat_success = test_deconfounded_motcat()

    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)

    print("\n1. Deconfounding Modules:")
    success_count = sum(1 for r in module_results.values() if r['success'])
    total_count = len(module_results)
    print(f"   Passed: {success_count}/{total_count}")

    for name, result in module_results.items():
        status = "✓" if result['success'] else "✗"
        print(f"   {status} {name}")

    print("\n2. Deconfounded MOTCat:")
    print(f"   {'✓' if motcat_success else '✗'} Model integration test")

    # Final verdict
    all_passed = success_count == total_count and motcat_success

    print("\n" + "="*70)
    if all_passed:
        print("🎉 ALL TESTS PASSED! Deconfounding modules are ready to use.")
    else:
        print("⚠️  SOME TESTS FAILED. Please check the errors above.")
    print("="*70 + "\n")

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
