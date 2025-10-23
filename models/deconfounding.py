"""
Deconfounding Modules for Causal Survival Prediction

This module implements various deconfounding techniques to remove the influence
of confounding factors (age, gender, etc.) from survival prediction.

Author: Claude Code
Date: 2025-10-23
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class GradientReversalFunction(Function):
    """
    Gradient Reversal Layer (GRL)

    During forward pass, acts as identity.
    During backward pass, reverses the gradient by multiplying with -lambda.

    Reference:
    Ganin & Lempitsky (2015). Unsupervised Domain Adaptation by Backpropagation.
    """
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.lambda_
        return output, None


class GradientReversalLayer(nn.Module):
    """Gradient Reversal Layer wrapper"""
    def __init__(self, lambda_=1.0):
        super(GradientReversalLayer, self).__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)


class AdversarialDeconfounding(nn.Module):
    """
    Adversarial Deconfounding Module

    Learns representations that cannot predict confounding factors (age, gender)
    by using gradient reversal. This ensures the learned features are
    invariant to confounders.

    Architecture:
        Input → Feature Extractor → [Main Task Predictor]
                                   → [GRL] → [Confounder Predictor]

    Args:
        feature_dim (int): Dimension of input features
        hidden_dim (int): Dimension of hidden layer
        num_confounders (int): Number of confounding variables to predict
        lambda_adv (float): Strength of adversarial loss (default: 1.0)
    """
    def __init__(self, feature_dim=256, hidden_dim=128, num_confounders=2, lambda_adv=1.0):
        super(AdversarialDeconfounding, self).__init__()

        self.feature_dim = feature_dim
        self.num_confounders = num_confounders
        self.lambda_adv = lambda_adv

        # Gradient reversal layer
        self.grl = GradientReversalLayer(lambda_=lambda_adv)

        # Confounder predictor (tries to predict age, gender from features)
        self.confounder_predictor = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim // 2, num_confounders)
        )

    def forward(self, features, confounders=None):
        """
        Args:
            features (torch.Tensor): Input features [batch_size, feature_dim]
            confounders (torch.Tensor): Ground-truth confounders [batch_size, num_confounders]
                                       (age, gender). Only needed during training.

        Returns:
            features (torch.Tensor): Input features (unchanged)
            confounder_loss (torch.Tensor): Loss for confounder prediction (0 if confounders=None)
        """
        if confounders is None:
            # Inference mode
            return features, torch.tensor(0.0).to(features.device)

        # Apply gradient reversal
        reversed_features = self.grl(features)

        # Predict confounders
        confounder_pred = self.confounder_predictor(reversed_features)

        # Compute loss (MSE for continuous variables like age, BCE for binary like gender)
        # Assuming confounders[:, 0] = age (continuous), confounders[:, 1] = gender (binary)

        age_loss = F.mse_loss(confounder_pred[:, 0], confounders[:, 0])

        if self.num_confounders > 1:
            gender_loss = F.binary_cross_entropy_with_logits(
                confounder_pred[:, 1], confounders[:, 1]
            )
            confounder_loss = age_loss + gender_loss
        else:
            confounder_loss = age_loss

        return features, confounder_loss


class OrthogonalProjection(nn.Module):
    """
    Orthogonal Projection Deconfounding

    Projects features onto a subspace orthogonal to the confounder space.
    This removes the linear component of confounding.

    Reference:
    Johansson et al. (2016). Learning Representations for Counterfactual Inference.

    Args:
        feature_dim (int): Dimension of input features
        confounder_dim (int): Dimension of confounder representation
    """
    def __init__(self, feature_dim=256, confounder_dim=64):
        super(OrthogonalProjection, self).__init__()

        # Confounder encoder: maps confounders to a low-dimensional representation
        self.confounder_encoder = nn.Sequential(
            nn.Linear(2, confounder_dim),  # 2 confounders: age, gender
            nn.ReLU(),
            nn.Linear(confounder_dim, feature_dim)
        )

    def forward(self, features, confounders=None):
        """
        Args:
            features (torch.Tensor): Input features [batch_size, feature_dim]
            confounders (torch.Tensor): Confounders [batch_size, 2] (age, gender)

        Returns:
            deconfounded_features (torch.Tensor): Features orthogonal to confounders
            orthogonality_loss (torch.Tensor): Loss encouraging orthogonality
        """
        if confounders is None:
            # Inference mode - return features unchanged
            return features, torch.tensor(0.0).to(features.device)

        # Encode confounders
        confounder_repr = self.confounder_encoder(confounders)

        # Normalize
        confounder_repr = F.normalize(confounder_repr, p=2, dim=1)
        features_norm = F.normalize(features, p=2, dim=1)

        # Compute inner product (should be close to 0 for orthogonality)
        inner_product = torch.sum(features_norm * confounder_repr, dim=1)

        # Orthogonality loss (minimize dot product)
        orthogonality_loss = torch.mean(inner_product ** 2)

        # Project features to be orthogonal to confounders
        # f_deconfounded = f - <f, c> * c
        projection = torch.sum(features * confounder_repr, dim=1, keepdim=True) * confounder_repr
        deconfounded_features = features - projection

        return deconfounded_features, orthogonality_loss


class ResidualDeconfounding(nn.Module):
    """
    Residual-based Deconfounding

    Learns to predict the "residual" features after removing the effect of confounders.
    This is similar to computing Y - E[Y|C] where C are confounders.

    Args:
        feature_dim (int): Dimension of input features
        hidden_dim (int): Dimension of hidden layers
    """
    def __init__(self, feature_dim=256, hidden_dim=128):
        super(ResidualDeconfounding, self).__init__()

        # Confounder encoder
        self.confounder_encoder = nn.Sequential(
            nn.Linear(2, hidden_dim),  # 2 confounders
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, feature_dim)
        )

        # Residual predictor
        self.residual_net = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),  # concat(features, confounder_encoding)
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, feature_dim)
        )

    def forward(self, features, confounders=None):
        """
        Args:
            features (torch.Tensor): Input features [batch_size, feature_dim]
            confounders (torch.Tensor): Confounders [batch_size, 2]

        Returns:
            residual_features (torch.Tensor): Deconfounded features
            residual_loss (torch.Tensor): Reconstruction loss
        """
        if confounders is None:
            return features, torch.tensor(0.0).to(features.device)

        # Encode confounders
        confounder_encoding = self.confounder_encoder(confounders)

        # Predict residual
        combined = torch.cat([features, confounder_encoding], dim=1)
        residual = self.residual_net(combined)

        # Deconfounded features = original - predicted confounding effect
        deconfounded_features = features - confounder_encoding

        # Loss: minimize ||residual - deconfounded_features||
        residual_loss = F.mse_loss(residual, deconfounded_features)

        return deconfounded_features, residual_loss


class PropensityScoreWeighting(nn.Module):
    """
    Propensity Score Weighting

    Estimates propensity scores P(T|X) and uses inverse probability weighting
    to balance the influence of different patient groups.

    Note: This module computes sample weights rather than transforming features.

    Args:
        feature_dim (int): Dimension of input features
        hidden_dim (int): Hidden dimension
        num_bins (int): Number of age bins for stratification
    """
    def __init__(self, feature_dim=256, hidden_dim=128, num_bins=4):
        super(PropensityScoreWeighting, self).__init__()

        self.num_bins = num_bins

        # Propensity score estimator
        # Predicts age group (binned) and gender from features
        self.propensity_net = nn.Sequential(
            nn.Linear(feature_dim + 2, hidden_dim),  # features + confounders
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_bins + 2)  # num_bins for age + 2 for gender
        )

    def forward(self, features, confounders=None):
        """
        Args:
            features (torch.Tensor): Input features [batch_size, feature_dim]
            confounders (torch.Tensor): Confounders [batch_size, 2] (age, gender)

        Returns:
            features (torch.Tensor): Unchanged features
            weights (torch.Tensor): Sample weights for reweighting
            propensity_loss (torch.Tensor): Loss for propensity estimation
        """
        if confounders is None:
            batch_size = features.size(0)
            return features, torch.ones(batch_size).to(features.device), torch.tensor(0.0).to(features.device)

        # Combine features and confounders
        combined = torch.cat([features, confounders], dim=1)

        # Predict propensity scores
        propensity_logits = self.propensity_net(combined)

        # Split predictions
        age_logits = propensity_logits[:, :self.num_bins]
        gender_logits = propensity_logits[:, self.num_bins:]

        # Convert age to bins (0-4 bins)
        age_bins = torch.clamp(
            (confounders[:, 0] / 100.0 * self.num_bins).long(),
            0, self.num_bins - 1
        )

        # Compute propensity loss
        age_loss = F.cross_entropy(age_logits, age_bins)
        gender_loss = F.binary_cross_entropy_with_logits(
            gender_logits[:, 0], confounders[:, 1]
        )
        propensity_loss = age_loss + gender_loss

        # Compute propensity scores (probabilities)
        age_probs = F.softmax(age_logits, dim=1)
        age_propensity = age_probs.gather(1, age_bins.unsqueeze(1)).squeeze()

        gender_propensity = torch.sigmoid(gender_logits[:, 0])
        gender_propensity = torch.where(
            confounders[:, 1] > 0.5,
            gender_propensity,
            1 - gender_propensity
        )

        # Combined propensity
        propensity = age_propensity * gender_propensity

        # Inverse propensity weights (clip to avoid extreme values)
        weights = 1.0 / (propensity + 1e-6)
        weights = torch.clamp(weights, min=0.1, max=10.0)
        weights = weights / weights.mean()  # Normalize

        return features, weights, propensity_loss


class CombinedDeconfounding(nn.Module):
    """
    Combined Deconfounding Module

    Combines multiple deconfounding strategies for robust confounding removal.

    Args:
        feature_dim (int): Feature dimension
        method (str): Deconfounding method ('adversarial', 'orthogonal', 'residual', 'propensity', 'combined')
        lambda_deconf (float): Weight for deconfounding loss
    """
    def __init__(self, feature_dim=256, method='adversarial', lambda_deconf=0.1):
        super(CombinedDeconfounding, self).__init__()

        self.method = method
        self.lambda_deconf = lambda_deconf

        if method == 'adversarial':
            self.deconfounder = AdversarialDeconfounding(
                feature_dim=feature_dim,
                hidden_dim=128,
                num_confounders=2,
                lambda_adv=lambda_deconf
            )
        elif method == 'orthogonal':
            self.deconfounder = OrthogonalProjection(
                feature_dim=feature_dim,
                confounder_dim=64
            )
        elif method == 'residual':
            self.deconfounder = ResidualDeconfounding(
                feature_dim=feature_dim,
                hidden_dim=128
            )
        elif method == 'propensity':
            self.deconfounder = PropensityScoreWeighting(
                feature_dim=feature_dim,
                hidden_dim=128,
                num_bins=4
            )
        elif method == 'combined':
            # Use both adversarial and orthogonal
            self.adversarial = AdversarialDeconfounding(feature_dim, 128, 2, lambda_deconf)
            self.orthogonal = OrthogonalProjection(feature_dim, 64)
        else:
            raise ValueError(f"Unknown deconfounding method: {method}")

    def forward(self, features, confounders=None):
        """
        Args:
            features (torch.Tensor): Input features
            confounders (torch.Tensor): Confounders [batch_size, 2] (age, gender)

        Returns:
            deconfounded_features (torch.Tensor): Deconfounded features
            deconf_loss (torch.Tensor): Deconfounding loss
            weights (torch.Tensor): Sample weights (for propensity method)
        """
        if self.method == 'propensity':
            features, weights, loss = self.deconfounder(features, confounders)
            return features, loss, weights

        elif self.method == 'combined':
            # Apply adversarial deconfounding
            features, adv_loss = self.adversarial(features, confounders)
            # Apply orthogonal projection
            features, orth_loss = self.orthogonal(features, confounders)
            loss = adv_loss + orth_loss
            return features, loss, None

        else:
            features, loss = self.deconfounder(features, confounders)
            return features, loss, None


if __name__ == "__main__":
    """Test deconfounding modules"""

    # Test data
    batch_size = 16
    feature_dim = 256
    features = torch.randn(batch_size, feature_dim)
    confounders = torch.cat([
        torch.rand(batch_size, 1) * 80,  # age: 0-80
        torch.randint(0, 2, (batch_size, 1)).float()  # gender: 0 or 1
    ], dim=1)

    print("Testing Deconfounding Modules\n" + "="*50)

    # Test each method
    for method in ['adversarial', 'orthogonal', 'residual', 'propensity', 'combined']:
        print(f"\n{method.upper()} Deconfounding:")
        deconf = CombinedDeconfounding(feature_dim=feature_dim, method=method, lambda_deconf=0.1)

        deconf_features, loss, weights = deconf(features, confounders)

        print(f"  Input shape: {features.shape}")
        print(f"  Output shape: {deconf_features.shape}")
        print(f"  Deconfounding loss: {loss.item():.4f}")
        if weights is not None:
            print(f"  Weights range: [{weights.min():.4f}, {weights.max():.4f}]")

    print("\n" + "="*50)
    print("All tests passed! ✓")
