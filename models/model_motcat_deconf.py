"""
Deconfounded MOTCat Model for Causal Survival Prediction

Extends the original MOTCat model with deconfounding capabilities to remove
the influence of confounding factors (age, gender, etc.).

Author: Claude Code
Date: 2025-10-23
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.model_motcat import OT_Attn_assem
from models.model_utils import SNN_Block, Attn_Net_Gated, BilinearFusion
from models.deconfounding import CombinedDeconfounding


class MOTCAT_Deconf_Surv(nn.Module):
    """
    Deconfounded MOTCat for Survival Prediction

    Integrates deconfounding modules at multiple stages to learn
    confounder-invariant representations.

    Args:
        fusion (str): Fusion strategy ('concat' or 'bilinear')
        omic_sizes (list): Sizes of 6 genomic signatures
        n_classes (int): Number of survival risk bins
        model_size_wsi (str): WSI network size ('small' or 'big')
        model_size_omic (str): Omic network size ('small' or 'big')
        dropout (float): Dropout rate
        ot_reg (float): OT regularization
        ot_tau (float): OT tau parameter
        ot_impl (str): OT implementation
        deconf_method (str): Deconfounding method
        lambda_deconf (float): Deconfounding loss weight
        deconf_stage (str): Where to apply deconfounding ('early', 'late', 'both')
    """
    def __init__(self,
                 fusion='concat',
                 omic_sizes=[100, 200, 300, 400, 500, 600],
                 n_classes=4,
                 model_size_wsi='small',
                 model_size_omic='small',
                 dropout=0.25,
                 ot_reg=0.1,
                 ot_tau=0.5,
                 ot_impl="pot-uot-l2",
                 deconf_method='adversarial',
                 lambda_deconf=0.1,
                 deconf_stage='both'):

        super(MOTCAT_Deconf_Surv, self).__init__()

        self.fusion = fusion
        self.omic_sizes = omic_sizes
        self.n_classes = n_classes
        self.deconf_method = deconf_method
        self.lambda_deconf = lambda_deconf
        self.deconf_stage = deconf_stage

        self.size_dict_WSI = {"small": [1024, 256, 256], "big": [1024, 512, 384]}
        self.size_dict_omic = {'small': [256, 256], 'big': [1024, 1024, 1024, 256]}

        ### FC Layer over WSI bag
        size = self.size_dict_WSI[model_size_wsi]
        fc = [nn.Linear(size[0], size[1]), nn.ReLU()]
        fc.append(nn.Dropout(0.25))
        self.wsi_net = nn.Sequential(*fc)

        ### Constructing Genomic SNN
        hidden = self.size_dict_omic[model_size_omic]
        sig_networks = []
        for input_dim in omic_sizes:
            fc_omic = [SNN_Block(dim1=input_dim, dim2=hidden[0])]
            for i, _ in enumerate(hidden[1:]):
                fc_omic.append(SNN_Block(dim1=hidden[i], dim2=hidden[i+1], dropout=0.25))
            sig_networks.append(nn.Sequential(*fc_omic))
        self.sig_networks = nn.ModuleList(sig_networks)

        ### Deconfounding modules
        # Early deconfounding (applied to modality-specific features)
        if deconf_stage in ['early', 'both']:
            self.path_deconfounder = CombinedDeconfounding(
                feature_dim=size[1],
                method=deconf_method,
                lambda_deconf=lambda_deconf
            )
            self.omic_deconfounder = CombinedDeconfounding(
                feature_dim=256,
                method=deconf_method,
                lambda_deconf=lambda_deconf
            )
        else:
            self.path_deconfounder = None
            self.omic_deconfounder = None

        # Late deconfounding (applied to fused features)
        if deconf_stage in ['late', 'both']:
            self.late_deconfounder = CombinedDeconfounding(
                feature_dim=size[2],
                method=deconf_method,
                lambda_deconf=lambda_deconf
            )
        else:
            self.late_deconfounder = None

        ### OT-based Co-attention
        self.coattn = OT_Attn_assem(impl=ot_impl, ot_reg=ot_reg, ot_tau=ot_tau)

        ### Path Transformer + Attention Head
        path_encoder_layer = nn.TransformerEncoderLayer(
            d_model=256, nhead=8, dim_feedforward=512,
            dropout=dropout, activation='relu'
        )
        self.path_transformer = nn.TransformerEncoder(path_encoder_layer, num_layers=2)
        self.path_attention_head = Attn_Net_Gated(L=size[2], D=size[2], dropout=dropout, n_classes=1)
        self.path_rho = nn.Sequential(*[nn.Linear(size[2], size[2]), nn.ReLU(), nn.Dropout(dropout)])

        ### Omic Transformer + Attention Head
        omic_encoder_layer = nn.TransformerEncoderLayer(
            d_model=256, nhead=8, dim_feedforward=512,
            dropout=dropout, activation='relu'
        )
        self.omic_transformer = nn.TransformerEncoder(omic_encoder_layer, num_layers=2)
        self.omic_attention_head = Attn_Net_Gated(L=size[2], D=size[2], dropout=dropout, n_classes=1)
        self.omic_rho = nn.Sequential(*[nn.Linear(size[2], size[2]), nn.ReLU(), nn.Dropout(dropout)])

        ### Fusion Layer
        if self.fusion == 'concat':
            self.mm = nn.Sequential(*[
                nn.Linear(256*2, size[2]), nn.ReLU(),
                nn.Linear(size[2], size[2]), nn.ReLU()
            ])
        elif self.fusion == 'bilinear':
            self.mm = BilinearFusion(dim1=256, dim2=256, scale_dim1=8, scale_dim2=8, mmhid=256)
        else:
            self.mm = None

        ### Classifier
        self.classifier = nn.Linear(size[2], n_classes)

    def forward(self, **kwargs):
        """
        Forward pass with deconfounding

        Args:
            x_path: WSI features
            x_omic1-6: Genomic signatures
            confounders: [batch_size, 2] tensor with (age, gender)

        Returns:
            hazards: Hazard predictions
            S: Survival probabilities
            Y_hat: Risk group predictions
            attention_scores: Attention weights
            deconf_info: Dictionary with deconfounding losses and weights
        """
        x_path = kwargs['x_path']
        x_omic = [kwargs['x_omic%d' % i] for i in range(1, 7)]
        confounders = kwargs.get('confounders', None)  # [batch_size, 2]: age, gender

        # Initialize deconfounding info
        deconf_losses = {}
        sample_weights = None

        ### Path embeddings
        h_path_bag = self.wsi_net(x_path).unsqueeze(1)

        # Early deconfounding on path features
        if self.path_deconfounder is not None and confounders is not None:
            h_path_squeezed = h_path_bag.squeeze(1)
            h_path_deconf, deconf_loss_path, weights_path = self.path_deconfounder(
                h_path_squeezed, confounders
            )
            h_path_bag = h_path_deconf.unsqueeze(1)
            deconf_losses['path_early'] = deconf_loss_path
            if weights_path is not None:
                sample_weights = weights_path

        ### Omic embeddings
        h_omic = [self.sig_networks[idx].forward(sig_feat) for idx, sig_feat in enumerate(x_omic)]
        h_omic_bag = torch.stack(h_omic).unsqueeze(1)

        # Early deconfounding on omic features
        if self.omic_deconfounder is not None and confounders is not None:
            h_omic_squeezed = h_omic_bag.squeeze(1)
            batch_size = h_omic_squeezed.size(0)

            # Apply deconfounding to each omic signature
            deconf_loss_omic_total = 0
            h_omic_deconf_list = []
            for i in range(h_omic_squeezed.size(0)):
                h_omic_single = h_omic_squeezed[i:i+1]  # [1, 256]
                h_omic_single_deconf, deconf_loss_omic, weights_omic = self.omic_deconfounder(
                    h_omic_single, confounders
                )
                h_omic_deconf_list.append(h_omic_single_deconf)
                deconf_loss_omic_total += deconf_loss_omic

                if weights_omic is not None and sample_weights is None:
                    sample_weights = weights_omic

            h_omic_bag = torch.cat(h_omic_deconf_list, dim=0).unsqueeze(1)
            deconf_losses['omic_early'] = deconf_loss_omic_total / h_omic_squeezed.size(0)

        ### Co-attention
        A_coattn, _ = self.coattn(h_path_bag, h_omic_bag)
        h_path_coattn = torch.mm(A_coattn.squeeze(), h_path_bag.squeeze()).unsqueeze(1)

        ### Path Transformer
        h_path_trans = self.path_transformer(h_path_coattn)
        A_path, h_path = self.path_attention_head(h_path_trans.squeeze(1))
        A_path = torch.transpose(A_path, 1, 0)
        h_path = torch.mm(F.softmax(A_path, dim=1), h_path)
        h_path = self.path_rho(h_path).squeeze()

        ### Omic Transformer
        h_omic_trans = self.omic_transformer(h_omic_bag)
        A_omic, h_omic = self.omic_attention_head(h_omic_trans.squeeze(1))
        A_omic = torch.transpose(A_omic, 1, 0)
        h_omic = torch.mm(F.softmax(A_omic, dim=1), h_omic)
        h_omic = self.omic_rho(h_omic).squeeze()

        ### Fusion
        if self.fusion == 'bilinear':
            h = self.mm(h_path.unsqueeze(dim=0), h_omic.unsqueeze(dim=0)).squeeze()
        elif self.fusion == 'concat':
            h = self.mm(torch.cat([h_path, h_omic], axis=0))

        # Late deconfounding on fused features
        if self.late_deconfounder is not None and confounders is not None:
            h_deconf, deconf_loss_late, weights_late = self.late_deconfounder(
                h.unsqueeze(0), confounders
            )
            h = h_deconf.squeeze(0)
            deconf_losses['late'] = deconf_loss_late
            if weights_late is not None and sample_weights is None:
                sample_weights = weights_late

        ### Survival Layer
        logits = self.classifier(h).unsqueeze(0)
        Y_hat = torch.topk(logits, 1, dim=1)[1]
        hazards = torch.sigmoid(logits)
        S = torch.cumprod(1 - hazards, dim=1)

        attention_scores = {'coattn': A_coattn, 'path': A_path, 'omic': A_omic}
        deconf_info = {
            'losses': deconf_losses,
            'weights': sample_weights
        }

        return hazards, S, Y_hat, attention_scores, deconf_info


if __name__ == "__main__":
    """Test deconfounded MOTCat model"""

    print("Testing Deconfounded MOTCat Model\n" + "="*60)

    # Model configuration
    omic_sizes = [100, 200, 300, 400, 500, 600]
    n_classes = 4

    for method in ['adversarial', 'orthogonal', 'residual']:
        print(f"\nTesting with {method.upper()} deconfounding:")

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

        # Test data
        batch_size = 1
        x_path = torch.randn(100, 1024)  # 100 patches
        x_omics = [torch.randn(1, size) for size in omic_sizes]
        confounders = torch.tensor([[65.0, 1.0]])  # age=65, gender=female

        # Forward pass
        kwargs = {
            'x_path': x_path,
            'confounders': confounders
        }
        for i, x_omic in enumerate(x_omics):
            kwargs[f'x_omic{i+1}'] = x_omic

        hazards, S, Y_hat, attn, deconf_info = model(**kwargs)

        print(f"  Hazards shape: {hazards.shape}")
        print(f"  Survival shape: {S.shape}")
        print(f"  Prediction: Risk group {Y_hat.item()}")
        print(f"  Deconfounding losses: {deconf_info['losses']}")

    print("\n" + "="*60)
    print("All tests passed! ✓")
