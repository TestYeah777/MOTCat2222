"""
Deconfounded Training Loop for Causal Survival Prediction

Trainer with deconfounding support. Handles confounder extraction,
deconfounding loss computation, and sample weighting.

Author: Claude Code
Date: 2025-10-23
"""

import numpy as np
import torch
import os
from sksurv.metrics import concordance_index_censored


def train_loop_deconf_survival(epoch, model, loader, optimizer, n_classes,
                                writer=None, loss_fn=None, reg_fn=None,
                                lambda_reg=0., lambda_deconf=0.1, gc=16, args=None):
    """
    Training loop with deconfounding

    Args:
        epoch (int): Current epoch
        model: Deconfounded MOTCat model
        loader: Data loader
        optimizer: Optimizer
        n_classes (int): Number of risk classes
        writer: TensorBoard writer
        loss_fn: Survival loss function
        reg_fn: Regularization function
        lambda_reg (float): Regularization weight
        lambda_deconf (float): Deconfounding loss weight
        gc (int): Gradient accumulation steps
        args: Arguments object

    Returns:
        Training metrics
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()

    train_loss_surv = 0.
    train_loss_deconf = 0.
    train_loss_total = 0.

    all_risk_scores = np.zeros((len(loader)))
    all_censorships = np.zeros((len(loader)))
    all_event_times = np.zeros((len(loader)))

    print('\n')

    for batch_idx, batch_data in enumerate(loader):
        # Unpack data
        data_WSI = batch_data[0].to(device)
        data_omics = [batch_data[i].type(torch.FloatTensor).to(device) for i in range(1, 7)]
        label = batch_data[7].type(torch.LongTensor).to(device)
        event_time = batch_data[8]
        c = batch_data[9].type(torch.FloatTensor).to(device)

        # Extract confounders if available
        if len(batch_data) > 10:
            # Confounders: [age, gender]
            age = batch_data[10].type(torch.FloatTensor).to(device)
            gender = batch_data[11].type(torch.FloatTensor).to(device)
            confounders = torch.stack([age, gender], dim=1)
        else:
            confounders = None

        # Forward pass
        kwargs = {
            'x_path': data_WSI,
            'confounders': confounders
        }
        for i, data_omic in enumerate(data_omics):
            kwargs[f'x_omic{i+1}'] = data_omic

        hazards, S, Y_hat, A, deconf_info = model(**kwargs)

        # Compute survival loss
        loss_surv = loss_fn(hazards=hazards, S=S, Y=label, c=c)

        # Compute deconfounding loss
        deconf_losses = deconf_info['losses']
        loss_deconf = sum(deconf_losses.values()) if deconf_losses else torch.tensor(0.0).to(device)

        # Regularization loss
        if reg_fn is None:
            loss_reg = 0
        else:
            loss_reg = reg_fn(model) * lambda_reg

        # Total loss
        loss = loss_surv + lambda_deconf * loss_deconf + loss_reg

        # Get sample weights for weighted training (if using propensity method)
        sample_weights = deconf_info.get('weights', None)
        if sample_weights is not None:
            loss = loss * sample_weights.mean()  # Apply weights

        # Compute risk scores
        risk = -torch.sum(S, dim=1).detach().cpu().numpy()
        all_risk_scores[batch_idx] = risk
        all_censorships[batch_idx] = c.item()
        all_event_times[batch_idx] = event_time

        # Accumulate losses
        train_loss_surv += loss_surv.item()
        train_loss_deconf += loss_deconf.item() if isinstance(loss_deconf, torch.Tensor) else loss_deconf
        train_loss_total += loss.item()

        # Logging
        if (batch_idx + 1) % 100 == 0:
            deconf_str = ", ".join([f"{k}: {v.item():.4f}" for k, v in deconf_losses.items()])
            train_batch_str = (
                f'batch {batch_idx}, loss_surv: {loss_surv.item():.4f}, '
                f'loss_deconf: {loss_deconf.item() if isinstance(loss_deconf, torch.Tensor) else loss_deconf:.4f} '
                f'({deconf_str}), '
                f'label: {label.item()}, event_time: {float(event_time):.4f}, risk: {float(risk):.4f}'
            )
            with open(os.path.join(args.writer_dir, 'log.txt'), 'a') as f:
                f.write(train_batch_str + '\n')
            print(train_batch_str)

        # Backward pass with gradient accumulation
        loss = loss / gc
        loss.backward()

        if (batch_idx + 1) % gc == 0:
            optimizer.step()
            optimizer.zero_grad()

    # Calculate epoch metrics
    train_loss_surv /= len(loader)
    train_loss_deconf /= len(loader)
    train_loss_total /= len(loader)

    c_index_train = concordance_index_censored(
        (1 - all_censorships).astype(bool),
        all_event_times,
        all_risk_scores,
        tied_tol=1e-08
    )[0]

    train_epoch_str = (
        f'Epoch: {epoch}, '
        f'train_loss_surv: {train_loss_surv:.4f}, '
        f'train_loss_deconf: {train_loss_deconf:.4f}, '
        f'train_loss_total: {train_loss_total:.4f}, '
        f'train_c_index: {c_index_train:.4f}'
    )
    print(train_epoch_str)

    with open(os.path.join(args.writer_dir, 'log.txt'), 'a') as f:
        f.write(train_epoch_str + '\n')

    if writer:
        writer.add_scalar('train/loss_surv', train_loss_surv, epoch)
        writer.add_scalar('train/loss_deconf', train_loss_deconf, epoch)
        writer.add_scalar('train/loss_total', train_loss_total, epoch)
        writer.add_scalar('train/c_index', c_index_train, epoch)

    return {
        'loss_surv': train_loss_surv,
        'loss_deconf': train_loss_deconf,
        'loss_total': train_loss_total,
        'c_index': c_index_train
    }


def validate_deconf_survival(cur, epoch, model, loader, n_classes,
                             early_stopping=None, monitor_cindex=None,
                             writer=None, loss_fn=None, reg_fn=None,
                             lambda_reg=0., lambda_deconf=0.1,
                             results_dir=None, args=None):
    """
    Validation loop with deconfounding

    Args:
        cur (int): Current fold
        epoch (int): Current epoch
        model: Deconfounded MOTCat model
        loader: Validation data loader
        n_classes (int): Number of risk classes
        early_stopping: Early stopping object
        monitor_cindex: C-index monitor object
        writer: TensorBoard writer
        loss_fn: Survival loss function
        reg_fn: Regularization function
        lambda_reg (float): Regularization weight
        lambda_deconf (float): Deconfounding loss weight
        results_dir (str): Results directory
        args: Arguments object

    Returns:
        patient_results (dict): Per-patient results
        c_index (float): Validation C-index
        early_stop (bool): Whether to stop early
    """
    model.eval()

    val_loss_surv = 0.
    val_loss_deconf = 0.
    val_loss_total = 0.

    all_risk_scores = np.zeros((len(loader)))
    all_censorships = np.zeros((len(loader)))
    all_event_times = np.zeros((len(loader)))

    slide_ids = loader.dataset.slide_data['slide_id']
    patient_results = {}

    for batch_idx, batch_data in enumerate(loader):
        # Unpack data
        data_WSI = batch_data[0].cuda()
        data_omics = [batch_data[i].type(torch.FloatTensor).cuda() for i in range(1, 7)]
        label = batch_data[7].type(torch.LongTensor).cuda()
        event_time = batch_data[8]
        c = batch_data[9].type(torch.FloatTensor).cuda()

        # Extract confounders if available
        if len(batch_data) > 10:
            age = batch_data[10].type(torch.FloatTensor).cuda()
            gender = batch_data[11].type(torch.FloatTensor).cuda()
            confounders = torch.stack([age, gender], dim=1)
        else:
            confounders = None

        slide_id = slide_ids.iloc[batch_idx]

        # Forward pass
        with torch.no_grad():
            kwargs = {
                'x_path': data_WSI,
                'confounders': confounders
            }
            for i, data_omic in enumerate(data_omics):
                kwargs[f'x_omic{i+1}'] = data_omic

            hazards, S, Y_hat, A, deconf_info = model(**kwargs)

        # Compute losses
        loss_surv = loss_fn(hazards=hazards, S=S, Y=label, c=c, alpha=0)

        deconf_losses = deconf_info['losses']
        loss_deconf = sum(deconf_losses.values()) if deconf_losses else torch.tensor(0.0).cuda()

        if reg_fn is None:
            loss_reg = 0
        else:
            loss_reg = reg_fn(model) * lambda_reg

        loss = loss_surv + lambda_deconf * loss_deconf + loss_reg

        # Compute risk scores
        risk = -torch.sum(S, dim=1).cpu().numpy()
        all_risk_scores[batch_idx] = risk
        all_censorships[batch_idx] = c.cpu().numpy()
        all_event_times[batch_idx] = event_time

        patient_results.update({
            slide_id: {
                'slide_id': np.array(slide_id),
                'risk': risk,
                'disc_label': label.item(),
                'survival': event_time.item(),
                'censorship': c.item()
            }
        })

        val_loss_surv += loss_surv.item()
        val_loss_deconf += loss_deconf.item() if isinstance(loss_deconf, torch.Tensor) else loss_deconf
        val_loss_total += loss.item()

    # Calculate validation metrics
    val_loss_surv /= len(loader)
    val_loss_deconf /= len(loader)
    val_loss_total /= len(loader)

    c_index = concordance_index_censored(
        (1 - all_censorships).astype(bool),
        all_event_times,
        all_risk_scores,
        tied_tol=1e-08
    )[0]

    val_epoch_str = (
        f"val_loss_surv: {val_loss_surv:.4f}, "
        f"val_loss_deconf: {val_loss_deconf:.4f}, "
        f"val_c_index: {c_index:.4f}"
    )
    print(val_epoch_str)

    with open(os.path.join(args.writer_dir, 'log.txt'), 'a') as f:
        f.write(val_epoch_str + '\n')

    if writer:
        writer.add_scalar('val/loss_surv', val_loss_surv, epoch)
        writer.add_scalar('val/loss_deconf', val_loss_deconf, epoch)
        writer.add_scalar('val/loss_total', val_loss_total, epoch)
        writer.add_scalar('val/c_index', c_index, epoch)

    if early_stopping:
        assert results_dir
        early_stopping(
            epoch, val_loss_surv, model,
            ckpt_name=os.path.join(results_dir, f"s_{cur}_minloss_checkpoint.pt")
        )

        if early_stopping.early_stop:
            print("Early stopping")
            return patient_results, c_index, True

    return patient_results, c_index, False
