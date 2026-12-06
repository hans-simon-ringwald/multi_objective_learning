import os
import torch
import numpy as np
from tqdm import tqdm

from problems import mo_regression
from mo_optimizers import linear_scalarization, hv_maximization, hv_consistency, pareto_mtl, epo
from mo_optimizers.functions_evaluation import compute_hv_in_higher_dimensions as compute_hv


def validate_config(mo_optimizer_name, cfg):
    # conflict b/w mo_optimizer_name and mo_mode
    if mo_optimizer_name in ['pareto_mtl', 'epo'] and \
        cfg["mo_mode"] == "per_sample":
        raise ValueError(f"invalid combination in config. \
            mo_mode = 'per_sample' does not make sense for \
            mo_optimizer_name = {mo_optimizer_name}")
    elif mo_optimizer_name == 'linear_scalarization' and \
        cfg["mo_mode"] == "per_sample":
        raise NotImplementedError(f"invalid combination in config. \
            mo_mode = 'per_sample' not implemented for \
            mo_optimizer_name = {mo_optimizer_name}")


def sanity_check(val, min_val=0, max_val=np.infty):
    assert (not np.any(np.isnan(val)))
    assert np.all(val >= min_val)
    assert np.all(val < max_val)    
    return None


def initialize_net_and_optims(target_device, cfg):
    n_mo_sol = cfg["n_mo_sol"]
    mo_variant = cfg.get("mo_variant", "A")

    net_list = []
    net_optimizer_list = []
    if mo_variant == "B":
        net = mo_regression.ConditionedNet(
            embedding_dim=cfg.get("variant_b_embedding_dim", 16)
        )
        net.to(target_device)
        net_list.append(net)
        net_optimizer = torch.optim.Adam(
            net.parameters(), lr=cfg["lr"], betas=cfg["betas"]
        )
        net_optimizer_list.append(net_optimizer)
        return net_list, net_optimizer_list
    if mo_variant != "A":
        raise ValueError("mo_variant must be 'A' or 'B'")

    for i_mo_sol in range(0, n_mo_sol):
        net_list.append(mo_regression.Net())
        net_list[i_mo_sol].to(target_device)
        
        net_optimizer = torch.optim.Adam(net_list[i_mo_sol].parameters(), lr=cfg["lr"], betas=cfg["betas"])
        net_optimizer_list.append(net_optimizer)
    return net_list, net_optimizer_list


def initialize_mo_optimizer(mo_optimizer_name, target_device, cfg, net_list):
    """
    calls init method of respective mo_optimizer class with appropriate args
    """
    ref_point = cfg["ref_point"]
    n_mo_sol = cfg["n_mo_sol"]
    n_mo_obj = cfg["n_mo_obj"]

    if mo_optimizer_name == "linear_scalarization":
        mo_opt = linear_scalarization.LinearScalarization(n_mo_sol, n_mo_obj)
    elif mo_optimizer_name == "hv_maximization":
        mo_opt = hv_maximization.HvMaximization(n_mo_sol, n_mo_obj, ref_point)
    elif mo_optimizer_name == "pareto_mtl":
        mo_opt = pareto_mtl.ParetoMTL(n_mo_sol, n_mo_obj, device=target_device)
    elif mo_optimizer_name == "epo":
        n_parameters_list = list()
        for i_mo_sol in range(n_mo_sol):
            n_parameters_list.append(int(np.sum([cur_par.numel() for cur_par in net_list[i_mo_sol].parameters()])))
        mo_opt = epo.EPO(n_mo_sol, n_mo_obj, n_parameters_list)
    else:
        raise ValueError("unknown opt name")
    return mo_opt


def forward_propagation(net_list, net_optimizer_list, loss_fn, inputs, targets):
    """
    compute loss for single forward propagation
    """

    loss_torch = []  #sol, obj
    loss_numpy = []
    loss_torch_per_sample = [] #sol, obj, n_samples
    loss_numpy_per_sample = []
    for i_mo_sol in range(len(net_list)):
        net_optimizer_list[i_mo_sol].zero_grad()
        Y_hat = net_list[i_mo_sol](inputs)
        loss_per_sample = loss_fn(Y_hat, targets)  #obj, n_samples

        loss_torch_per_sample.append(loss_per_sample)
        loss_numpy_per_sample.append(loss_per_sample.cpu().detach().numpy())

        loss_mean = torch.mean(loss_per_sample, dim=1)
        loss_torch.append(loss_mean)
        loss_numpy.append(loss_mean.cpu().detach().numpy())

    # change axis order in numpy arrays for consistency later
    loss_numpy = np.array(loss_numpy).T  #obj, sol
    loss_numpy_per_sample = np.array(loss_numpy_per_sample).transpose(2, 1, 0) #n_samples, obj, sol
    
    # check validity of loss values
    sanity_check(loss_numpy)
    return loss_torch, loss_numpy, loss_torch_per_sample, loss_numpy_per_sample


def forward_propagation_variant_b(net, net_optimizer, loss_fn, inputs, targets, n_mo_sol):
    net_optimizer.zero_grad()

    loss_torch = []
    loss_numpy = []
    loss_torch_per_sample = []
    loss_numpy_per_sample = []
    alphas = torch.linspace(
        0.0, 1.0, n_mo_sol, dtype=inputs.dtype, device=inputs.device
    )

    for alpha in alphas:
        Y_hat = net(inputs, alpha)
        loss_per_sample = loss_fn(Y_hat, targets)

        loss_torch_per_sample.append(loss_per_sample)
        loss_numpy_per_sample.append(loss_per_sample.cpu().detach().numpy())

        loss_mean = torch.mean(loss_per_sample, dim=1)
        loss_torch.append(loss_mean)
        loss_numpy.append(loss_mean.cpu().detach().numpy())

    loss_numpy = np.array(loss_numpy).T
    loss_numpy_per_sample = np.array(loss_numpy_per_sample).transpose(2, 1, 0)

    sanity_check(loss_numpy)
    return loss_torch, loss_numpy, loss_torch_per_sample, loss_numpy_per_sample


def dynamic_weight_optimization_per_sample(mo_opt, \
                                        net_list, net_optimizer_list, \
                                        loss_fn,\
                                        train_x, train_y,\
                                        target_device,\
                                        consistency=None,\
                                        step=0):
    # forward propagation
    outs = forward_propagation(net_list, net_optimizer_list, loss_fn,\
                                train_x, train_y)
    _, _, loss_torch_per_sample, loss_numpy_per_sample = outs
    n_samples, n_mo_obj, n_mo_sol = loss_numpy_per_sample.shape

    # compute dynamic weights per sample
    dynamic_weights_per_sample = torch.ones(n_mo_sol, n_mo_obj, n_samples)
    for i_sample in range(0, n_samples):
        weights = mo_opt.compute_weights(loss_numpy_per_sample[i_sample,:,:])
        dynamic_weights_per_sample[:, :, i_sample] = weights.permute(1,0)

    dynamic_weights_per_sample = dynamic_weights_per_sample.to(target_device)

    if consistency is not None:
        detached_losses = torch.stack(loss_torch_per_sample).permute(0, 2, 1)
        detached_losses = detached_losses.detach().requires_grad_()
        hv_weights = dynamic_weights_per_sample.permute(0, 2, 1)
        dynamic_weights_per_sample = consistency.apply(
            detached_losses, hv_weights, step
        ).permute(0, 2, 1)

    # backward propagation
    for i_mo_sol in range(0, len(net_list)):
        dynamic_loss = torch.mean(torch.sum(dynamic_weights_per_sample[i_mo_sol, :, :] * loss_torch_per_sample[i_mo_sol], dim=0))
        dynamic_loss.backward()
        net_optimizer_list[i_mo_sol].step()

    return outs


def dynamic_weight_optimization_variant_b_per_sample(
    mo_opt,
    net,
    net_optimizer,
    loss_fn,
    train_x,
    train_y,
    target_device,
    n_mo_sol,
    consistency=None,
    step=0,
):
    outs = forward_propagation_variant_b(
        net,
        net_optimizer,
        loss_fn,
        train_x,
        train_y,
        n_mo_sol,
    )
    _, _, loss_torch_per_sample, loss_numpy_per_sample = outs
    n_samples, n_mo_obj, n_mo_sol = loss_numpy_per_sample.shape

    dynamic_weights_per_sample = torch.ones(
        n_mo_sol, n_mo_obj, n_samples, device=target_device
    )
    for i_sample in range(n_samples):
        weights = mo_opt.compute_weights(loss_numpy_per_sample[i_sample, :, :])
        dynamic_weights_per_sample[:, :, i_sample] = weights.permute(1, 0)

    if consistency is not None:
        detached_losses = torch.stack(loss_torch_per_sample).permute(0, 2, 1)
        detached_losses = detached_losses.detach().requires_grad_()
        hv_weights = dynamic_weights_per_sample.permute(0, 2, 1)
        dynamic_weights_per_sample = consistency.apply(
            detached_losses, hv_weights, step
        ).permute(0, 2, 1)

    conditioned_loss = 0.0
    for i_mo_sol in range(n_mo_sol):
        conditioned_loss = conditioned_loss + torch.mean(
            torch.sum(
                dynamic_weights_per_sample[i_mo_sol, :, :]
                * loss_torch_per_sample[i_mo_sol],
                dim=0,
            )
        )
    conditioned_loss.backward()
    net_optimizer.step()

    return outs


def dynamic_weight_optimization_average(mo_opt, \
                                        net_list, net_optimizer_list, \
                                        loss_fn,\
                                        train_x, train_y,\
                                        target_device):
    # dynamic weight calculation in epo and pareto MTL requires gradients, \
    # so needs extra forward & backward propagation
    if mo_opt.name in ['pareto_mtl', 'epo']:
        dynamic_weights = mo_opt.compute_weights(net_list, net_optimizer_list, loss_fn, \
                                                    train_x, train_y)

    # forward propagation
    outs = forward_propagation(net_list, net_optimizer_list, loss_fn,\
                                train_x, train_y)
    loss_torch, loss_numpy, _, _ = outs

    # compute dynamic weights
    if mo_opt.name in ['hv_maximization', 'linear_scalarization']:
        dynamic_weights = mo_opt.compute_weights(loss_numpy)

    dynamic_weights = dynamic_weights.to(target_device)
    # backward propagation
    for i_mo_sol in range(0, len(net_list)):
        dynamic_loss = torch.sum(dynamic_weights[:, i_mo_sol] * loss_torch[i_mo_sol])
        dynamic_loss.backward()
        net_optimizer_list[i_mo_sol].step()
    
    return outs


def run(mo_optimizer_name, target_device, cfg):
    validate_config(mo_optimizer_name, cfg)
    ref_point = cfg["ref_point"]
    n_mo_sol = cfg["n_mo_sol"]
    n_mo_obj = cfg["n_mo_obj"]
    n_learning_iterations = cfg["n_learning_iterations"]    
    mo_variant = cfg.get("mo_variant", "A")
    if mo_variant not in ("A", "B"):
        raise ValueError("mo_variant must be 'A' or 'B'")
    if mo_variant == "B" and cfg["mo_mode"] != "per_sample":
        raise ValueError("Variant B requires mo_mode='per_sample'")

    consistency_level = cfg.get("hv_consistency_level", "off")
    if consistency_level not in ("off", "order", "position"):
        raise ValueError(
            "hv_consistency_level must be 'off', 'order', or 'position'"
        )
    if consistency_level != "off" and mo_optimizer_name != "hv_maximization":
        raise ValueError("HV consistency can only be used with hv_maximization")
    if consistency_level != "off" and cfg["mo_mode"] != "per_sample":
        raise ValueError("HV consistency requires mo_mode='per_sample'")

    # ---- initialize net_list, data, loss etc ----
    net_list, net_optimizer_list = initialize_net_and_optims(target_device, cfg)
    train_x, train_y, validation_x, validation_y = mo_regression.load_datasets(target_device, cfg)
    loss_fn = mo_regression.initialize_losses(cfg)
    mo_opt = initialize_mo_optimizer(mo_optimizer_name, target_device, cfg, net_list)
    consistency = None
    if consistency_level != "off":
        consistency = hv_consistency.HvConsistency(
            level=consistency_level,
            n_mo_sol=n_mo_sol,
            n_mo_obj=n_mo_obj,
            ref_point=ref_point,
            n_learning_iterations=n_learning_iterations,
            max_weight=cfg.get("hv_consistency_lambda", 0.1),
            warmup_fraction=cfg.get("hv_consistency_warmup_fraction", 0.1),
            ramp_fraction=cfg.get("hv_consistency_ramp_fraction", 0.1),
            refresh_interval=cfg.get("hv_consistency_refresh_interval", 500),
            width_threshold=cfg.get("hv_consistency_width_threshold", 0.05),
            ema_decay=cfg.get("hv_consistency_ema_decay", 0.99),
        )

    # ---- training ----
    training_loss = []
    training_hv = []
    training_consistency = []
    for niter in tqdm(range(n_learning_iterations), desc="iter"):
        if cfg["mo_mode"]=="per_sample":
            if mo_variant == "B":
                outs = dynamic_weight_optimization_variant_b_per_sample(
                    mo_opt,
                    net_list[0],
                    net_optimizer_list[0],
                    loss_fn,
                    train_x,
                    train_y,
                    target_device,
                    n_mo_sol,
                    consistency=consistency,
                    step=niter,
                )
            else:
                outs = dynamic_weight_optimization_per_sample(mo_opt, \
                                                            net_list, net_optimizer_list, \
                                                            loss_fn,\
                                                            train_x, train_y,\
                                                            target_device,\
                                                            consistency=consistency,\
                                                            step=niter)
            
            _, loss_numpy, _, loss_numpy_per_sample = outs
            training_loss.append(loss_numpy)
            if consistency is not None:
                training_consistency.append(consistency.last_score)
            hv = 0.
            for i_sample in range(loss_numpy_per_sample.shape[0]):
                hv += compute_hv(loss_numpy_per_sample[i_sample, :, :], ref_point)
            training_hv.append(hv/float(loss_numpy_per_sample.shape[0]))
        
        elif cfg["mo_mode"]=="average":
            outs = dynamic_weight_optimization_average(mo_opt, \
                                                        net_list, net_optimizer_list, \
                                                        loss_fn,\
                                                        train_x, train_y,\
                                                        target_device)            
            
            _, loss_numpy, _, loss_numpy_per_sample = outs
            training_loss.append(loss_numpy)
            training_hv.append(compute_hv(loss_numpy, ref_point))

    training_loss = np.array(training_loss)  #n_learning_iterations * n_mo_obj * n_mo_sol
    training_hv = np.array(training_hv)  #n_learning_iterations

    # ---- validation ----
    for net in net_list:
        net.eval()

    validation_output = []
    validation_loss = []
    if mo_variant == "B":
        validation_alphas = torch.linspace(
            0.0, 1.0, n_mo_sol, dtype=validation_x.dtype, device=validation_x.device
        )
        for alpha in validation_alphas:
            Y_hat = net_list[0](validation_x, alpha)
            loss = loss_fn(Y_hat, validation_y)
            validation_output.append(Y_hat.view(-1).cpu().detach().numpy())
            validation_loss.append(loss.cpu().detach().numpy())
    else:
        for i_mo_sol in range(len(net_list)):
            Y_hat = net_list[i_mo_sol](validation_x)
            loss = loss_fn(Y_hat, validation_y)
            validation_output.append(Y_hat.view(-1).cpu().detach().numpy())
            validation_loss.append(loss.cpu().detach().numpy())

    validation_output = np.array(validation_output) #n_mo_sol * n_samples
    validation_loss = np.array(validation_loss).transpose(2,1,0)   #n_samples * n_mo_obj * n_mo_sol
    validation_loss_mean = validation_loss.mean(axis=0)
    validation_hv = compute_hv(validation_loss_mean, ref_point)

    output_dict = {"mo_optimizer_name": mo_optimizer_name,
                    "training_loss": training_loss,
                    "training_hv": training_hv,
                    "validation_data_x": validation_x.view(-1).cpu().numpy(),
                    "validation_data_y": validation_y.view(-1, n_mo_obj).cpu().numpy(),
                    "validation_output": validation_output,
                    "validation_loss": validation_loss,
                    "validation_hv": validation_hv
                    }
    if consistency is not None:
        output_dict["training_consistency"] = np.array(training_consistency)
    if cfg.get("save_output"):
        output_path = cfg["save_output"]
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        torch.save({
            "output_dict": output_dict,
            "net_state_dicts": [net.state_dict() for net in net_list],
            "cfg": cfg,
        }, output_path)
    return output_dict


if __name__ == '__main__':
    pass



