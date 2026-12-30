import torch
import os
import numpy as np
import pdb
import matplotlib
matplotlib.use('AGG')
import matplotlib.pyplot as plt

from mo_optimizers.utils import generate_k_preferences


def plot_training_process(cfg, output_dict, output_folder):
    n_mo_obj = cfg["n_mo_obj"]
    n_mo_sol = cfg["n_mo_sol"]
    training_loss = output_dict["training_loss"]
    training_hv = output_dict["training_hv"]
    validation_loss_over_time = output_dict["validation_loss_over_time"]
    n_iterations = training_loss.shape[0]
    iterations = np.arange(1, n_iterations + 1)
    colors = plt.cm.get_cmap("tab10", n_mo_sol)
    objective_labels = [
        r"$\mathrm{MSE}(\cos(x),z)$",
        r"$\mathrm{MSE}(\sin(x),z)$",
        r"$\mathrm{MSE}(\sin(x+\pi),z)$",
    ]

    fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
    ax.plot(iterations, training_hv, color="black", linewidth=2)
    ax.set_xlabel("Iterations")
    ax.set_ylabel(r"$\mathrm{HV}$")
    ax.set_title("Training hypervolume")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.savefig(
        os.path.join(output_folder, "{}d_training_metrics.png".format(n_mo_obj)),
        bbox_inches="tight",
    )
    plt.close(fig)

    for i_mo_obj in range(n_mo_obj):
        fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
        for i_mo_sol in range(n_mo_sol):
            ax.plot(
                iterations,
                training_loss[:, i_mo_obj, i_mo_sol],
                color=colors(i_mo_sol),
                linewidth=2,
                label="Net {}".format(i_mo_sol + 1),
            )
        ax.set_yscale("symlog", linthresh=1e-2)
        ax.set_xlabel("Iterations")
        ax.set_ylabel(objective_labels[i_mo_obj])
        ax.set_title("Training loss: objective {}".format(i_mo_obj + 1))
        ax.legend()
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        fig.savefig(
            os.path.join(
                output_folder,
                "{}d_training_loss_objective_{}.png".format(n_mo_obj, i_mo_obj + 1),
            ),
            bbox_inches="tight",
        )
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
        for i_mo_sol in range(n_mo_sol):
            color = colors(i_mo_sol)
            ax.plot(
                iterations,
                training_loss[:, i_mo_obj, i_mo_sol],
                color=color,
                linewidth=2,
                label="Train, net {}".format(i_mo_sol + 1),
            )
            ax.plot(
                iterations,
                validation_loss_over_time[:, i_mo_obj, i_mo_sol],
                color=color,
                linewidth=2,
                linestyle="--",
                label="Validation, net {}".format(i_mo_sol + 1),
            )
        ax.set_yscale("symlog", linthresh=1e-2)
        ax.set_xlabel("Iterations")
        ax.set_ylabel(objective_labels[i_mo_obj])
        ax.set_title("Training and validation loss: objective {}".format(i_mo_obj + 1))
        ax.legend(ncol=2)
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        fig.savefig(
            os.path.join(
                output_folder,
                "{}d_train_validation_loss_objective_{}.png".format(
                    n_mo_obj, i_mo_obj + 1
                ),
            ),
            bbox_inches="tight",
        )
        plt.close(fig)


def _plot_regression_predictions(cfg, output_dict, output_folder, dataset):
    n_mo_obj = cfg["n_mo_obj"]
    n_mo_sol = cfg["n_mo_sol"]
    inputs = output_dict["{}_data_x".format(dataset)]
    targets = output_dict["{}_data_y".format(dataset)]
    predictions = output_dict["{}_output".format(dataset)]

    sort_indices = np.argsort(inputs)
    inputs = inputs[sort_indices]
    targets = targets[sort_indices]
    if predictions.ndim == 3:
        predictions = predictions[:, sort_indices, :]
    else:
        predictions = predictions[:, sort_indices]
    selected_samples = np.linspace(
        0, len(inputs) - 1, min(len(inputs), 25), dtype=int
    )

    colors = plt.cm.get_cmap("tab10", n_mo_sol)
    target_labels = ["cos(x)", "sin(x)", r"sin(x+$\pi$)"]
    fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
    for i_obj in range(n_mo_obj):
        ax.plot(
            inputs,
            targets[:, i_obj],
            color=["darkgray", "black", "gray"][i_obj],
            linewidth=2,
            label=target_labels[i_obj],
        )

    for i_mo_sol in range(n_mo_sol):
        if predictions.ndim == 3:
            for i_obj in range(n_mo_obj):
                ax.scatter(
                    inputs,
                    predictions[i_mo_sol, :, i_obj],
                    color=colors(i_mo_sol),
                    s=12,
                    alpha=0.45,
                )
                ax.scatter(
                    inputs[selected_samples],
                    predictions[i_mo_sol, selected_samples, i_obj],
                    color=colors(i_mo_sol),
                    s=35,
                    label="Net {} objective {}".format(i_mo_sol + 1, i_obj + 1),
                )
        else:
            ax.scatter(
                inputs,
                predictions[i_mo_sol],
                color=colors(i_mo_sol),
                s=12,
                alpha=0.45,
            )
            ax.scatter(
                inputs[selected_samples],
                predictions[i_mo_sol, selected_samples],
                color=colors(i_mo_sol),
                s=35,
                label="Net {}".format(i_mo_sol + 1),
            )

    split_title = "Training" if dataset == "training" else "Validation (held-out)"
    ax.set_title("{} sample predictions".format(split_title))
    ax.set_xlabel("Network input (x)")
    ax.set_ylabel("Network output (z)")
    ax.set_xticks(
        np.array([0, 0.25 * np.pi, 0.5 * np.pi, 0.75 * np.pi, np.pi, 1.5 * np.pi, 2 * np.pi])
    )
    ax.set_xticklabels(
        [
            r"$0$",
            r"$\frac{1}{4}\pi$",
            r"$\frac{1}{2}\pi$",
            r"$\frac{3}{4}\pi$",
            r"$\pi$",
            r"$\frac{3}{2}\pi$",
            r"$2\pi$",
        ]
    )
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.grid(True, which="major", axis="both", linestyle="-", alpha=0.4)
    ax.legend(ncol=min(n_mo_obj + n_mo_sol, 4), loc="lower center", bbox_to_anchor=(0.5, 1))
    fig.savefig(
        os.path.join(
            output_folder,
            "{}d_{}_predictions.png".format(n_mo_obj, dataset),
        ),
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_mo_regression_predictions(cfg, output_dict, output_folder):
    if cfg["n_mo_obj"] not in (2, 3):
        raise NotImplementedError("plotting implemented only for 2 or 3 objectives.")
    _plot_regression_predictions(cfg, output_dict, output_folder, "training")
    _plot_regression_predictions(cfg, output_dict, output_folder, "validation")


def plot_os_pareto_fronts_2D(cfg, output_dict, output_folder):
    """
    plot the NNs' positions in objective space
    """
    color_list = plt.cm.get_cmap('tab10',10)
    node_size = 15
    line_width = 5
    font_size = 22
    legend_font_size = 22

    ytick_choices = []
    yticklabel_choices = []
    ytick_choices.append([0, 0.5, 1, 1.5, 2])
    ytick_choices.append([0, 0.5, 1, 1.5, 2])
    label_list = [r'$(\cos(x)-z)^{2}$',r'$(\sin(x)-z)^{2}$',r'$(\sin(x+\pi)-z)^{2}$']
    
    inputs = output_dict["validation_data_x"]
    targets = output_dict["validation_data_y"]
    mo_obj_val_per_sample = output_dict["validation_loss"] #n_samples * n_mo_obj * n_mo_sol
    n_samples, n_mo_obj, n_mo_sol = mo_obj_val_per_sample.shape

    # sort inputs in increasing order
    sort_indices = np.argsort(inputs)
    inputs = inputs[sort_indices]
    mo_obj_val_per_sample = mo_obj_val_per_sample[sort_indices, :, :]
    selected_samples= np.arange(5, 100, 20) # 0.25pi to 0.55pi
    grayscale_list = np.linspace(0, 0.75, len(selected_samples))

    # sort solutions in according to trade-off (loss 0/loss 1), so that the plotted lines do not zigzag
    for i_sample in range(0,n_samples):
        sort_indices_sol = np.argsort(mo_obj_val_per_sample[i_sample,0,:]/mo_obj_val_per_sample[i_sample,1,:])
        mo_obj_val_per_sample[i_sample, :, :] = mo_obj_val_per_sample[i_sample, :, sort_indices_sol].T # transpose because sorting changes dimensionality

    fig, cur_ax = plt.subplots(figsize=(10,10), dpi=100)
    line_handle_list = list()
    legend_label_list = list()
    for sample_counter, i_sample in enumerate(selected_samples):
        cur_color = [grayscale_list[sample_counter], grayscale_list[sample_counter], grayscale_list[sample_counter]]
        line_handle, = cur_ax.plot(mo_obj_val_per_sample[i_sample, 0, :], mo_obj_val_per_sample[i_sample, 1, :], \
                                linestyle='-', marker='o', markersize=node_size, linewidth=line_width, color=cur_color)
        
        for i_mo_sol in range(0,n_mo_sol):
            _, = cur_ax.plot([mo_obj_val_per_sample[i_sample, 0, i_mo_sol]], [mo_obj_val_per_sample[i_sample, 1, i_mo_sol]], \
                                linestyle='', marker='o', markersize=node_size, linewidth=line_width, color=color_list(i_mo_sol), zorder=10)
        
        pi_factor = float(inputs[i_sample]/np.pi)
        if pi_factor == 0.25:
            legend_label = r'$\frac{1}{4}\pi$'
        elif pi_factor == 0.75:
            legend_label = r'$\frac{3}{4}\pi$'
        else:
            legend_label = r'$' + str(round(pi_factor,2)) + '\pi$'
        legend_label_list.append(legend_label)
        line_handle_list.append(line_handle)       

    cur_ax.set_xticks(ytick_choices[0])
    cur_ax.set_yticks(ytick_choices[1])
    plt.xlabel(label_list[0], fontsize=font_size)
    plt.ylabel(label_list[1], fontsize=font_size)
    cur_ax.tick_params(axis='both', which='both', labelsize=font_size)
    plt.legend(line_handle_list, legend_label_list, loc='upper right', fontsize=legend_font_size)
    plt.savefig(os.path.join(output_folder, '{}d_approximated_pareto_fronts.png'.format(n_mo_obj)), bbox_inches="tight")
    plt.close(fig)


def plot_os_pareto_fronts_3D(cfg, output_dict, output_folder):
    """
    plot the NNs' positions in objective space
    """
    color_list = plt.cm.get_cmap('tab10',10)
    node_size = 15
    line_width = 5
    font_size = 22
    legend_font_size = 22

    ytick_choices = []
    yticklabel_choices = []
    ytick_choices.append([0, 1, 2, 3])
    ytick_choices.append([0, 0.5, 1, 1.5])
    ytick_choices.append([0, 1, 2, 3])

    label_list = [r'$(\sin(x)-z)^{2}$',r'$(\cos(x)-z)^{2}$',r'$(\sin(x+\pi)-z)^{2}$'] # changed label order to match changed dimension order when plotting: 1 0 2

    inputs = output_dict["validation_data_x"]
    mo_obj_val_per_sample = output_dict["validation_loss"] #n_samples * n_mo_obj * n_mo_sol
    n_samples, n_mo_obj, n_mo_sol = mo_obj_val_per_sample.shape

    # sort inputs in increasing order
    sort_indices = np.argsort(inputs)
    inputs = inputs[sort_indices]
    mo_obj_val_per_sample = mo_obj_val_per_sample[sort_indices, :, :]

    selected_samples= np.arange(20, 100, 15) # 0.25pi to 0.55pi
    grayscale_list = np.linspace(0, 0.75, len(selected_samples))

    fig,cur_ax = plt.subplots(figsize=(10,10), dpi=100)
    cur_ax.axis('off')
    cur_ax = fig.add_subplot(111, projection='3d')
    
    line_handle_list = list()
    legend_label_list = list()
    for sample_counter,i_sample in enumerate(selected_samples):
        cur_color = [grayscale_list[sample_counter], grayscale_list[sample_counter], grayscale_list[sample_counter]]
        # ---- sorting so that the line is plotted in straight direction ----
        # ---- also plotting sine loss first, becasue the front looks more understandable this way ----
        sort_indices = np.argsort(mo_obj_val_per_sample[i_sample, 1, :])
        line_handle, = cur_ax.plot(mo_obj_val_per_sample[i_sample, 1, sort_indices], mo_obj_val_per_sample[i_sample, 0, sort_indices],\
                                     mo_obj_val_per_sample[i_sample, 2, sort_indices], linestyle='-', marker='o', markersize=node_size, \
                                    linewidth=line_width, color=cur_color) # changed dimension order when plotting: 1 0 2
        
        pi_factor = float(inputs[i_sample]/np.pi)
        if pi_factor == 0.25:
            legend_label = r'$\frac{1}{4}\pi$'
        elif pi_factor == 0.75:
            legend_label = r'$\frac{3}{4}\pi$'
        else:
            legend_label = r'$' + str(round(pi_factor,2)) + '\pi$'
        legend_label_list.append(legend_label)
        line_handle_list.append(line_handle)       

        for i_mo_sol in range(0,n_mo_sol):
            _, = cur_ax.plot([mo_obj_val_per_sample[i_sample, 1, i_mo_sol]], [mo_obj_val_per_sample[i_sample, 0, i_mo_sol]], \
                             [mo_obj_val_per_sample[i_sample, 2, i_mo_sol]], linestyle='', marker='o', markersize=node_size, \
                                linewidth=line_width, color=color_list(i_mo_sol)) # changed dimension order when plotting: 1 0 2
    
    cur_ax.set_xticks(ytick_choices[0])
    cur_ax.set_yticks(ytick_choices[1])
    cur_ax.set_zticks(ytick_choices[2])
    cur_ax.set_xlabel(label_list[0], labelpad=12, fontsize=font_size)
    cur_ax.set_ylabel(label_list[1], labelpad=14, fontsize=font_size)
    cur_ax.set_zlabel(label_list[2], labelpad=12, fontsize=font_size)
    cur_ax.tick_params(axis='both', which='both', labelsize=font_size)

    cur_ax.set_xlim([-0.2, 3.75])
    cur_ax.set_ylim([-0.2, 2.00])
    cur_ax.set_zlim([-0.2, 3.75])

    plt.legend(line_handle_list, legend_label_list, loc='upper left', bbox_to_anchor=(1,1), fontsize=legend_font_size)
    plt.savefig(os.path.join(output_folder, '{}d_approximated_pareto_fronts.png'.format(n_mo_obj)), bbox_inches="tight")
    plt.close(fig)


def plot_os_pareto_fronts(cfg, output_dict, output_folder):
    """
    plot the NNs' positions in objective space
    """
    mo_obj_val_per_sample = output_dict["validation_loss"] #n_samples * n_mo_obj * n_mo_sol
    n_samples, n_mo_obj, n_mo_sol = mo_obj_val_per_sample.shape

    if n_mo_obj==2:
        plot_os_pareto_fronts_2D(cfg, output_dict, output_folder)
    elif n_mo_obj==3:
        plot_os_pareto_fronts_3D(cfg, output_dict, output_folder)
    else:
        raise NotImplementedError("plotting implemented only for 2 or 3 objectives.")


