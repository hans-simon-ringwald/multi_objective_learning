import argparse
import os
import torch

from run_mo_regression import load_result_snapshot, run, save_result_snapshot
from plotting import (
    plot_mo_regression_predictions,
    plot_os_pareto_fronts,
    plot_training_process,
)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plot-saved",
        nargs="?",
        const="",
        metavar="SNAPSHOT",
        help="replot the latest saved run, or a specified .npz snapshot, without training",
    )
    parser.add_argument(
        "--model-type",
        choices=("independent", "shared_trunk"),
        default="independent",
        help="network architecture (default: independent)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        help="override the number of learning iterations",
    )
    args = parser.parse_args()

    output_folder = "output_files/mo_regression"
    os.makedirs(output_folder, exist_ok=True)

    cfg = {}
    cfg["mo_mode"] = "per_sample" # use "per_sample" if cfg["mo_optimizer_name"] == "hv_maximization", "average" otherwise

    # ---- hyperparameters from tuning experiment ----
    cfg["lr"] = 1e-3
    cfg["betas"] = (0.5, 0.999)

    # ---- other hyperparameters, specific to problem ----
    cfg["n_learning_iterations"] = 20000
    cfg["ref_point"] = (20, 20)
    cfg["n_samples"] = 400
    cfg["train_ratio"] = 0.5
    cfg["n_mo_obj"] = 2
    cfg["n_mo_sol"] = 5
    cfg["loss_names"] = ["MSELoss", "MSELoss"]
    cfg["model_type"] = args.model_type
    if args.iterations is not None:
        cfg["n_learning_iterations"] = args.iterations

    # ---- training with dynamic loss minimization ----
    mo_optimizer_name = "hv_maximization" # options: "hv_maximization" "linear_scalarization" "epo" "pareto_mtl"
    if args.plot_saved is None:
        target_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        output_dict = run(mo_optimizer_name, target_device, cfg)
        snapshot_path = save_result_snapshot(output_dict, cfg, output_folder)
        print("Saved results to {}".format(snapshot_path))
    else:
        cfg, output_dict = load_result_snapshot(
            output_folder, cfg["n_mo_obj"], args.plot_saved or None
        )

    # ---- plot output ----
    plot_training_process(cfg, output_dict, output_folder)
    plot_mo_regression_predictions(cfg, output_dict, output_folder)
    plot_os_pareto_fronts(cfg, output_dict, output_folder)