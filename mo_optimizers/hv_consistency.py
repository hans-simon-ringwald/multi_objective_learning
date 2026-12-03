import torch
from torch.autograd import grad


class HvConsistency:
    """Adds scale-free network labeling penalties to per-sample HV weights."""

    def __init__(
        self,
        level,
        n_mo_sol,
        n_mo_obj,
        ref_point,
        n_learning_iterations,
        max_weight=0.1,
        warmup_fraction=0.1,
        ramp_fraction=0.1,
        refresh_interval=500,
        width_threshold=0.05,
        ema_decay=0.99,
    ):
        if level not in ("order", "position"):
            raise ValueError("hv_consistency_level must be 'off', 'order', or 'position'")
        if n_mo_obj < 2:
            raise ValueError("HV consistency requires at least two objectives")
        if level == "order" and n_mo_obj != 2:
            raise ValueError("HV order consistency is only defined for two objectives")
        if len(ref_point) != n_mo_obj or any(value <= 0 for value in ref_point):
            raise ValueError("HV consistency requires a positive reference point per objective")
        if max_weight < 0:
            raise ValueError("hv_consistency_lambda must be non-negative")
        if not 0 <= warmup_fraction < 1 or not 0 < ramp_fraction <= 1:
            raise ValueError("HV consistency warmup and ramp fractions are out of range")
        if refresh_interval < 1 or width_threshold <= 0 or not 0 <= ema_decay < 1:
            raise ValueError("Invalid HV consistency refresh, width, or EMA setting")

        self.level = level
        self.n_mo_sol = n_mo_sol
        self.n_mo_obj = n_mo_obj
        self.ref_point = tuple(ref_point)
        self.max_weight = max_weight
        self.warmup_steps = int(n_learning_iterations * warmup_fraction)
        self.ramp_steps = max(1, int(n_learning_iterations * ramp_fraction))
        self.refresh_interval = refresh_interval
        self.width_threshold = width_threshold
        self.ema_decay = ema_decay

        self.coordinate_ema = None
        self.position_ema = None
        self.order = None
        self.pending_order = None
        self.pending_order_count = 0
        self.last_score = None

    def _coordinates(self, losses):
        scale = losses.new_tensor(self.ref_point).view(1, 1, self.n_mo_obj)
        scaled_losses = losses / scale
        if self.n_mo_obj == 2:
            coordinate = scaled_losses[..., 1:2] / scaled_losses.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-12)
        else:
            inverse_losses = 1.0 / scaled_losses.clamp_min(1e-12)
            coordinate = inverse_losses / inverse_losses.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-12)

        minimum = coordinate.detach().min(dim=0, keepdim=True)[0]
        maximum = coordinate.detach().max(dim=0, keepdim=True)[0]
        width = (maximum - minimum).mean(dim=-1).squeeze(0)
        width_weight = (width / self.width_threshold).clamp(max=1.0)
        normalized = (coordinate - minimum) / (maximum - minimum).clamp_min(1e-12)
        return coordinate, normalized, width_weight

    def _refresh_order(self, step):
        if self.level != "order" or step < self.warmup_steps:
            return
        if (step - self.warmup_steps) % self.refresh_interval != 0:
            return
        coordinate_ema = self.coordinate_ema
        if coordinate_ema is None:
            return

        candidate = tuple(
            sorted(
                range(self.n_mo_sol),
                key=lambda index: -coordinate_ema[index].item(),
            )
        )
        if self.order is None:
            self.order = candidate
            return
        if candidate == self.order:
            self.pending_order = None
            self.pending_order_count = 0
        elif candidate == self.pending_order:
            self.pending_order_count += 1
            if self.pending_order_count >= 2:
                self.order = candidate
                self.pending_order = None
                self.pending_order_count = 0
        else:
            self.pending_order = candidate
            self.pending_order_count = 1

    def _update_emas(self, coordinate, normalized):
        mean_coordinate = coordinate.detach().mean(dim=1)[:, 0]
        mean_position = normalized.detach().mean(dim=1)
        coordinate_ema = self.coordinate_ema
        position_ema = self.position_ema
        if coordinate_ema is None or position_ema is None:
            self.coordinate_ema = mean_coordinate
            self.position_ema = mean_position
        else:
            decay = self.ema_decay
            coordinate_ema.mul_(decay).add_(mean_coordinate, alpha=1 - decay)
            position_ema.mul_(decay).add_(mean_position, alpha=1 - decay)

    def apply(self, losses, hv_weights, step):
        """Return Eq. 6 weights plus a perpendicular consistency direction."""
        coordinate, normalized, width_weight = self._coordinates(losses)
        self._refresh_order(step)

        weight = 0.0
        if step >= self.warmup_steps:
            weight = self.max_weight * min(
                1.0, (step - self.warmup_steps + 1) / float(self.ramp_steps)
            )

        if self.level == "order":
            order = self.order or tuple(range(self.n_mo_sol))
            ordered_coordinate = coordinate[:, :, 0].index_select(
                0, torch.tensor(order, device=losses.device)
            )
            violations = torch.relu(
                ordered_coordinate[1:] - ordered_coordinate[:-1]
            )
            penalty = (violations * width_weight.unsqueeze(0)).sum()
            score_denominator = width_weight.sum() * max(self.n_mo_sol - 1, 1)
        else:
            position_target = self.position_ema
            if position_target is None:
                position_target = normalized.detach().mean(dim=1)
            position_delta = normalized - position_target.unsqueeze(1)
            penalty = (
                position_delta.square().sum(dim=-1)
                * width_weight.unsqueeze(0)
            ).sum()
            score_denominator = (
                width_weight.sum() * self.n_mo_obj * self.n_mo_sol
            )
        self.last_score = (
            penalty.detach() / score_denominator.clamp_min(1e-12)
        ).item()

        final_weights = hv_weights
        if weight > 0:
            gradient = grad(penalty, losses)[0]
            hv_norm = torch.norm(hv_weights, dim=-1, keepdim=True)
            hv_unit = hv_weights / hv_norm.clamp_min(1e-12)
            perpendicular = gradient - (
                gradient * hv_unit
            ).sum(dim=-1, keepdim=True) * hv_unit
            gradient_norm = torch.norm(perpendicular, dim=-1, keepdim=True)
            final_weights = hv_weights + weight * perpendicular / gradient_norm.clamp_min(
                1e-12
            )

        self._update_emas(coordinate, normalized)
        return final_weights
