import math
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class IHFMGpuUnifiedRouter:
    def __init__(self, model: nn.Module, enabled: bool = True):
        self.model = model
        self.layers = self._discover_tower(model)
        self.num_layers = len(self.layers)
        self.enabled = enabled

        self._is_crystallized: bool = False
        self.D: int = 0
        self.n_rad_modes: int = 0
        self.n_tensor_modes: int = 0
        self.sin2_theta_w: float = 0.0
        self.cos2_theta_w: float = 0.0
        self.shell_cycle: int = 0
        self.shear_dof: int = 0
        self.f_acc_attractor: float = 0.0
        self.f_acc: float = 0.0
        self.tau_mc: float = 1.0
        self.alpha_mc: float = 0.0

        self.rho_vortex_profile = np.zeros(self.num_layers, dtype=np.float32)
        self.rho_0_sys: float = 0.0
        self.plateau_list: List[int] = []
        self.plateau_start: int = 0
        self.plateau_end: int = 0
        self.fresnel_r_in: float = 0.0
        self.fresnel_r_out: float = 0.0

        self.omega_b: float = 0.0
        self.v_inertial: Optional[torch.Tensor] = None
        self.j_plus_1e_cached: Optional[torch.Tensor] = None
        self.last_helicity: float = 0.0
        self.is_helical_lock: bool = False
        self._is_tuple_out: Optional[bool] = None
        self._has_mlp_split: bool = False
        self.phase_counts: Dict[str, int] = {"+1e": 0, "0e": 0, "-1e": 0}

        self.detach()
        self._install_hooks()

    @staticmethod
    def _discover_tower(model: nn.Module) -> nn.ModuleList:
        candidates = [
            m for m in model.modules() if isinstance(m, nn.ModuleList) and len(m) > 0
        ]
        if not candidates:
            raise ValueError("No transformer layer tower found.")
        return max(candidates, key=len)

    def detach(self) -> None:
        for layer in self.layers:
            if hasattr(layer, "_ihfm_orig_forward"):
                layer.forward = layer._ihfm_orig_forward
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and hasattr(mlp, "_ihfm_orig_mlp"):
                mlp.forward = mlp._ihfm_orig_mlp

    def _prune_inactive_hooks(self) -> None:
        active_set = set(self.plateau_list) | {
            0,
            max(0, self.plateau_start - 1),
            self.num_layers - 1,
        }
        for idx, layer in enumerate(self.layers):
            if idx not in active_set:
                if hasattr(layer, "_ihfm_orig_forward"):
                    layer.forward = layer._ihfm_orig_forward
                mlp = getattr(layer, "mlp", None)
                if mlp is not None and hasattr(mlp, "_ihfm_orig_mlp"):
                    mlp.forward = mlp._ihfm_orig_mlp

    @torch.no_grad()
    def _derive_dimension_from_shear_modes(self, wave_packet: torch.Tensor) -> int:
        flat_wave = wave_packet.float().reshape(-1, wave_packet.size(-1))
        if flat_wave.size(0) < 2:
            flat_wave = torch.cat(
                [flat_wave, torch.roll(flat_wave, shifts=1, dims=-1)], dim=0
            )
        _, _, vh = torch.linalg.svd(
            flat_wave - flat_wave.mean(dim=0, keepdim=True), full_matrices=False
        )
        proj = flat_wave @ vh[:2].T
        grad_p = proj[1:] - proj[:-1]
        pi_plus = float((grad_p[:, 0] ** 2 - grad_p[:, 1] ** 2).abs().mean())
        pi_cross = float((2.0 * grad_p[:, 0] * grad_p[:, 1]).abs().mean())
        active_modes = int(pi_plus > 0.0) + int(pi_cross > 0.0)
        self.n_rad_modes = active_modes
        return int((1 + math.isqrt(1 + 8 * (active_modes + 1))) // 2)

    @torch.no_grad()
    def _crystallize_universe_at_l0(self, wave_packet: torch.Tensor) -> None:
        self.D = self._derive_dimension_from_shear_modes(wave_packet)
        self.n_tensor_modes = 1 + self.D + (self.D ** 2)
        self.sin2_theta_w = self.D / self.n_tensor_modes
        self.cos2_theta_w = (1 + self.D ** 2) / self.n_tensor_modes
        self.shell_cycle = 2 * self.D + 1
        self.shear_dof = (self.D * (self.D + 1)) // 2 - 1
        self.f_acc_attractor = 1.0 / (4.0 * math.pi * self.shear_dof)

        layer_nodes, layer_rho = [], []
        for layer in self.layers:
            weights = [p.detach().float() for p in layer.parameters() if p.ndim >= 2]
            layer_nodes.append(sum(w.numel() for w in weights))
            if not weights:
                layer_rho.append(1.0)
                continue
            rho_sum = sum(
                float(torch.linalg.vector_norm(w) / math.sqrt(w.numel()))
                for w in weights
            )
            layer_rho.append(rho_sum / len(weights))

        self.f_acc = (layer_nodes[0] + layer_nodes[-1]) / max(1, sum(layer_nodes))
        self._evolve_f_acc(step=False)

        raw_rho = np.array(layer_rho, dtype=np.float32)
        profile = np.zeros_like(raw_rho)
        profile[0] = raw_rho[0]
        for l in range(1, self.num_layers):
            profile[l] = (1.0 - self.alpha_mc) * profile[l - 1] + self.alpha_mc * raw_rho[l]
        self.rho_vortex_profile = profile

        geom_mean = float(np.exp(np.mean(np.log(np.maximum(profile, 1e-12)))))
        self.rho_0_sys = geom_mean * (1.0 - math.sqrt(self.sin2_theta_w))

        mem_in_depth = max(1, int(round(self.num_layers * self.sin2_theta_w)))
        width = max(2, int(round(self.num_layers * self.sin2_theta_w)))
        min_l = (
            int(np.argmin(profile[mem_in_depth:-1])) + mem_in_depth
            if self.num_layers > mem_in_depth + 2
            else 1
        )
        start = max(mem_in_depth, min(self.num_layers - 1 - width, min_l - width // 2))
        cand_list = list(range(start, start + width))

        z_in_0, z_in_1 = (
            float(profile[max(0, cand_list[0] - 1)]),
            float(profile[cand_list[0]]),
        )
        z_out_0, z_out_1 = (
            float(profile[cand_list[-1]]),
            float(profile[min(self.num_layers - 1, cand_list[-1] + 1)]),
        )
        self.fresnel_r_in = ((z_in_1 - z_in_0) / max(1e-8, z_in_1 + z_in_0)) ** 2
        self.fresnel_r_out = ((z_out_1 - z_out_0) / max(1e-8, z_out_1 + z_out_0)) ** 2

        if len(cand_list) > 2 and self.fresnel_r_in > (self.sin2_theta_w * self.f_acc):
            cand_list = cand_list[1:]
        if len(cand_list) > 2 and self.fresnel_r_out > (self.sin2_theta_w * self.f_acc):
            cand_list = cand_list[:-1]

        self.plateau_list = cand_list
        self.plateau_start = self.plateau_list[0]
        self.plateau_end = self.plateau_list[-1]
        self._is_crystallized = True

    def _evolve_f_acc(self, step: bool = True) -> None:
        if step:
            gamma_rec = math.sqrt(self.f_acc_attractor)
            self.f_acc += gamma_rec * (self.f_acc_attractor - self.f_acc)
        self.tau_mc = 1.0 / math.sqrt(max(1e-12, self.f_acc))
        self.alpha_mc = 1.0 - math.exp(-1.0 / self.tau_mc)

    @torch.no_grad()
    def _compute_beltrami_helicity(self, h: torch.Tensor) -> float:
        if h.size(1) < 3:
            return 0.0
        hf = h.float()[0]
        _, _, vh = torch.linalg.svd(
            hf - hf.mean(dim=0, keepdim=True), full_matrices=False
        )
        phi_3d = hf @ vh[: self.D].T
        d_phi = phi_3d[1:] - phi_3d[:-1]
        phi_mid = 0.5 * (phi_3d[1:] + phi_3d[:-1])
        curl_3d = torch.stack(
            [
                d_phi[:, 2] - d_phi[:, 1],
                d_phi[:, 0] - d_phi[:, 2],
                d_phi[:, 1] - d_phi[:, 0],
            ],
            dim=-1,
        )
        dot_abs = (phi_mid * curl_3d).sum(dim=-1).abs()
        denom = (
            torch.linalg.vector_norm(phi_mid, dim=-1)
            * torch.linalg.vector_norm(curl_3d, dim=-1)
            + 1e-8
        )
        return float((dot_abs / denom).mean().item())
    def _install_hooks(self) -> None:
        self._has_mlp_split = all(
            getattr(l, "mlp", None) is not None for l in self.layers
        )

        for idx, layer in enumerate(self.layers):
            if not hasattr(layer, "_ihfm_orig_forward"):
                layer._ihfm_orig_forward = layer.forward
            orig_fn = layer._ihfm_orig_forward

            if self._has_mlp_split:
                mlp_mod = layer.mlp
                if not hasattr(mlp_mod, "_ihfm_orig_mlp"):
                    mlp_mod._ihfm_orig_mlp = mlp_mod.forward

                def make_final_mlp(l_idx: int, mlp_fn):
                    def wrapped_mlp(x: torch.Tensor, *args, **kwargs):
                        if not self.enabled or not self._is_crystallized:
                            return mlp_fn(x, *args, **kwargs)

                        if l_idx == self.plateau_start - 1:
                            y_in = mlp_fn(x, *args, **kwargs)
                            with torch.no_grad():
                                if y_in.size(1) > 1:
                                    v_mean = y_in.mean(dim=1, keepdim=True)
                                    self.v_inertial = v_mean.detach()
                                    self.j_plus_1e_cached = (
                                        (self.f_acc / self.D)
                                        * (v_mean + torch.roll(v_mean, shifts=1, dims=-1))
                                    ).detach()
                                    self.last_helicity = self._compute_beltrami_helicity(
                                        y_in
                                    )
                                    eff_screen = (
                                        max(0.5, 1.0 - self.omega_b)
                                        * self.cos2_theta_w
                                    )
                                    self.is_helical_lock = (
                                        self.last_helicity / eff_screen
                                    ) >= (self.sin2_theta_w * math.sqrt(self.D))
                                else:
                                    mem_w = self.cos2_theta_w
                                    if (
                                        self.v_inertial is not None
                                        and self.v_inertial.shape == y_in.shape
                                    ):
                                        v_new = (1.0 - mem_w) * y_in + mem_w * self.v_inertial
                                    else:
                                        v_new = y_in
                                    self.v_inertial = v_new.detach()
                                    self.j_plus_1e_cached = (
                                        (self.f_acc / self.D)
                                        * (v_new + torch.roll(v_new, shifts=1, dims=-1))
                                    ).detach()
                            return y_in

                        if l_idx in self.plateau_list:
                            rel_pos = l_idx - self.plateau_start
                            if (
                                self.is_helical_lock
                                or (rel_pos + 1) % self.shell_cycle == 0
                            ):
                                self.phase_counts["0e"] += x.size(1)
                                return mlp_fn(x, *args, **kwargs)

                            self.phase_counts["+1e"] += x.size(1)
                            if self.j_plus_1e_cached is not None:
                                return self.j_plus_1e_cached.expand_as(x)
                            return torch.zeros_like(x)

                        return mlp_fn(x, *args, **kwargs)

                    return wrapped_mlp

                mlp_mod.forward = make_final_mlp(idx, mlp_mod._ihfm_orig_mlp)

            def make_final_layer(l_idx: int, fn):
                def wrapped_forward(hidden_states: torch.Tensor, *args, **kwargs):
                    if not self.enabled:
                        return fn(hidden_states, *args, **kwargs)

                    if l_idx == 0 and not self._is_crystallized:
                        self._crystallize_universe_at_l0(hidden_states)
                        self._prune_inactive_hooks()

                    if l_idx == 0:
                        self.v_inertial = None
                        self.j_plus_1e_cached = None
                        self._evolve_f_acc(step=True)

                    if self._is_crystallized and not self._has_mlp_split:
                        if l_idx == self.plateau_start - 1:
                            out_in = fn(hidden_states, *args, **kwargs)
                            t_in = out_in[0] if isinstance(out_in, tuple) else out_in
                            with torch.no_grad():
                                delta_in = t_in - hidden_states
                                self.v_inertial = delta_in.detach()
                                self.j_plus_1e_cached = (
                                    (self.f_acc / self.D)
                                    * (
                                        delta_in
                                        + torch.roll(delta_in, shifts=1, dims=-1)
                                    )
                                ).detach()
                            return out_in

                        if l_idx in self.plateau_list:
                            rel_pos = l_idx - self.plateau_start
                            if (rel_pos + 1) % self.shell_cycle == 0:
                                self.phase_counts["0e"] += hidden_states.size(1)
                                return fn(hidden_states, *args, **kwargs)

                            self.phase_counts["+1e"] += hidden_states.size(1)
                            drift = (
                                self.j_plus_1e_cached
                                if (
                                    self.j_plus_1e_cached is not None
                                    and self.j_plus_1e_cached.shape
                                    == hidden_states.shape
                                )
                                else 0.0
                            )
                            h_next = hidden_states + drift
                            return (h_next,) if self._is_tuple_out else h_next

                    out = fn(hidden_states, *args, **kwargs)
                    if self._is_tuple_out is None:
                        self._is_tuple_out = isinstance(out, tuple)
                    out_tensor = out[0] if isinstance(out, tuple) else out

                    if l_idx == 0:
                        with torch.no_grad():
                            c_sound = float(
                                torch.linalg.vector_norm(
                                    out_tensor.float() - hidden_states.float()
                                )
                                / (
                                    torch.linalg.vector_norm(hidden_states.float())
                                    + 1e-8
                                )
                            )
                            log_cs = math.log1p(c_sound)
                            self.omega_b = log_cs / (1.0 + log_cs)

                    if l_idx == self.num_layers - 1:
                        self.v_inertial = None
                        self.j_plus_1e_cached = None

                    return out

                return wrapped_forward

            layer.forward = make_final_layer(idx, orig_fn)
