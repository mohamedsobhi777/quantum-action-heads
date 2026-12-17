import torch


def gaussian_kernel(x: torch.Tensor, y: torch.Tensor, sigmas: tuple[float, ...]) -> torch.Tensor:
    d2 = torch.cdist(x, y).pow(2)
    return sum(torch.exp(-d2 / (2 * s**2)) for s in sigmas)


def joint_mmd2(obs: torch.Tensor, model_probs: torch.Tensor, data_act: torch.Tensor,
               table: torch.Tensor, k_tt: torch.Tensor, obs_sigma: float,
               act_sigmas: tuple[float, ...]) -> torch.Tensor:
    """Exact MMD² between P(a|o) and data at shared observations, with k = k_obs * k_act."""
    k_obs = gaussian_kernel(obs, obs, (obs_sigma,))
    model_model = model_probs @ k_tt @ model_probs.T
    model_data = model_probs @ gaussian_kernel(table, data_act, act_sigmas)
    data_data = gaussian_kernel(data_act, data_act, act_sigmas)
    return (k_obs * (model_model - 2 * model_data + data_data)).mean()
