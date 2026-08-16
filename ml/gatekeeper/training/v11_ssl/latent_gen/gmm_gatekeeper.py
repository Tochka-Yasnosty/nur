"""GMM-based one-class anomaly detector for v11 SSL pipeline.
Adapted from BrainCT_gatekiper/latent_gen/gmm_general.py and ood_model.py.
"""
import os

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.distributions import MultivariateNormal


# ─────────────────────────── Gaussian component ───────────────────────────────

class _GaussModel(nn.Module):
    def __init__(self, mu: torch.Tensor, cov: torch.Tensor, reg_cov: float = 0.001):
        super().__init__()
        self.mu = nn.Parameter(mu)
        self._cov = nn.Parameter(cov)
        self.d = mu.shape[0]
        self.reg_cov = reg_cov
        self._dist = None

    def _init_dist(self):
        self._dist = MultivariateNormal(self.mu, self._cov)

    def to(self, *args, **kwargs):
        result = super().to(*args, **kwargs)
        result._dist = None  # force reinit after device move
        return result

    def log_prob(self, x: torch.Tensor, k_means: bool = False) -> torch.Tensor:
        if k_means:
            cov = torch.eye(self.d, device=x.device)
            return MultivariateNormal(self.mu, cov).log_prob(x)
        if self._dist is None:
            self._init_dist()
        return self._dist.log_prob(x)


def _rand_gauss(n_dims: int) -> _GaussModel:
    mu = torch.rand(n_dims)
    cov = torch.eye(n_dims)
    return _GaussModel(mu, cov)


# ─────────────────────────── Gaussian Mixture Model ───────────────────────────

class GMM(nn.Module):
    """EM-trained Gaussian Mixture Model for density estimation in latent space."""

    def __init__(self, n_components: int, n_dims: int, reg_cov: float = 1e-2):
        super().__init__()
        self.n_components = n_components
        self.pis = nn.Parameter(torch.ones(n_components) / n_components)
        self.gms = nn.ModuleList(_rand_gauss(n_dims) for _ in range(n_components))
        self.register_buffer("reg_cov", torch.eye(n_dims) * reg_cov)
        self.register_buffer("in_means", torch.zeros(1, n_dims))
        self.register_buffer("in_stds", torch.ones(1, n_dims))

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.in_means) / self.in_stds

    def _e_step(self, x: torch.Tensor, k_means: bool = False) -> torch.Tensor:
        with torch.no_grad():
            x = self._normalize(x)
            ws_log = torch.zeros(x.shape[0], self.n_components, device=x.device)
            for i, gm in enumerate(self.gms):
                ws_log[:, i] = gm.log_prob(x, k_means=k_means) + torch.log(self.pis[i].abs() + 1e-10)
            return F.softmax(ws_log, dim=1)

    def _m_step(self, x: torch.Tensor, ws: torch.Tensor, k_means: bool = False):
        with torch.no_grad():
            x = self._normalize(x)
            for i, gm in enumerate(self.gms):
                pi_sum = ws[:, i].sum()
                pi_new = pi_sum / x.shape[0]
                mu_new = (ws[:, i, None] / (pi_sum + 1e-10) * x).sum(dim=0)
                x_m = (x - mu_new[None, :]) * ws[:, i, None]
                if k_means:
                    cov_new = torch.eye(x.shape[1], device=x.device)
                else:
                    cov_new = (x_m.T @ x_m) / (pi_sum + 1e-10) + self.reg_cov.to(x.device)
                gm.mu.data = mu_new
                gm._cov.data = cov_new
                gm._dist = None  # invalidate cached distribution
                self.pis.data[i] = pi_new

    def _fit_loop(self, x: torch.Tensor, convergence_limit: float, max_iter: int, k_means: bool):
        log_p = float(self.log_prob(x, k_means=k_means).mean().detach())
        with torch.no_grad():
            for _ in range(max_iter):
                ws = self._e_step(x, k_means=k_means)
                self._m_step(x, ws, k_means=k_means)
                log_p_new = float(self.log_prob(x, k_means=k_means).mean().detach())
                if abs(log_p_new - log_p) < convergence_limit:
                    break
                log_p = log_p_new

    def fit(self, x: torch.Tensor, convergence_limit: float = 1e-2, max_iter: int = 1000):
        self.in_means[:] = x.mean(dim=0, keepdim=True)
        self.in_stds[:] = x.std(dim=0, keepdim=True) + 1e-5
        self._fit_loop(x, convergence_limit, max_iter, k_means=True)
        self._fit_loop(x, convergence_limit, max_iter, k_means=False)

    def log_prob(self, x: torch.Tensor, k_means: bool = False) -> torch.Tensor:
        x = self._normalize(x)
        pis = self.pis.abs() + 1e-10
        ws = torch.zeros(x.shape[0], self.n_components, device=x.device)
        for i, gm in enumerate(self.gms):
            ws[:, i] = gm.log_prob(x, k_means=k_means) + torch.log(pis[i])
        return torch.logsumexp(ws, dim=1)

    def score_samples(self, x: torch.Tensor) -> torch.Tensor:
        return self.log_prob(x, k_means=False)

    def get_scores(self, x: torch.Tensor) -> torch.Tensor:
        return -self.score_samples(x)


# ─────────────────────── One-class OOD wrapper ────────────────────────────────

class GaussianMixtureOOD:
    """One-class anomaly detector based on GMM density estimation.

    Higher score = more anomalous.
    """

    def __init__(self, n_components: int = 1, n_features: int = 512, reg_cov: float = 1e-2, **_):
        self.n_components = n_components
        self.n_features = n_features
        self.name = f"GMM {n_components} Comp"
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model = GMM(n_components=n_components, n_dims=n_features, reg_cov=reg_cov).to(self.device)
        self.threshold = None

    def fit(self, x_train: np.ndarray):
        """Fit on healthy training latents (label=0)."""
        x_t = torch.tensor(x_train, dtype=torch.float32).to(self.device)
        self.model.fit(x_t)

    def get_score(self, x: np.ndarray) -> np.ndarray:
        """Returns anomaly scores (higher = more anomalous)."""
        x_t = torch.tensor(x, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            return self.model.get_scores(x_t).cpu().numpy()

    def save_model(self, save_path: str, filename: str = "finalized_model.sav"):
        os.makedirs(save_path, exist_ok=True)
        joblib.dump(self, os.path.join(save_path, filename))

    @staticmethod
    def load_model(save_path: str, filename: str = "finalized_model.sav") -> "GaussianMixtureOOD":
        return joblib.load(os.path.join(save_path, filename))


# ─────────────────────── Threshold persistence ────────────────────────────────

def save_gatekeeper_threshold(
    model: GaussianMixtureOOD,
    x_val_healthy: np.ndarray,
    save_path: str,
    target_specificity: float = 0.95,
) -> dict:
    """Compute and save threshold so that target_specificity of healthy val samples pass."""
    scores = model.get_score(x_val_healthy)
    threshold = float(np.quantile(scores, target_specificity))
    false_reject_rate = float(np.mean(scores > threshold))
    payload = {
        "threshold": threshold,
        "target_specificity": float(target_specificity),
        "estimated_false_reject_rate_on_validation_healthy": false_reject_rate,
        "decision_rule": "pass_if_score_less_or_equal_threshold",
        "n_val_healthy": int(len(x_val_healthy)),
    }
    os.makedirs(save_path, exist_ok=True)
    with open(os.path.join(save_path, "gatekeeper_threshold.yaml"), "w") as f:
        yaml.safe_dump(payload, f)
    return payload


def load_gatekeeper_threshold(model_dir: str) -> dict:
    with open(os.path.join(model_dir, "gatekeeper_threshold.yaml")) as f:
        return yaml.safe_load(f)


MODEL_CONFIGS = [
    {"n_components": 1},
    {"n_components": 2},
    {"n_components": 4},
    {"n_components": 8},
]
