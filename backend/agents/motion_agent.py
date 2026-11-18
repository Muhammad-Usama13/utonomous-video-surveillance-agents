"""
agents/motion_agent.py – SEA-RAFT optical flow on GPU (RTX 30xx/40xx + CUDA 12).

SEA-RAFT (Simple, Efficient, Accurate RAFT) — ECCV 2024 Best Paper Award Candidate.
  • 22.9% lower endpoint error than RAFT on Spring benchmark
  • 2.3× faster than RAFT with competitive accuracy
  • Mixture-of-Laplace loss: also outputs per-pixel uncertainty maps
  • Rigid-motion pre-training: generalises to unseen surveillance cameras
  • HuggingFace weights: auto-downloaded on first run (~100 MB)

Paper  : https://arxiv.org/abs/2405.14793
GitHub : https://github.com/princeton-vl/SEA-RAFT

Fallback chain:
  SEA-RAFT (CUDA/FP16) → SEA-RAFT (CPU/FP32) → Farneback (CPU)
"""
from __future__ import annotations
import os
import sys
import json
import tempfile
import subprocess
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path

# ── Torch ──────────────────────────────────────────────────────────────────────
try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ── Device ─────────────────────────────────────────────────────────────────────
if TORCH_AVAILABLE and torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print(f"[MotionAgent] CUDA device: {torch.cuda.get_device_name(0)}")
else:
    DEVICE = torch.device("cpu")

# ── SEA-RAFT availability ──────────────────────────────────────────────────────
# Import patterns in SEA-RAFT source (confirmed from grep):
#   raft.py     : from update import X  |  from corr import X
#                 from extractor import X  |  from layer import X
#                 from utils.utils import X
#   update.py   : from layer import X
#   extractor.py: from layer import X
#   corr.py     : from utils.utils import X
#
# Strategy: register every module under its short name in sys.modules
# AND register utils/ as a package so `from utils.utils import` resolves.

SEA_RAFT_AVAILABLE = False
_SEA_RAFT_MODEL    = None
_SEA_RAFT_ROOT     = Path(__file__).parent.parent / "sea_raft"

try:
    if _SEA_RAFT_ROOT.exists():
        import importlib.util
        import types

        def _reg(short_name: str, file_path: Path) -> types.ModuleType:
            """Load a file and register it under `short_name` in sys.modules."""
            spec = importlib.util.spec_from_file_location(short_name, file_path)
            mod  = importlib.util.module_from_spec(spec)
            sys.modules[short_name] = mod          # register BEFORE exec
            spec.loader.exec_module(mod)
            return mod

        core_dir  = _SEA_RAFT_ROOT / "core"
        utils_dir = core_dir / "utils"

        # 1. Register utils/ as a package so `from utils.utils import` works
        utils_pkg = types.ModuleType("utils")
        utils_pkg.__path__    = [str(utils_dir)]
        utils_pkg.__package__ = "utils"
        sys.modules["utils"] = utils_pkg

        # 2. Register utils.utils submodule (coords_grid, bilinear_sampler, InputPadder)
        utils_py = utils_dir / "utils.py"
        if not utils_py.exists():
            raise FileNotFoundError(f"Missing: {utils_py}")
        _reg("utils.utils", utils_py)
        # Also attach as attribute on the package so `utils.utils.X` works
        utils_pkg.utils = sys.modules["utils.utils"]

        # 3. Register core modules in dependency order
        # (layer has no internal deps, so goes first)
        _reg("layer",     core_dir / "layer.py")
        _reg("extractor", core_dir / "extractor.py")
        _reg("corr",      core_dir / "corr.py")
        _reg("update",    core_dir / "update.py")
        _sea_raft_mod   = _reg("raft", core_dir / "raft.py")

        _SEA_RAFT_MODEL    = _sea_raft_mod.RAFT
        SEA_RAFT_AVAILABLE = True
        print("[MotionAgent] SEA-RAFT modules loaded ✓")
    else:
        print(f"[MotionAgent] sea_raft/ not found at {_SEA_RAFT_ROOT}")
        print("  Run: git clone --depth=1 https://github.com/princeton-vl/SEA-RAFT.git backend/sea_raft")
except Exception as _e:
    print(f"[MotionAgent] SEA-RAFT load failed: {_e}")
    import traceback; traceback.print_exc()

# HuggingFace hub for weight download
try:
    from huggingface_hub import hf_hub_download
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False


# ── SEA-RAFT HuggingFace model IDs ────────────────────────────────────────────
# Model sizes — M is the sweet spot for surveillance (fast + accurate)
_HF_MODELS = {
    "M": ("Yarimasune/SEA-RAFT", "Tartan-C-T-TSKH-spring540x960-M.pth"),
    "L": ("Yarimasune/SEA-RAFT", "Tartan-C-T-TSKH-spring540x960-M.pth"),
    "S": ("Yarimasune/SEA-RAFT", "Tartan-C-T-TSKH-spring540x960-S.pth"),
}
_HF_CONFIGS = {
    "M": "config/eval/spring-M.json",
    "L": "config/eval/spring-L.json",
    "S": "config/eval/spring-S.json",
}


@dataclass
class MotionResult:
    frame_idx: int
    mean_magnitude: float = 0.0      # Maintained for backward compatibility (stores q_t)
    flow_kinetic_index: float = 0.0  # Canonical frame kinetic index q_t = Q_{0.75}(V_t)
    max_magnitude: float = 0.0
    dominant_direction: str = "none"
    motion_map: Optional[np.ndarray] = None      # HSV-coloured flow visualisation
    uncertainty_map: Optional[np.ndarray] = None # SEA-RAFT uncertainty visualisation
    mean_uncertainty: float = 0.0                # Normalized epistemic damping deficit \bar{u}_t \in [0, 1]
    mean_epistemic_reliability: float = 1.0      # Mean reliability R_t \in (0, 1]
    flow_entropy: float = 0.0                    # Active-region directional entropy H_theta \in [0, 1]
    sudden_motion: bool = False
    motion_regions: list = field(default_factory=list)
    backend: str = "none"                        # "sea_raft" | "farneback"
    magnitude_map: Optional[np.ndarray] = None         # Raw ||F_t||_2 (H, W) float32
    damped_magnitude_map: Optional[np.ndarray] = None  # Epistemic-damped R_t * ||F_t||_2 (H, W) float32
    reliability_map: Optional[np.ndarray] = None       # Per-pixel reliability R_t (H, W) float32
    sigma_mol_map: Optional[np.ndarray] = None         # Per-pixel Mixture-of-Laplace std (H, W) float32
    entropy_map: Optional[np.ndarray] = None           # Per-pixel normalized directional entropy (H, W) float32


class MotionAgent:
    """
    GPU-accelerated motion analysis using SEA-RAFT optical flow with
    Mixture-of-Laplace (MoL) epistemic reliability weighting and directional
    flow entropy.

    SEA-RAFT outputs:
      - Dense (H, W, 2) flow field  — dx/dy per pixel
      - Dense (H, W, 4) info tensor — Mixture-of-Laplace logits & log-scales
        from which predictive std sigma_MoL(x, y) and reliability R_t(x, y)
        are derived analytically.
    """

    SUDDEN_MOTION_STD_FACTOR = 2.5
    HISTORY_LEN  = 30
    GRID_SIZE    = 4
    # Reference SEA-RAFT Spring aspect; actual inference adapts per stream up to flow_max_width
    INPUT_H      = 540
    INPUT_W      = 960
    MODEL_SIZE   = "M"
    LAPLACE_BASE_STD = float(np.sqrt(2.0))  # Irreducible baseline std when log_b = var_min = 0

    def __init__(
        self,
        epsilon: float = 0.5,
        iters: int = 4,
        flow_max_width: int = 640,
        use_epistemic_damping: bool = True,
        use_flow_entropy: bool = True,
        tau_unc: float = 4.0,
        lambda_vel: float = 0.25,
        var_min: float = 0.0,
        var_max: float = 10.0,
        force_farneback: bool = False,
    ):
        self.epsilon               = float(epsilon)
        self.iters                 = int(iters)
        self.flow_max_width        = int(flow_max_width)
        self.use_epistemic_damping = bool(use_epistemic_damping)
        self.use_flow_entropy      = bool(use_flow_entropy)
        self.tau_unc               = max(float(tau_unc), 1e-6)
        self.lambda_vel            = float(lambda_vel)
        self.var_min               = float(var_min)
        self.var_max               = float(var_max)
        self.force_farneback       = bool(force_farneback)

        self._model       = None
        self._prev_tensor = None
        self._prev_gray   = None        # Farneback fallback
        self._magnitude_history: list[float] = []
        self._backend     = "none"
        if self.force_farneback:
            self._backend = "farneback"
        else:
            self._load_sea_raft()

    # ── Model loading ──────────────────────────────────────────────────────────

    def _load_sea_raft(self):
        """Try to load SEA-RAFT. Falls back to Farneback on any failure."""
        if not TORCH_AVAILABLE:
            print("[MotionAgent] PyTorch not found — using Farneback.")
            self._backend = "farneback"
            return

        if not SEA_RAFT_AVAILABLE or _SEA_RAFT_MODEL is None:
            print("[MotionAgent] SEA-RAFT not available — using Farneback.")
            self._backend = "farneback"
            return

        if not HF_AVAILABLE:
            print("[MotionAgent] huggingface-hub not installed — using Farneback.")
            print("  Run:  pip install huggingface-hub")
            self._backend = "farneback"
            return

        try:
            self._model = self._download_and_load()
            self._backend = "sea_raft"
            print(f"[MotionAgent] SEA-RAFT-{self.MODEL_SIZE} ready on {DEVICE} (FP32 ✓)")
        except Exception as e:
            import traceback
            print(f"[MotionAgent] SEA-RAFT load failed: {e}")
            traceback.print_exc()
            print("[MotionAgent] Falling back to Farneback.")
            self._backend = "farneback"

    def _download_and_load(self):
        """Download SEA-RAFT weights - checks local cache first, then HuggingFace."""
        cfg_path      = _SEA_RAFT_ROOT / _HF_CONFIGS[self.MODEL_SIZE]
        cache_dir     = Path.home() / ".cache" / "sea_raft"
        local_weight  = cache_dir / f"sea_raft_{self.MODEL_SIZE}.pth"
        manual_weight = _SEA_RAFT_ROOT / "models" / f"Tartan-C-T-TSKH-spring540x960-{self.MODEL_SIZE}.pth"

        weights_path = None
        if local_weight.exists():
            weights_path = str(local_weight)
            print(f"[MotionAgent] Using cached weights: {local_weight.name}")
        elif manual_weight.exists():
            weights_path = str(manual_weight)
            print(f"[MotionAgent] Using manual weights: {manual_weight.name}")
        elif HF_AVAILABLE:
            print(f"[MotionAgent] Downloading SEA-RAFT-{self.MODEL_SIZE} from HuggingFace...")
            cache_dir.mkdir(parents=True, exist_ok=True)
            try:
                repo_id, hf_filename = _HF_MODELS[self.MODEL_SIZE]
                hf_path = hf_hub_download(
                    repo_id=repo_id,
                    filename=hf_filename,
                    cache_dir=str(cache_dir),
                )
                import shutil as _sh
                _sh.copy2(hf_path, str(local_weight))
                weights_path = str(local_weight)
                print(f"[MotionAgent] Cached to: {local_weight}")
            except Exception as e:
                raise RuntimeError(
                    f"HuggingFace download failed: {e}\n"
                    f"Manual fix: download from\n"
                    f"  https://drive.google.com/drive/folders/1YLovlvUW94vciWvTyLf-p3uWscbOQRWW\n"
                    f"Save as: {manual_weight}"
                )
        else:
            raise RuntimeError("No weights found and huggingface-hub not available.")

        with open(cfg_path) as f:
            cfg_dict = json.load(f)

        # SEA-RAFT's RAFT.__init__ uses attribute access (args.pretrain, args.dim etc.)
        # json.load gives a plain dict — convert to argparse.Namespace
        import argparse
        cfg = argparse.Namespace(**cfg_dict)

        model = _SEA_RAFT_MODEL(cfg)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            checkpoint = torch.load(weights_path, map_location="cpu")

        # Checkpoint is a flat OrderedDict of tensors — use directly
        if isinstance(checkpoint, dict):
            # Check if it's already a flat state dict (values are tensors)
            first_vals = list(checkpoint.values())[:3]
            if all(isinstance(v, torch.Tensor) for v in first_vals):
                state = checkpoint
            elif "model" in checkpoint:
                state = checkpoint["model"]
            elif "state_dict" in checkpoint:
                state = checkpoint["state_dict"]
            else:
                # Find first dict value with many keys (likely the state dict)
                state = next(
                    (v for v in checkpoint.values()
                     if isinstance(v, dict) and len(v) > 10),
                    checkpoint
                )
        else:
            state = checkpoint

        # Strip DataParallel "module." prefix if present
        state = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
        model.to(DEVICE)
        model.eval()
        return model

    def reset(self):
        self._prev_tensor = None
        self._prev_gray   = None
        self._magnitude_history.clear()

    def analyse(self, frame: np.ndarray, frame_idx: int, compute_vis: bool = True) -> MotionResult:
        if self._backend == "sea_raft":
            result = self._sea_raft_analyse(frame, frame_idx, compute_vis=compute_vis)
            if frame_idx <= 30 and result.mean_magnitude > 0:
                print(f"[MotionAgent] SEA-RAFT frame={frame_idx} "
                      f"mean={result.mean_magnitude:.4f} max={result.max_magnitude:.4f}")
            return result
        return self._farneback_analyse(frame, frame_idx, compute_vis=compute_vis)

    analyze = analyse

    # ── Mixture-of-Laplace uncertainty mathematics ─────────────────────────────

    @staticmethod
    def compute_mol_uncertainty(
        info_tensor: np.ndarray | torch.Tensor,
        var_min: float = 0.0,
        var_max: float = 10.0,
        tau_unc: float = 8.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Mixture-of-Laplace std sigma_MoL(x,y) and epistemic reliability R(x,y).

        SEA-RAFT predicts 4 info channels:
          ch 0..1: unnormalized mixture logits (w_1, w_2)
          ch 2..3: raw Laplace log-scales (log b_1, log b_2)
        For two zero-mean Laplace components with weights pi_c = softmax(w)_c and
        scales b_c = exp(clamp(raw_b_c, var_min, var_max)), the mixture variance is
          Var(x, y) = 2 * sum_{c=1}^2 pi_c(x, y) * b_c(x, y)^2,
          sigma_MoL(x, y) = sqrt(Var(x, y)).
        When log_b = var_min = 0, sigma_MoL equals sqrt(2). Excess epistemic
        uncertainty above sqrt(2) induces exponential damping:
          R(x, y) = exp(-max(0, sigma_MoL(x, y) - sqrt(2)) / tau_unc).
        """
        if TORCH_AVAILABLE and isinstance(info_tensor, torch.Tensor):
            arr = info_tensor.detach().cpu().float()
            while arr.dim() > 3:
                arr = arr.squeeze(0)
            info_np = arr.numpy()
        else:
            info_np = np.asarray(info_tensor, dtype=np.float32)
            while info_np.ndim > 3:
                info_np = info_np.squeeze(0)

        # Expect (C, H, W)
        if info_np.shape[0] < 4:
            # Fallback if a custom checkpoint returns single-channel uncertainty
            sigma = np.maximum(np.nan_to_num(info_np[0], nan=0.0), 0.0).astype(np.float32)
            excess = np.maximum(0.0, sigma - float(np.sqrt(2.0)))
            rel = np.exp(-excess / max(tau_unc, 1e-6)).astype(np.float32)
            return sigma, rel

        raw_w = np.nan_to_num(info_np[:2], nan=0.0, posinf=20.0, neginf=-20.0)
        raw_w_shifted = raw_w - np.max(raw_w, axis=0, keepdims=True)
        exp_w = np.exp(raw_w_shifted)
        pi = exp_w / (np.sum(exp_w, axis=0, keepdims=True) + 1e-12)

        raw_b = np.clip(np.nan_to_num(info_np[2:4], nan=var_min), var_min, var_max)
        b = np.exp(raw_b)
        mol_var = 2.0 * np.sum(pi * (b ** 2), axis=0)
        sigma_mol = np.sqrt(np.maximum(mol_var, 0.0)).astype(np.float32)

        excess = np.maximum(0.0, sigma_mol - float(np.sqrt(2.0)))
        reliability = np.exp(-excess / max(tau_unc, 1e-6)).astype(np.float32)
        return sigma_mol, reliability

    def _infer_dimensions(self, orig_h: int, orig_w: int) -> tuple[int, int]:
        """Compute aspect-preserving (infer_h, infer_w) divisible by 8 within flow_max_width."""
        if self.flow_max_width > 0 and orig_w > self.flow_max_width:
            scale = self.flow_max_width / float(orig_w)
        else:
            scale = 1.0
        infer_w = max(64, int(round(orig_w * scale / 8.0)) * 8)
        infer_h = max(64, int(round(orig_h * scale / 8.0)) * 8)
        return infer_h, infer_w

    # ── SEA-RAFT inference ─────────────────────────────────────────────────────

    def _sea_raft_analyse(self, frame: np.ndarray, frame_idx: int, compute_vis: bool = True) -> MotionResult:
        orig_h, orig_w = frame.shape[:2]
        infer_h, infer_w = self._infer_dimensions(orig_h, orig_w)
        tensor = self._frame_to_tensor(frame, infer_h, infer_w)

        if self._prev_tensor is None or self._prev_tensor.shape != tensor.shape:
            self._prev_tensor = tensor
            return MotionResult(frame_idx=frame_idx, backend="sea_raft")

        with torch.no_grad():
            output = self._model(self._prev_tensor, tensor, iters=self.iters, test_mode=True)

        self._prev_tensor = tensor

        flow_raw = None
        info_raw = None

        if isinstance(output, dict):
            if "final" in output and isinstance(output["final"], torch.Tensor):
                flow_raw = output["final"]
            elif "flow" in output:
                fl = output["flow"]
                flow_raw = fl[-1] if isinstance(fl, (list, tuple)) else fl
            if "info" in output and output["info"] is not None:
                info = output["info"]
                info_raw = info[-1] if isinstance(info, (list, tuple)) else info
        elif isinstance(output, (list, tuple)):
            first = output[0]
            flow_raw = first[-1] if isinstance(first, (list, tuple)) else first
            if len(output) >= 2:
                s = output[1]
                info_raw = s[-1] if isinstance(s, (list, tuple)) else s
        else:
            flow_raw = output

        if flow_raw is None:
            raise RuntimeError("Cannot extract flow from SEA-RAFT output")

        # (1, 2, H_in, W_in) -> (H_in, W_in, 2)
        ft = flow_raw.cpu().float()
        while ft.dim() > 3:
            ft = ft.squeeze(0)
        flow_np = ft.permute(1, 2, 0).numpy().astype(np.float32)

        sigma_mol_np = None
        rel_np = None
        if isinstance(info_raw, torch.Tensor):
            try:
                sigma_mol_np, rel_np = self.compute_mol_uncertainty(
                    info_raw, var_min=self.var_min, var_max=self.var_max, tau_unc=self.tau_unc
                )
            except Exception:
                sigma_mol_np, rel_np = None, None

        # Resize to original frame dimensions and rescale displacements proportionally
        if flow_np.shape[:2] != (orig_h, orig_w):
            scale_x = float(orig_w) / float(infer_w)
            scale_y = float(orig_h) / float(infer_h)
            flow_np = cv2.resize(flow_np, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            flow_np[..., 0] *= scale_x
            flow_np[..., 1] *= scale_y

        if sigma_mol_np is not None and sigma_mol_np.shape != (orig_h, orig_w):
            sigma_mol_np = cv2.resize(sigma_mol_np, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        if rel_np is not None and rel_np.shape != (orig_h, orig_w):
            rel_np = np.clip(
                cv2.resize(rel_np, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR),
                0.0,
                1.0,
            ).astype(np.float32)

        return self._compute_result(
            flow_np,
            frame_idx,
            "sea_raft",
            sigma_mol=sigma_mol_np,
            reliability=rel_np,
            compute_vis=compute_vis,
        )

    def _frame_to_tensor(self, frame: np.ndarray, target_h: int, target_w: int) -> torch.Tensor:
        """BGR frame → float32 CUDA tensor (1, 3, target_h, target_w) in [0, 255]."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if frame.shape[:2] != (target_h, target_w):
            rgb = cv2.resize(rgb, (target_w, target_h))
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float()
        return tensor.unsqueeze(0).to(DEVICE)

    # ── Farneback fallback ─────────────────────────────────────────────────────

    def _farneback_analyse(self, frame: np.ndarray, frame_idx: int, compute_vis: bool = True) -> MotionResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return MotionResult(frame_idx=frame_idx, backend="farneback")

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        self._prev_gray = gray
        return self._compute_result(flow, frame_idx, "farneback", compute_vis=compute_vis)

    # ── Shared result computation ──────────────────────────────────────────────

    def _compute_directional_entropy(
        self,
        flow: np.ndarray,
        magnitude: np.ndarray,
        n_bins: int = 8,
    ) -> tuple[np.ndarray, float]:
        """Compute local 8-bin weighted directional Shannon entropy H_theta(x,y) in [0, 1]."""
        h, w = magnitude.shape
        k = max(9, (min(h, w) // 24) | 1)
        weights = np.where(magnitude > self.epsilon, magnitude, 0.0).astype(np.float32)

        angle = np.mod(np.arctan2(flow[..., 1], flow[..., 0]), 2.0 * np.pi)
        bin_idx = np.clip((angle / (2.0 * np.pi) * n_bins).astype(np.int32), 0, n_bins - 1)

        hist = np.zeros((h, w, n_bins), dtype=np.float32)
        for b in range(n_bins):
            bin_mass = np.where(bin_idx == b, weights, 0.0).astype(np.float32)
            hist[..., b] = cv2.boxFilter(
                bin_mass, -1, (k, k), normalize=False, borderType=cv2.BORDER_REFLECT_101
            )

        total = np.sum(hist, axis=-1)
        active_mask = total > (self.epsilon * 4.0)
        probs = hist / (total[..., None] + 1e-8)

        entropy = np.zeros((h, w), dtype=np.float32)
        for b in range(n_bins):
            p = probs[..., b]
            valid = active_mask & (p > 1e-8)
            entropy[valid] -= p[valid] * np.log(p[valid])
        entropy /= float(np.log(n_bins))
        entropy = np.clip(entropy, 0.0, 1.0).astype(np.float32)

        if np.any(active_mask):
            # Active-patch 90th percentile focuses on localized directional chaos (fights/collisions)
            # without diluting across uniform crowd motion.
            flow_entropy = float(np.percentile(entropy[active_mask], 90))
        else:
            flow_entropy = 0.0
        return entropy, flow_entropy

    def _compute_result(
        self,
        flow: np.ndarray,
        frame_idx: int,
        backend: str,
        sigma_mol: Optional[np.ndarray] = None,
        reliability: Optional[np.ndarray] = None,
        compute_vis: bool = True,
    ) -> MotionResult:
        magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        magnitude = np.nan_to_num(magnitude, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        if sigma_mol is not None:
            sigma_clean = np.maximum(0.0, np.nan_to_num(sigma_mol, nan=0.0)).astype(np.float32)
        else:
            sigma_clean = None

        if self.use_epistemic_damping and sigma_clean is not None:
            # Velocity-conditioned epistemic excess prevents speed-dependent blur damping
            excess = np.maximum(
                0.0,
                sigma_clean - self.LAPLACE_BASE_STD - self.lambda_vel * magnitude,
            )
            rel_map = np.exp(-excess / self.tau_unc).astype(np.float32)
            damped_mag = (magnitude * rel_map).astype(np.float32)
        elif reliability is not None and self.use_epistemic_damping:
            rel_map = np.clip(np.nan_to_num(reliability, nan=1.0), 0.0, 1.0).astype(np.float32)
            damped_mag = (magnitude * rel_map).astype(np.float32)
        else:
            rel_map = np.ones_like(magnitude, dtype=np.float32)
            damped_mag = magnitude

        # Valid motion set V_t = { \tilde{m}_t(x, y) | \tilde{m}_t(x, y) > epsilon }
        valid_mask = damped_mag > self.epsilon
        valid_motion = damped_mag[valid_mask]
        if len(valid_motion) > 0:
            q_t = float(np.percentile(valid_motion, 75))
        else:
            q_t = 0.0

        max_mag = float(np.max(damped_mag)) if damped_mag.size > 0 else 0.0

        # Active-motion epistemic reliability / deficit statistics
        if np.any(valid_mask):
            mean_rel = float(np.mean(rel_map[valid_mask]))
        else:
            mean_rel = float(np.mean(rel_map)) if rel_map.size > 0 else 1.0
        mean_unc = float(np.clip(1.0 - mean_rel, 0.0, 1.0))

        unc_vis = None
        if sigma_clean is not None and compute_vis:
            vis_excess = np.maximum(0.0, sigma_clean - self.LAPLACE_BASE_STD)
            unc_norm = np.clip(vis_excess / self.tau_unc * 255.0, 0, 255).astype(np.uint8)
            unc_vis = cv2.applyColorMap(unc_norm, cv2.COLORMAP_JET)

        if self.use_flow_entropy:
            entropy_map, flow_entropy = self._compute_directional_entropy(flow, damped_mag)
        else:
            entropy_map = np.zeros_like(magnitude, dtype=np.float32)
            flow_entropy = 0.0

        # Rolling spike detection
        self._magnitude_history.append(q_t)
        if len(self._magnitude_history) > self.HISTORY_LEN:
            self._magnitude_history.pop(0)

        sudden = False
        if len(self._magnitude_history) >= 5:
            hist = np.array(self._magnitude_history[:-1])
            thr = hist.mean() + self.SUDDEN_MOTION_STD_FACTOR * hist.std()
            sudden = bool(q_t > thr and q_t > hist.mean() * 1.5)

        motion_vis = self._flow_to_color(flow) if compute_vis else None

        return MotionResult(
            frame_idx=frame_idx,
            mean_magnitude=round(q_t, 4),
            flow_kinetic_index=round(q_t, 4),
            max_magnitude=round(max_mag, 4),
            dominant_direction=self._dominant_direction(flow),
            motion_map=motion_vis,
            uncertainty_map=unc_vis,
            mean_uncertainty=round(mean_unc, 4),
            mean_epistemic_reliability=round(mean_rel, 4),
            flow_entropy=round(flow_entropy, 4),
            sudden_motion=sudden,
            motion_regions=self._region_analysis(damped_mag),
            backend=backend,
            magnitude_map=magnitude,
            damped_magnitude_map=damped_mag,
            reliability_map=rel_map,
            sigma_mol_map=sigma_clean,
            entropy_map=entropy_map,
        )

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _dominant_direction(self, flow: np.ndarray) -> str:
        fx = float(np.mean(flow[..., 0]))
        fy = float(np.mean(flow[..., 1]))
        if abs(fx) < 0.3 and abs(fy) < 0.3:
            return "none"
        return ("right" if fx > 0 else "left") if abs(fx) > abs(fy) else ("down" if fy > 0 else "up")

    def _flow_to_color(self, flow: np.ndarray) -> np.ndarray:
        hsv = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 1] = 255
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def _region_analysis(self, magnitude: np.ndarray) -> list:
        h, w   = magnitude.shape
        gh, gw = h // self.GRID_SIZE, w // self.GRID_SIZE
        regions = []
        for row in range(self.GRID_SIZE):
            for col in range(self.GRID_SIZE):
                patch = magnitude[row*gh:(row+1)*gh, col*gw:(col+1)*gw]
                m = float(np.mean(patch))
                if m > 1.0:
                    regions.append({
                        "x": col * gw, "y": row * gh,
                        "w": gw,       "h": gh,
                        "magnitude": round(m, 3),
                    })
        return sorted(regions, key=lambda r: r["magnitude"], reverse=True)[:6]