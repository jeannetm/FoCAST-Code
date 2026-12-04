"""Core FoCAST counterfactual machinery used by the publication experiments.

This module contains the hard-feasible decoder, NeuralForecast replay wrappers,
automatic-differentiation evaluators, deterministic starts, and SLSQP runner.
It is extracted from the frozen development implementation without changing
the numerical definitions used for the reported experiments.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.optimize import Bounds, NonlinearConstraint, minimize
from scipy.stats import qmc

H = 3
INPUT_SIZE = 12
LAMBDA_S = 0.25
DELTA_LOW = -1.050
DELTA_HIGH = 1.086
TARGET_TOL = 1e-6
QA_TOL = 2e-4

def stable_seed(*parts: Any) -> int:
    s = "|".join(map(str, parts)).encode("utf-8")
    return int(hashlib.sha256(s).hexdigest()[:8], 16)


def save_json(obj: Any, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def clone_state(x):
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.detach().cpu().clone()
    if isinstance(x, tuple):
        return tuple(clone_state(v) for v in x)
    if isinstance(x, list):
        return [clone_state(v) for v in x]
    return copy.deepcopy(x)


def move_state(x, device):
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, tuple):
        return tuple(move_state(v, device) for v in x)
    if isinstance(x, list):
        return [move_state(v, device) for v in x]
    return x


def slice_state_for_row(state, row: int, batch_size: int):
    """Slice recurrent/scaler state to the same series as a sliced inference batch."""
    if state is None:
        return None
    if torch.is_tensor(state):
        if state.ndim >= 2 and state.shape[1] == batch_size:
            return state[:, row : row + 1, ...].detach().cpu().clone()
        if state.ndim >= 1 and state.shape[0] == batch_size:
            return state[row : row + 1, ...].detach().cpu().clone()
        return state.detach().cpu().clone()
    if isinstance(state, tuple):
        return tuple(slice_state_for_row(v, row, batch_size) for v in state)
    if isinstance(state, list):
        return [slice_state_for_row(v, row, batch_size) for v in state]
    return copy.deepcopy(state)


def slice_batch(batch: dict[str, Any], row: int) -> dict[str, Any]:
    out = {}
    B = None
    if torch.is_tensor(batch.get("stat_exog")) and batch["stat_exog"].ndim >= 1:
        B = batch["stat_exog"].shape[0]
    elif torch.is_tensor(batch.get("insample_y")):
        B = batch["insample_y"].shape[0]
    for k, v in batch.items():
        if torch.is_tensor(v) and v.ndim >= 1 and B is not None and v.shape[0] == B:
            out[k] = v[row : row + 1].detach().cpu().clone()
        else:
            out[k] = clone_state(v)
    return out


def repeat_first_dim(x, n: int):
    if not torch.is_tensor(x):
        return x
    if x.ndim == 0:
        return x
    reps = [n] + [1] * (x.ndim - 1)
    return x.repeat(*reps)


def repeat_state_for_batch(state, n: int):
    if state is None:
        return None
    if torch.is_tensor(state):
        # RNN state is [layers, batch, hidden].
        if state.ndim >= 2 and state.shape[1] == 1:
            reps = [1, n] + [1] * (state.ndim - 2)
            return state.repeat(*reps)
        return state
    if isinstance(state, tuple):
        return tuple(repeat_state_for_batch(v, n) for v in state)
    if isinstance(state, list):
        return [repeat_state_for_batch(v, n) for v in state]
    return state


def decode_q_torch(q: torch.Tensor, z_prev: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Map q in [0,1]^3 to a hard-feasible log1p-catch path.

    Returns (z_path, increments). Supports q shape [..., 3].
    """
    prev = torch.full(q.shape[:-1], float(z_prev), dtype=q.dtype, device=q.device)
    zs, ds = [], []
    for h in range(H):
        lo_const = torch.full_like(prev, DELTA_LOW)
        lo = torch.maximum(lo_const, -prev)  # also enforces z_h >= 0
        d = lo + q[..., h] * (DELTA_HIGH - lo)
        prev = prev + d
        zs.append(prev)
        ds.append(d)
    return torch.stack(zs, dim=-1), torch.stack(ds, dim=-1)


def baseline_q(z_prev: float) -> np.ndarray:
    q = []
    prev = float(z_prev)
    for _ in range(H):
        lo = max(DELTA_LOW, -prev)
        qq = (0.0 - lo) / (DELTA_HIGH - lo)
        q.append(float(np.clip(qq, 1e-8, 1 - 1e-8)))
        # d=0 by construction
    return np.asarray(q, dtype=float)


def recourse_cost_torch(q: torch.Tensor, z_prev: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    z, d = decode_q_torch(q, z_prev)
    base = torch.full_like(z, float(z_prev))
    lint = torch.mean(torch.abs(z - base), dim=-1)
    lsmooth = 0.5 * (torch.abs(d[..., 1] - d[..., 0]) + torch.abs(d[..., 2] - d[..., 1]))
    J = lint + LAMBDA_S * lsmooth
    return J, lint, lsmooth, z


@dataclass
class CapturedWindow:
    batch: dict[str, Any]
    rnn_state: Any
    maintain_state: bool
    baseline_pred: np.ndarray
    replay_pred: np.ndarray
    replay_max_abs_delta: float
    catch_scale_delta: float
    recurrent: bool = False
    scaler_x_shift: Any = None
    scaler_x_scale: Any = None


class FrozenCaseModel:
    def __init__(self, nf, model, uid: str, captured: CapturedWindow, uid_pos: int, z_prev: float):
        self.nf = nf
        self.model = model
        self.uid = uid
        self.captured = captured
        self.uid_pos = uid_pos
        self.z_prev = float(z_prev)
        self.device = next(model.parameters()).device
        self.catch_idx = list(model.futr_exog_list).index("catch_action")

        cstats = np.asarray(nf.scalers_["catch_action"].stats_, dtype=np.float64)
        ystats = np.asarray(nf.scalers_[nf.target_col].stats_, dtype=np.float64)
        self.catch_loc, self.catch_scale = map(float, cstats[uid_pos])
        self.y_loc, self.y_scale = map(float, ystats[uid_pos])
        if self.catch_scale <= 0 or self.y_scale <= 0:
            raise ValueError(f"Non-positive scaler for {uid}")

        self.eval_count = 0
        self.grad_count = 0

    def _restore_state(self, batch_n: int):
        if hasattr(self.model, "maintain_state"):
            self.model.maintain_state = bool(self.captured.maintain_state)
        if hasattr(self.model, "rnn_state"):
            st = repeat_state_for_batch(self.captured.rnn_state, batch_n)
            self.model.rnn_state = move_state(st, self.device)

    def _restore_internal_scaler(self, batch_n: int):
        if self.captured.scaler_x_shift is None or self.captured.scaler_x_scale is None:
            return
        x_shift = self.captured.scaler_x_shift.to(self.device)
        x_scale = self.captured.scaler_x_scale.to(self.device)
        if x_shift.ndim >= 1 and x_shift.shape[0] == 1 and batch_n != 1:
            x_shift = repeat_first_dim(x_shift, batch_n)
        if x_scale.ndim >= 1 and x_scale.shape[0] == 1 and batch_n != 1:
            x_scale = repeat_first_dim(x_scale, batch_n)
        self.model.scaler.x_shift = x_shift
        self.model.scaler.x_scale = x_scale

    def _make_batch(self, q: torch.Tensor) -> tuple[dict[str, Any], torch.Tensor]:
        if q.ndim == 1:
            q = q.unsqueeze(0)
        n = q.shape[0]
        base_batch = self.captured.batch
        b = {}
        for k, v in base_batch.items():
            if torch.is_tensor(v):
                vv = v.to(self.device)
                if vv.ndim >= 1 and vv.shape[0] == 1:
                    vv = repeat_first_dim(vv, n)
                else:
                    vv = vv.clone()
                b[k] = vv
            else:
                b[k] = copy.deepcopy(v)

        z, _ = decode_q_torch(q, self.z_prev)
        z_scaled = (z - self.catch_loc) / self.catch_scale
        futr = b["futr_exog"].clone()
        if futr.shape[1] < H:
            raise RuntimeError(f"Unexpected future exog shape {tuple(futr.shape)}")
        futr[:, -H:, self.catch_idx] = z_scaled
        b["futr_exog"] = futr
        return b, z

    def forecast_raw(self, q: torch.Tensor) -> torch.Tensor:
        """Differentiable raw-scale forecast for direct and recurrent checkpoints."""
        if q.ndim == 1:
            q = q.unsqueeze(0)
        b, _ = self._make_batch(q)
        n = int(q.shape[0])

        if self.captured.recurrent:
            # This is the exact recursive prediction path used by NeuralForecast for
            # GRU(recurrent=True). Do NOT wrap this branch in torch.no_grad(): the
            # solver screen needs d y_H / d q.
            self._restore_internal_scaler(n)
            old_input_size = self.model.input_size
            old_predict_horizon = self.model.predict_horizon
            try:
                self.model.input_size = self.model.inference_input_size
                self.model.predict_horizon = H
                out = self.model._predict_step_recurrent_batch(
                    insample_y=b["insample_y"],
                    insample_mask=b["insample_mask"],
                    futr_exog=b.get("futr_exog"),
                    hist_exog=b.get("hist_exog"),
                    stat_exog=b.get("stat_exog"),
                    y_idx=b["y_idx"],
                )
            finally:
                self.model.input_size = old_input_size
                self.model.predict_horizon = old_predict_horizon
        else:
            self._restore_state(n)
            out = self.model(b)

        if out.ndim == 3:
            out = out[..., 0]
        if out.ndim != 2 or out.shape[1] < H:
            raise RuntimeError(f"Unexpected model output shape {tuple(out.shape)}")
        raw = out[:, -H:] * self.y_scale + self.y_loc
        self.eval_count += n
        return raw

    def values(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if q.ndim == 1:
            q = q.unsqueeze(0)
        J, lint, lsmooth, z = recourse_cost_torch(q, self.z_prev)
        y = self.forecast_raw(q)
        final_y = y[:, -1]
        return J, lint, lsmooth, z, final_y

    def scalar_with_grads(self, q_np: np.ndarray) -> dict[str, Any]:
        q = torch.tensor(np.asarray(q_np, dtype=np.float64), dtype=torch.float64, device=self.device, requires_grad=True)
        # Models are float32; keep decision vars float32 for compatibility.
        q32 = q.float()
        J, lint, lsmooth, z, final_y = self.values(q32)
        js = J[0]
        ys = final_y[0]
        gJ = torch.autograd.grad(js, q, retain_graph=True, allow_unused=True)[0]
        # Because q32 = q.float(), gradient flows back to q.
        gy = torch.autograd.grad(ys, q, retain_graph=False, allow_unused=True)[0]
        self.grad_count += 2
        if gJ is None or gy is None:
            raise RuntimeError("Autograd did not produce gradients with respect to q")
        return {
            "J": float(js.detach().cpu()),
            "lint": float(lint[0].detach().cpu()),
            "lsmooth": float(lsmooth[0].detach().cpu()),
            "z": z[0].detach().cpu().numpy().astype(float),
            "final_y": float(ys.detach().cpu()),
            "gJ": gJ.detach().cpu().numpy().astype(float),
            "gy": gy.detach().cpu().numpy().astype(float),
        }

    def evaluate_np(self, q_np: np.ndarray) -> dict[str, Any]:
        q = torch.tensor(np.asarray(q_np, dtype=np.float32), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            J, lint, lsmooth, z, final_y = self.values(q)
        return {
            "J": float(J[0].cpu()),
            "lint": float(lint[0].cpu()),
            "lsmooth": float(lsmooth[0].cpu()),
            "z": z[0].cpu().numpy().astype(float),
            "final_y": float(final_y[0].cpu()),
        }

    def evaluate_batch_np(self, q_np: np.ndarray, chunk: int = 256) -> dict[str, np.ndarray]:
        qs = np.asarray(q_np, dtype=np.float32)
        outs = {"J": [], "lint": [], "lsmooth": [], "z": [], "final_y": []}
        for i in range(0, len(qs), chunk):
            q = torch.tensor(qs[i:i+chunk], dtype=torch.float32, device=self.device)
            with torch.no_grad():
                J, lint, lsmooth, z, final_y = self.values(q)
            outs["J"].append(J.cpu().numpy())
            outs["lint"].append(lint.cpu().numpy())
            outs["lsmooth"].append(lsmooth.cpu().numpy())
            outs["z"].append(z.cpu().numpy())
            outs["final_y"].append(final_y.cpu().numpy())
        return {k: np.concatenate(v, axis=0) for k, v in outs.items()}


def get_uid_list(nf, train_df: pd.DataFrame) -> list[str]:
    if hasattr(nf, "uids"):
        vals = list(np.asarray(nf.uids).astype(str))
        if len(vals) == train_df["unique_id"].nunique():
            return vals
    # Same deterministic ordering used by the frozen training panel.
    return train_df["unique_id"].drop_duplicates().astype(str).tolist()


def capture_model_windows(nf, model, train_df, static_df, future_df):
    captures = []

    if bool(getattr(model, "RECURRENT", False)):
        # Recurrent models are predicted by NeuralForecast's recursive horizon routine,
        # not a single model(batch) call. Capture the full parsed recurrent window.
        import inspect

        original = model._predict_step_recurrent_batch
        sig = inspect.signature(original)

        def wrapped(*args, **kwargs):
            bound = sig.bind_partial(*args, **kwargs)
            a = bound.arguments
            batch = {
                "insample_y": clone_state(a.get("insample_y")),
                "insample_mask": clone_state(a.get("insample_mask")),
                "futr_exog": clone_state(a.get("futr_exog")),
                "hist_exog": clone_state(a.get("hist_exog")),
                "stat_exog": clone_state(a.get("stat_exog")),
                "y_idx": clone_state(a.get("y_idx")),
            }
            cap = {
                "batch": batch,
                "rnn_state": None,
                "maintain_state": False,
                "recurrent": True,
                "scaler_x_shift": clone_state(getattr(model.scaler, "x_shift", None)),
                "scaler_x_scale": clone_state(getattr(model.scaler, "x_scale", None)),
            }
            out = original(*args, **kwargs)
            cap["output"] = clone_state(out)
            captures.append(cap)
            return out

        model._predict_step_recurrent_batch = wrapped
        try:
            pred = nf.predict(df=train_df, static_df=static_df, futr_df=future_df, verbose=False)
        finally:
            model._predict_step_recurrent_batch = original
        return pred, captures

    def hook(mod, args):
        wb = args[0]
        cap = {k: clone_state(v) for k, v in wb.items()}
        captures.append({
            "batch": cap,
            "rnn_state": clone_state(getattr(mod, "rnn_state", None)),
            "maintain_state": bool(getattr(mod, "maintain_state", False)),
            "recurrent": False,
            "scaler_x_shift": None,
            "scaler_x_scale": None,
        })

    handle = model.register_forward_pre_hook(hook)
    try:
        pred = nf.predict(df=train_df, static_df=static_df, futr_df=future_df, verbose=False)
    finally:
        handle.remove()
    return pred, captures


def locate_captured_window(nf, model, uid, captures, static_df, saved_pred, z_prev, train_df) -> CapturedWindow:
    static_cols = [c for c in static_df.columns if c != "unique_id"]
    target_static = static_df.loc[static_df["unique_id"].astype(str) == uid, static_cols]
    if len(target_static) != 1:
        raise ValueError(f"Static row missing for {uid}")
    target_static = target_static.iloc[0].to_numpy(dtype=np.float32)

    uid_list = get_uid_list(nf, train_df)
    uid_pos = uid_list.index(uid)
    ystats = np.asarray(nf.scalers_[nf.target_col].stats_, dtype=np.float64)
    cstats = np.asarray(nf.scalers_["catch_action"].stats_, dtype=np.float64)
    yloc, yscale = map(float, ystats[uid_pos])
    cloc, cscale = map(float, cstats[uid_pos])
    catch_idx = list(model.futr_exog_list).index("catch_action")

    saved = saved_pred.loc[saved_pred["unique_id"].astype(str) == uid].sort_values("ds")["pred_log1p_biomass"].to_numpy(float)
    if len(saved) != H:
        raise ValueError(f"Expected {H} saved predictions for {uid}, got {len(saved)}")

    candidates = []
    model.eval()
    for cap_i, cap in enumerate(captures):
        wb = cap["batch"]
        stat = wb.get("stat_exog")
        if not torch.is_tensor(stat) or stat.ndim != 2:
            continue
        s_np = stat.detach().cpu().numpy()
        rows = np.where(np.max(np.abs(s_np - target_static[None, :]), axis=1) < 1e-5)[0]
        for row in rows:
            b = slice_batch(wb, int(row))
            actual_scaled = b["futr_exog"][0, -H:, catch_idx].numpy().astype(float)
            expected_scaled = (float(z_prev) - cloc) / cscale
            catch_delta = float(np.max(np.abs(actual_scaled - expected_scaled)))

            device = next(model.parameters()).device
            bb = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            batch_size = int(stat.shape[0])

            if cap.get("recurrent", False):
                sx = cap.get("scaler_x_shift")
                ss = cap.get("scaler_x_scale")
                sx_row = slice_state_for_row(sx, int(row), batch_size) if sx is not None else None
                ss_row = slice_state_for_row(ss, int(row), batch_size) if ss is not None else None
                if sx_row is not None:
                    model.scaler.x_shift = sx_row.to(device)
                if ss_row is not None:
                    model.scaler.x_scale = ss_row.to(device)
                old_input_size = model.input_size
                old_predict_horizon = model.predict_horizon
                try:
                    model.input_size = model.inference_input_size
                    model.predict_horizon = H
                    with torch.no_grad():
                        out = model._predict_step_recurrent_batch(
                            insample_y=bb["insample_y"],
                            insample_mask=bb["insample_mask"],
                            futr_exog=bb.get("futr_exog"),
                            hist_exog=bb.get("hist_exog"),
                            stat_exog=bb.get("stat_exog"),
                            y_idx=bb["y_idx"],
                        )
                finally:
                    model.input_size = old_input_size
                    model.predict_horizon = old_predict_horizon
                if out.ndim == 3:
                    out = out[..., 0]
                replay = out[0, -H:].detach().cpu().numpy().astype(float) * yscale + yloc
                delta = float(np.max(np.abs(replay - saved)))
                candidates.append((delta, catch_delta, b, cap, None, replay, sx_row, ss_row))
            else:
                row_state = slice_state_for_row(cap["rnn_state"], int(row), batch_size)
                if hasattr(model, "maintain_state"):
                    model.maintain_state = bool(cap["maintain_state"])
                if hasattr(model, "rnn_state"):
                    model.rnn_state = move_state(clone_state(row_state), device)
                with torch.no_grad():
                    out = model(bb)
                    if out.ndim == 3:
                        out = out[..., 0]
                    replay = out[0, -H:].detach().cpu().numpy().astype(float) * yscale + yloc
                delta = float(np.max(np.abs(replay - saved)))
                candidates.append((delta, catch_delta, b, cap, row_state, replay, None, None))

    if not candidates:
        raise RuntimeError(f"Could not match a captured inference window to {uid}")
    candidates.sort(key=lambda x: (x[0], x[1]))
    delta, catch_delta, b, cap, row_state, replay, sx_row, ss_row = candidates[0]
    if delta > QA_TOL or catch_delta > QA_TOL:
        raise RuntimeError(
            f"Baseline replay QA failed for {uid}: prediction delta={delta:.6g}, "
            f"catch-scaling delta={catch_delta:.6g}. No solver results should be trusted."
        )
    return CapturedWindow(
        batch=b,
        rnn_state=clone_state(row_state),
        maintain_state=bool(cap.get("maintain_state", False)),
        baseline_pred=saved,
        replay_pred=replay,
        replay_max_abs_delta=delta,
        catch_scale_delta=catch_delta,
        recurrent=bool(cap.get("recurrent", False)),
        scaler_x_shift=clone_state(sx_row),
        scaler_x_scale=clone_state(ss_row),
    )


def make_starts(z_prev: float, n_starts: int, seed: int) -> list[np.ndarray]:
    starts = [baseline_q(z_prev)]
    if n_starts > 1:
        sob = qmc.Sobol(d=H, scramble=True, seed=seed)
        m = int(math.ceil(math.log2(n_starts - 1)))
        pts = sob.random_base2(m=m)[: n_starts - 1]
        for p in pts:
            starts.append(np.clip(p.astype(float), 1e-5, 1 - 1e-5))
    return starts


def reference_search(case_model: FrozenCaseModel, target: float, n_ref: int, seed: int) -> dict[str, Any]:
    sob = qmc.Sobol(d=H, scramble=True, seed=seed)
    m = int(math.ceil(math.log2(max(n_ref, 1))))
    pts = sob.random_base2(m=m)[:n_ref]
    corners = np.asarray(list(itertools.product([0.0, 1.0], repeat=H)), dtype=float)
    qs = np.vstack([baseline_q(case_model.z_prev)[None, :], corners, pts])
    vals = case_model.evaluate_batch_np(qs)
    valid = vals["final_y"] >= target - TARGET_TOL
    max_i = int(np.argmax(vals["final_y"]))
    out = {
        "reference_reachable": bool(valid.any()),
        "reference_max_final_y": float(vals["final_y"][max_i]),
        "reference_max_q": qs[max_i].tolist(),
        "reference_n": int(len(qs)),
    }
    if valid.any():
        idxs = np.where(valid)[0]
        best_i = int(idxs[np.argmin(vals["J"][idxs])])
        out.update({
            "reference_best_J": float(vals["J"][best_i]),
            "reference_best_lint": float(vals["lint"][best_i]),
            "reference_best_lsmooth": float(vals["lsmooth"][best_i]),
            "reference_best_final_y": float(vals["final_y"][best_i]),
            "reference_best_q": qs[best_i].tolist(),
            "reference_best_z": vals["z"][best_i].tolist(),
        })
    else:
        out.update({
            "reference_best_J": np.nan,
            "reference_best_lint": np.nan,
            "reference_best_lsmooth": np.nan,
            "reference_best_final_y": np.nan,
            "reference_best_q": None,
            "reference_best_z": None,
        })
    return out


class CachedScalarEvaluator:
    def __init__(self, case_model: FrozenCaseModel, target: float):
        self.case_model = case_model
        self.target = float(target)
        self.key = None
        self.val = None

    def _get(self, x):
        x = np.asarray(x, dtype=float)
        key = tuple(np.round(x, 13))
        if key != self.key:
            self.key = key
            self.val = self.case_model.scalar_with_grads(x)
        return self.val

    def obj(self, x): return self._get(x)["J"]
    def obj_jac(self, x): return self._get(x)["gJ"]
    def con(self, x): return self._get(x)["final_y"] - self.target
    def con_jac(self, x): return self._get(x)["gy"]


def choose_best_attempt(attempts: list[dict[str, Any]], target: float) -> dict[str, Any]:
    if not attempts:
        raise RuntimeError("No solver attempts")
    valid = [a for a in attempts if a["final_y"] >= target - TARGET_TOL]
    if valid:
        return min(valid, key=lambda a: (a["J"], -a["final_y"]))
    return min(attempts, key=lambda a: (target - a["final_y"], a["J"]))


def run_scipy_solver(case_model: FrozenCaseModel, target: float, starts: list[np.ndarray], method: str, maxiter: int) -> dict[str, Any]:
    attempts = []
    t0 = time.perf_counter()
    e0, g0 = case_model.eval_count, case_model.grad_count
    for si, x0 in enumerate(starts):
        ev = CachedScalarEvaluator(case_model, target)
        if method == "SLSQP":
            res = minimize(
                ev.obj,
                x0=x0,
                method="SLSQP",
                jac=ev.obj_jac,
                bounds=Bounds(np.zeros(H), np.ones(H)),
                constraints=[{"type": "ineq", "fun": ev.con, "jac": ev.con_jac}],
                options={"maxiter": maxiter, "ftol": 1e-9, "disp": False},
            )
        elif method == "trust-constr":
            nlc = NonlinearConstraint(ev.con, 0.0, np.inf, jac=ev.con_jac)
            res = minimize(
                ev.obj,
                x0=x0,
                method="trust-constr",
                jac=ev.obj_jac,
                bounds=Bounds(np.zeros(H), np.ones(H)),
                constraints=[nlc],
                options={
                    "maxiter": maxiter,
                    "gtol": 1e-6,
                    "xtol": 1e-8,
                    "barrier_tol": 1e-6,
                    "verbose": 0,
                },
            )
        else:
            raise ValueError(method)
        x = np.clip(np.asarray(res.x, dtype=float), 0.0, 1.0)
        v = case_model.evaluate_np(x)
        attempts.append({
            "start_index": si,
            "q": x.tolist(),
            **v,
            "solver_success_flag": bool(res.success),
            "solver_status": str(res.message),
            "solver_nit": int(getattr(res, "nit", -1)),
        })
    best = choose_best_attempt(attempts, target)
    best.update({
        "solver": method,
        "valid": bool(best["final_y"] >= target - TARGET_TOL),
        "shortfall": float(max(0.0, target - best["final_y"])),
        "n_forward_evals": int(case_model.eval_count - e0),
        "n_gradient_calls": int(case_model.grad_count - g0),
        "wall_seconds": float(time.perf_counter() - t0),
        "n_starts": len(starts),
    })
    return best
