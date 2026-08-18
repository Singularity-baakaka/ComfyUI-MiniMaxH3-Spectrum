from __future__ import annotations

import time

from .spectrum import MiniMaxH3SpectrumState, make_wrapper


def _always_changed(*args, **kwargs):
    return time.time_ns()


class MiniMaxH3SpectrumPatchNode:
    """Spectrum-style final-hidden-state forecasting for MiniMax H3."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "steps": ("INT", {"default": 8, "min": 1, "max": 200,
                               "tooltip": "Must exactly match the downstream KSampler steps."}),
            "forecasts_per_refresh": ("INT", {"default": 1, "min": 0, "max": 8,
                "tooltip": "Forecast steps after each real H3 forward. 1 is real/forecast alternation; 0 disables forecasting."}),
            "warmup_steps": ("INT", {"default": 3, "min": 1, "max": 100,
                "tooltip": "Initial real H3 forwards used to fit the predictor."}),
            "tail_actual_steps": ("INT", {"default": 1, "min": 0, "max": 100,
                "tooltip": "Final denoising steps forced to run all H3 blocks."}),
            "prediction_mode": (["residual", "hidden"], {"default": "residual",
                "tooltip": "Residual predicts final-minus-input hidden state; hidden predicts final hidden state directly."}),
            "blend_w": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Chebyshev weight; the remainder uses first-order Taylor extrapolation."}),
            "cheby_degree": ("INT", {"default": 1, "min": 1, "max": 8,
                "tooltip": "Polynomial degree in actual denoising-time coordinates."}),
            "ridge_lambda": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 10.0, "step": 0.01,
                "tooltip": "Ridge regularization used by the Chebyshev fit."}),
            "history_size": ("INT", {"default": 8, "min": 0, "max": 100,
                "tooltip": "Real observations retained; 0 keeps the full sampler history."}),
            "history_device": (["gpu", "cpu"], {"default": "gpu",
                "tooltip": "GPU avoids transfers; CPU saves VRAM."}),
            "pinned_history": ("BOOLEAN", {"default": False,
                "tooltip": "Pin CPU history where available for faster transfers."}),
            "adaptive_guard": ("BOOLEAN", {"default": False,
                "tooltip": "Probe at real refreshes and disable later forecasts when drift is high."}),
            "max_probe_error": ("FLOAT", {"default": 0.12, "min": 0.01, "max": 1.0, "step": 0.01,
                "tooltip": "Relative sampled feature error that disables later forecasts."}),
            "probe_size": ("INT", {"default": 4096, "min": 256, "max": 65536, "step": 256,
                "tooltip": "Feature elements sampled by the adaptive guard."}),
            "enabled": ("BOOLEAN", {"default": True}),
            "one_sampler_only": ("BOOLEAN", {"default": True,
                "tooltip": "Use Spectrum only for the first sampler reached by this patched model."}),
            "verbose": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "advanced/model"
    TITLE = "MiniMax H3 Spectrum Patch"
    IS_CHANGED = _always_changed

    def apply(self, model, steps, forecasts_per_refresh, warmup_steps, tail_actual_steps,
              prediction_mode, blend_w, cheby_degree, ridge_lambda, history_size,
              history_device, pinned_history, adaptive_guard, max_probe_error,
              probe_size, enabled, one_sampler_only, verbose):
        if not enabled:
            return (model,)
        if history_size and history_size < cheby_degree + 2:
            raise RuntimeError("MiniMax H3 Spectrum requires history_size=0 or history_size >= cheby_degree + 2")
        state = MiniMaxH3SpectrumState(
            int(steps), int(forecasts_per_refresh), int(warmup_steps), int(tail_actual_steps),
            str(prediction_mode), float(blend_w), int(cheby_degree), float(ridge_lambda),
            int(history_size), str(history_device), bool(pinned_history), bool(adaptive_guard),
            float(max_probe_error), int(probe_size), bool(one_sampler_only), bool(verbose),
        )
        patched = model.clone()
        patched.set_model_unet_function_wrapper(make_wrapper(state))
        patched.model_options.setdefault("minimax_h3_spectrum", {})["state"] = state
        return (patched,)


NODE_CLASS_MAPPINGS = {"MiniMaxH3SpectrumPatch": MiniMaxH3SpectrumPatchNode}
NODE_DISPLAY_NAME_MAPPINGS = {"MiniMaxH3SpectrumPatch": "MiniMax H3 Spectrum Patch"}
