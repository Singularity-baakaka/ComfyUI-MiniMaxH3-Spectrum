from __future__ import annotations

import dataclasses
import logging
import time
from typing import Optional

import torch

import comfy.ldm.common_dit
import comfy.model_management
import comfy.model_prefetch
from comfy.ldm.minimax.model import (
    AUDIO_COND_TIMESTEP, PackedLayout, VISUAL_COND_TIMESTEP, pack_audio,
    patchify_video, rope_rotation_table, time_shift_sigma, unpack_audio,
    unpatchify_video,
)

log = logging.getLogger(__name__)


class ChebyshevForecaster:
    def __init__(self, degree, history_size, ridge_lambda, history_device, pinned_history):
        self.degree, self.history_size = int(degree), int(history_size)
        self.ridge_lambda, self.history_device = float(ridge_lambda), history_device
        self.pinned_history = bool(pinned_history)
        self.t_buf = torch.empty(0, dtype=torch.float32)
        self.h_buf = self.shape = None
        self._weights_cache = {}

    def reset(self):
        self.t_buf = torch.empty(0, dtype=torch.float32)
        self.h_buf = self.shape = None
        self._weights_cache.clear()

    def ready(self):
        return self.h_buf is not None and self.t_buf.numel() >= self.degree + 2

    def _design(self, sample_times):
        tau = (2.0 * sample_times - 1.0).reshape(-1, 1)
        columns = [torch.ones_like(tau), tau]
        for _ in range(2, self.degree + 1):
            columns.append(2.0 * tau * columns[-1] - columns[-2])
        return torch.cat(columns[:self.degree + 1], dim=1)

    def update(self, sample_time, feature):
        flat = feature.detach().reshape(1, -1)
        if self.history_device == "cpu":
            flat = flat.to("cpu", torch.bfloat16, non_blocking=True)
            if self.pinned_history and torch.cuda.is_available():
                try:
                    flat = flat.pin_memory()
                except RuntimeError:
                    pass
        else:
            flat = flat.to(dtype=torch.bfloat16)
        shape, device = feature.shape, flat.device
        if self.shape is not None and self.shape != shape:
            self.reset()
        self.shape = shape
        observed_t = torch.tensor([float(sample_time)], dtype=torch.float32, device=device)
        if self.h_buf is None:
            self.h_buf, self.t_buf = flat, observed_t
        else:
            self.h_buf = torch.cat((self.h_buf.to(device), flat))
            self.t_buf = torch.cat((self.t_buf.to(device), observed_t))
            if self.history_size > 0 and self.t_buf.numel() > self.history_size:
                self.h_buf, self.t_buf = self.h_buf[-self.history_size:], self.t_buf[-self.history_size:]
        self._weights_cache.clear()

    def _weights(self, sample_time):
        if not self.ready():
            raise RuntimeError("MiniMax H3 Spectrum forecaster is not ready")
        key = round(float(sample_time), 8)
        if key in self._weights_cache:
            return self._weights_cache[key]
        design = self._design(self.t_buf).float()
        target = self._design(torch.tensor([float(sample_time)], dtype=torch.float32, device=design.device)).float()
        gram = design.T @ design
        eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
        system = gram + self.ridge_lambda * eye
        try:
            factor = torch.linalg.cholesky(system)
        except torch.linalg.LinAlgError:
            fallback = 1e-6 * gram.diag().mean().clamp(min=1e-8)
            factor = torch.linalg.cholesky(system + fallback * eye)
        weights = (torch.cholesky_solve(target.T, factor).T @ design.T).reshape(-1)
        self._weights_cache[key] = weights
        return weights

    @torch.no_grad()
    def predict(self, sample_time, blend_w):
        chebyshev = (self._weights(sample_time).to(torch.bfloat16).unsqueeze(0) @ self.h_buf).reshape(self.shape)
        if blend_w >= 1.0 or self.t_buf.numel() < 2:
            return chebyshev
        delta_t = (self.t_buf[-1] - self.t_buf[-2]).clamp(min=1e-6)
        ratio = ((float(sample_time) - self.t_buf[-1]) / delta_t).to(self.h_buf.dtype)
        taylor = (self.h_buf[-1] + ratio * (self.h_buf[-1] - self.h_buf[-2])).reshape(self.shape)
        return (1.0 - blend_w) * taylor + blend_w * chebyshev

    @torch.no_grad()
    def predict_probe(self, sample_time, probe_size, blend_w, device):
        count = self.h_buf.shape[1]
        indices = torch.linspace(0, count - 1, min(max(1, probe_size), count), device=self.h_buf.device).long()
        history = self.h_buf.index_select(1, indices)
        predicted = (self._weights(sample_time).to(history.dtype).unsqueeze(0) @ history).reshape(-1)
        if blend_w < 1.0 and self.t_buf.numel() >= 2:
            delta_t = (self.t_buf[-1] - self.t_buf[-2]).clamp(min=1e-6)
            ratio = ((float(sample_time) - self.t_buf[-1]) / delta_t).to(history.dtype)
            taylor = history[-1] + ratio * (history[-1] - history[-2])
            predicted = (1.0 - blend_w) * taylor + blend_w * predicted
        return indices.to(device, non_blocking=True), predicted.to(device, non_blocking=True)


@dataclasses.dataclass
class MiniMaxH3SpectrumState:
    total_steps: int
    forecasts_per_refresh: int
    warmup_steps: int
    tail_actual_steps: int
    prediction_mode: str
    blend_w: float
    cheby_degree: int
    ridge_lambda: float
    history_size: int
    history_device: str
    pinned_history: bool
    adaptive_guard: bool
    max_probe_error: float
    probe_size: int
    one_sampler_only: bool
    verbose: bool
    step_idx: int = 0
    consecutive_forecasts: int = 0
    real_count: int = 0
    forecast_count: int = 0
    consumed: bool = False
    reported: bool = False
    forecasting_disabled: bool = False
    signature: Optional[tuple] = None
    forecaster: Optional[ChebyshevForecaster] = None

    def __post_init__(self):
        self.forecaster = ChebyshevForecaster(self.cheby_degree, self.history_size, self.ridge_lambda,
                                              self.history_device, self.pinned_history)

    def reset(self):
        self.step_idx = self.consecutive_forecasts = self.real_count = self.forecast_count = 0
        self.consumed = self.reported = self.forecasting_disabled = False
        self.signature = None
        self.forecaster.reset()

    def should_forecast(self):
        return (not self.consumed and not self.forecasting_disabled and self.forecasts_per_refresh > 0
                and self.step_idx >= self.warmup_steps
                and self.step_idx < self.total_steps - self.tail_actual_steps
                and self.consecutive_forecasts < self.forecasts_per_refresh and self.forecaster.ready())

    def _advance(self):
        self.step_idx += 1
        if self.step_idx >= self.total_steps:
            if self.one_sampler_only:
                self.consumed = True
            if not self.reported:
                log.info("[MiniMax H3 Spectrum] completed: real=%d forecast=%d total=%d mode=%s forecasts_per_refresh=%d",
                         self.real_count, self.forecast_count, self.total_steps, self.prediction_mode, self.forecasts_per_refresh)
                self.reported = True

    def note_forecast(self):
        self.forecast_count += 1
        self.consecutive_forecasts += 1
        self._advance()

    def note_real(self, sample_time, feature):
        if self.adaptive_guard and self.consecutive_forecasts and self.forecaster.ready():
            indices, prediction = self.forecaster.predict_probe(sample_time, self.probe_size, self.blend_w, feature.device)
            actual = feature.detach().reshape(-1).index_select(0, indices)
            error = float((actual.float() - prediction.float()).abs().mean() / actual.float().abs().mean().clamp(min=1e-6))
            if error > self.max_probe_error:
                self.forecasting_disabled = True
                if self.verbose:
                    log.info("[MiniMax H3 Spectrum] probe error %.4f > %.4f; disabling forecasts for this sampler", error, self.max_probe_error)
        self.forecaster.update(sample_time, feature)
        self.real_count += 1
        self.consecutive_forecasts = 0
        self._advance()


def _require_minimax_h3(apply_model):
    owner = getattr(apply_model, "__self__", None)
    model = getattr(owner, "diffusion_model", None) if owner is not None else None
    if model is None or model.__class__.__name__ != "MiniMaxH3Model":
        raise RuntimeError("MiniMax H3 Spectrum Patch must wrap a MiniMaxH3Model")
    return model


def _timer(enabled, device):
    if enabled and device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() if enabled else None


def _timed(enabled, kind, step, total, started, device):
    if started is not None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - started) * 1000
        log.info("[MiniMax H3 Spectrum] %s step %d/%d completed in %.1f ms", kind, step, total, elapsed_ms)


def _decode(model, hidden, t_emb, video_seg, audio_seg, latent_t, lat_h, lat_w, original_shape, dtypes):
    video_rows, audio_rows = model.final_layer(hidden, t_emb, video_seg, audio_seg)
    video = unpatchify_video(video_rows, latent_t, lat_h // 2, lat_w // 2, model.latents_dim, model.patch_size)
    video = video[:, :, :original_shape[0], :original_shape[1], :original_shape[2]]
    return [-video.to(dtypes[0]), -unpack_audio(audio_rows).to(dtypes[1])]


def _forward_h3_spectrum(model, state, fallback_forward, x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
    video_x, audio_x = x
    original_shape = video_x.shape[2:]
    video_x = comfy.ldm.common_dit.pad_to_patch_size(video_x, model.patch_size)
    if video_x.shape[0] != 1:
        raise ValueError("MiniMax H3 Spectrum supports batch size 1")
    payload = minimax_payload or {}
    signature = (tuple(video_x.shape), tuple(audio_x.shape), tuple(context.shape),
                 len(payload.get("refs", [])), len(payload.get("keyframes", [])))
    if state.signature is None:
        state.signature = signature
    elif state.signature != signature:
        if state.verbose:
            log.info("[MiniMax H3 Spectrum] shape or conditioning changed; resetting forecaster")
        state.reset()
        state.signature = signature
    if state.step_idx >= state.total_steps:
        if state.one_sampler_only:
            return fallback_forward(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)
        state.reset()
        state.signature = signature

    device, dtype = video_x.device, context.dtype
    latent_t, lat_h, lat_w = video_x.shape[2:]
    layout = payload.get("layout")
    expected_layout = (context.shape[1], latent_t, lat_h, lat_w, audio_x.shape[-1])
    if layout is None or layout.signature != expected_layout:
        layout = PackedLayout(context.shape[1], latent_t, lat_h, lat_w, audio_x.shape[-1],
                              keyframes=payload.get("keyframes"), refs=payload.get("refs"))
    sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
    sample_time = float(1.0 - sigma_v)
    shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", model.sigma_shift_video))
    shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", model.sigma_shift_audio))
    audio_time = float(1.0 - time_shift_sigma(sigma_v, shift_v, shift_a))
    visual_augmentation = float(payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP))
    audio_augmentation = float(payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP))
    has_visual_conditioning = any(kind in ("cond", "ref_img") for _, _, kind in layout.segments)
    has_audio_conditioning = any(kind in ("cond_audio", "ref_audio") for _, _, kind in layout.segments)
    segment_time = {
        "text": sample_time,
        "video": sample_time,
        "audio": audio_time,
        "cond": max(sample_time, visual_augmentation),
        "ref_img": max(sample_time, visual_augmentation),
        "cond_audio": max(audio_time, audio_augmentation),
        "ref_audio": max(audio_time, audio_augmentation),
    }
    values = sorted({sample_time, audio_time}
                    | ({segment_time["cond"]} if has_visual_conditioning else set())
                    | ({segment_time["ref_audio"]} if has_audio_conditioning else set()))
    time_row = {value: index for index, value in enumerate(values)}
    tags = {"text": 1, "video": 0, "audio": 2, "cond": 0, "ref_img": 0, "cond_audio": 2, "ref_audio": 2}
    mod_segments, text_tags = [], payload.get("text_token_tags")
    for start, stop, kind in layout.segments:
        row = time_row[segment_time[kind]] * 3
        if kind == "text" and text_tags is not None:
            token_tags, begin = text_tags.view(-1).tolist(), 0
            for index in range(1, stop - start + 1):
                if index == stop - start or token_tags[index] != token_tags[begin]:
                    mod_segments.append((start + begin, start + index, row + int(token_tags[begin])))
                    begin = index
        else:
            mod_segments.append((start, stop, row + tags[kind]))
    image_update, audio_update = layout.img_update.to(device), layout.audio_update.to(device)
    video_rows, audio_rows = patchify_video(video_x.float(), model.patch_size), pack_audio(audio_x.float())
    cond_video, cond_audio = model._cond_video_rows(payload, device), model._cond_audio_rows(payload, device)
    if cond_video is not None:
        rows = torch.empty(image_update.shape[0], video_rows.shape[1], dtype=torch.float32, device=device)
        rows[~image_update], rows[image_update] = cond_video, video_rows
        video_rows = rows
    if cond_audio is not None:
        rows = torch.empty(audio_update.shape[0], audio_rows.shape[1], dtype=torch.float32, device=device)
        rows[~audio_update], rows[audio_update] = cond_audio, audio_rows
        audio_rows = rows
    video_embed = model.video_patch_proj(video_rows).to(dtype)
    audio_embed = model.audio_patch_proj(audio_rows).to(dtype)
    text = context[0]
    if text.shape[-1] != model.hidden_size:
        text = model.token_refiner(model.condition_proj(text), transformer_options=transformer_options)
    hidden, video_offset, audio_offset = torch.empty(layout.seq_len, model.hidden_size, dtype=dtype, device=device), 0, 0
    for start, stop, kind in layout.segments:
        count = stop - start
        if kind == "text":
            hidden[start:stop] = text
        elif kind in ("cond", "ref_img", "video"):
            hidden[start:stop], video_offset = video_embed[video_offset:video_offset + count], video_offset + count
        else:
            hidden[start:stop], audio_offset = audio_embed[audio_offset:audio_offset + count], audio_offset + count
    time_values = torch.tensor(values, dtype=torch.float32, device=device)
    if model.use_adaln_curves:
        table = comfy.model_management.cast_to(model.adaln_t_table, device=device)
        position = time_values.clamp(0.0, 1.0) * (table.shape[0] - 1)
        low = position.floor().long().clamp(max=table.shape[0] - 2)
        t_emb = torch.lerp(table[low], table[low + 1], (position - low).unsqueeze(1))
    else:
        t_emb = model.time_embedder(time_values).to(dtype)
    video_seg = next((start, stop, time_row[segment_time["video"]]) for start, stop, kind in layout.segments if kind == "video")
    audio_seg = next((start, stop, time_row[segment_time["audio"]]) for start, stop, kind in layout.segments if kind == "audio")
    if state.should_forecast():
        started = _timer(state.verbose, device)
        predicted = state.forecaster.predict(sample_time, state.blend_w).to(device=device, dtype=dtype, non_blocking=True)
        if state.prediction_mode == "residual":
            predicted = hidden + predicted
        if state.verbose:
            log.info("[MiniMax H3 Spectrum] forecast step %d/%d (%s, t=%.6f, sigma=%.6f)",
                     state.step_idx + 1, state.total_steps, state.prediction_mode, sample_time, float(sigma_v))
        out = _decode(model, predicted, t_emb, video_seg, audio_seg, latent_t, lat_h, lat_w,
                      original_shape, (x[0].dtype, x[1].dtype))
        state.note_forecast()
        _timed(state.verbose, "forecast", state.step_idx, state.total_steps, started, device)
        return out

    started = _timer(state.verbose, device)
    initial = hidden.detach().clone() if state.prediction_mode == "residual" else None
    rope = rope_rotation_table(model.rope_freqs(layout.position_ids, device), dtype)
    replacements = transformer_options.get("patches_replace", {}).get("dit", {})
    queue = comfy.model_prefetch.make_prefetch_queue(list(model.blocks), device, transformer_options)
    for index, block in enumerate(model.blocks):
        comfy.model_prefetch.prefetch_queue_pop(queue, device, block)
        if ("double_block", index) in replacements:
            def original_block(args, block=block):
                return {"img": block(args["img"], args["t_emb"], args["mod_segments"], args["rope_freqs"],
                                     transformer_options=args["transformer_options"])}
            hidden = replacements[("double_block", index)](
                {"img": hidden, "t_emb": t_emb, "mod_segments": mod_segments, "rope_freqs": rope,
                 "transformer_options": transformer_options},
                {"original_block": original_block},
            )["img"]
        else:
            hidden = block(hidden, t_emb, mod_segments, rope, transformer_options=transformer_options)
        comfy.model_management.throw_exception_if_processing_interrupted()
    if queue is not None:
        comfy.model_prefetch.prefetch_queue_pop(queue, device, None)
    feature = hidden - initial if initial is not None else hidden
    if state.verbose:
        log.info("[MiniMax H3 Spectrum] real step %d/%d (%s, t=%.6f, sigma=%.6f)",
                 state.step_idx + 1, state.total_steps, state.prediction_mode, sample_time, float(sigma_v))
    out = _decode(model, hidden, t_emb, video_seg, audio_seg, latent_t, lat_h, lat_w,
                  original_shape, (x[0].dtype, x[1].dtype))
    state.note_real(sample_time, feature)
    _timed(state.verbose, "real", state.step_idx, state.total_steps, started, device)
    return out


def make_wrapper(state):
    def wrapper(apply_model, args):
        model = _require_minimax_h3(apply_model)
        original = model._forward

        def patched(x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
            return _forward_h3_spectrum(model, state, original, x, timestep, context,
                                        transformer_options, minimax_payload=minimax_payload, **kwargs)

        model._forward = patched
        try:
            return apply_model(args["input"], args["timestep"], **args["c"])
        finally:
            model._forward = original

    return wrapper
