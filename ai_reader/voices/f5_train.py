"""Fine-tune a Russian F5-TTS checkpoint on one voice. Runs as a separate process:

    python -m ai_reader.voices.f5_train --voice-dir <dir> --base misha24-v2 --epochs 60

Checkpoints go to <voice>/train/ (training resumes from there if it already has model_last.pt).
At the end, or with --export-only, the EMA weights are saved as <voice>/model.pt (fp16) and voice.json is updated.
Progress lines for the GUI start with "@@".
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import time
from pathlib import Path

TARGET_SAMPLE_RATE = 24_000
HOP_LENGTH = 256
MEL_KWARGS = {
    "n_fft": 1024,
    "hop_length": HOP_LENGTH,
    "win_length": 1024,
    "n_mel_channels": 100,
    "target_sample_rate": TARGET_SAMPLE_RATE,
    "mel_spec_type": "vocos",
}
MODEL_CFG = {"dim": 1024, "depth": 22, "heads": 16, "ff_mult": 2, "text_dim": 512, "conv_layers": 4}  # F5TTS_v1_Base
TINY_CFG = {"dim": 64, "depth": 2, "heads": 2, "ff_mult": 2, "text_dim": 32, "conv_layers": 1}  # --debug-tiny smoke test only
EXIT_OUT_OF_MEMORY = 3  # the window retries with a smaller batch


def say(*parts) -> None:
    print("@@", *parts, flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="AI Reader: дообучение F5-TTS на своём голосе")
    p.add_argument("--voice-dir", required=True)
    p.add_argument("--base", default="misha24-v2", help="id базовой модели из F5Engine.MODELS")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--batch-frames", type=int, default=3200, help="кадров мел-спектра на батч (3200 ≈ 34 с аудио)")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--bnb", action="store_true", help="8-битный Adam (bitsandbytes): меньше видеопамяти")
    p.add_argument("--workers", type=int, default=0, help="0 — данные готовятся в этом же процессе")
    p.add_argument("--export-only", action="store_true", help="только сохранить голос из последней контрольной точки")
    p.add_argument("--debug-tiny", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def base_files(base: str) -> tuple[str, str]:
    from ai_reader.tts.f5 import F5Engine, base_checkpoint

    say("status", f"Базовая модель: «{F5Engine.MODELS[base][3]}».")
    return base_checkpoint(base, lambda message: say("status", message))


def link_or_copy(src: str, dst: Path) -> None:
    if dst.exists():
        return
    src = os.path.realpath(src)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def drop_broken_checkpoint(ckpt_dir: Path) -> None:
    """F5-TTS writes model_last.pt in place, so a crash or power-off during a save leaves a truncated file
    that breaks every later start. torch checkpoints are zip archives; a cut-off one has no central directory."""
    import zipfile

    last = ckpt_dir / "model_last.pt"
    if last.is_file() and not zipfile.is_zipfile(last):
        last.unlink()
        say("status", "Последняя контрольная точка повреждена (обучение прервали во время сохранения) — "
                      "удалена, начинаю с базовой модели.")


def build_dataset(voice):
    from datasets import Dataset as HFDataset
    from f5_tts.model.dataset import CustomDataset
    from f5_tts.model.utils import convert_char_to_pinyin

    clips = [c for c in voice.enabled_clips() if 0.5 <= c.duration <= 30]
    if len(clips) < 5:
        raise SystemExit(f"Слишком мало фрагментов для обучения: {len(clips)} (нужно хотя бы 5, лучше от 100)")
    texts = [c.text.strip() for c in clips]
    data = {
        "audio_path": [str(voice.path(c.file)) for c in clips],
        "text": convert_char_to_pinyin(texts, polyphone=True),
        "duration": [float(c.duration) for c in clips],
    }
    hf = HFDataset.from_dict(data)
    return CustomDataset(hf, durations=data["duration"], **MEL_KWARGS), clips


def load_batches_in_process() -> None:
    """Worker processes hand batches over through Windows file mappings. When the page file is full, a worker
    fails to share a batch (error 1455), the training process never gets it, and waits forever without an error.
    Preparing a batch takes milliseconds next to a training step, so the training process can do it itself."""
    import f5_tts.model.trainer as f5_trainer
    from torch.utils.data import DataLoader

    def loader(*args, **kwargs):
        kwargs.update(num_workers=0, persistent_workers=False)
        return DataLoader(*args, **kwargs)

    f5_trainer.DataLoader = loader


def export_model(voice, ckpt_dir: Path) -> bool:
    import torch

    last = ckpt_dir / "model_last.pt"
    if not last.is_file():
        say("status", "Нет контрольной точки model_last.pt — экспортировать нечего.")
        return False
    say("status", "Сохранение голоса…")
    ckpt = torch.load(last, map_location="cpu", weights_only=True)
    ema = {
        k: (v.half() if torch.is_floating_point(v) else v)
        for k, v in ckpt["ema_model_state_dict"].items()
    }
    tmp = voice.dir / "model.pt.tmp"
    torch.save({"ema_model_state_dict": ema}, tmp)
    os.replace(tmp, voice.dir / "model.pt")
    voice.model = "model.pt"
    voice.trained_updates = int(ckpt.get("update", 0))
    voice.trained_seconds = round(voice.total_seconds(), 1)
    voice.save()
    say("exported", voice.trained_updates)
    return True


def main(argv=None) -> int:
    args = parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    from ai_reader.gpu_limit import throttle
    from ai_reader.paths import use_models_dir
    from ai_reader.voices.library import Voice

    use_models_dir()  # same caches as the app when run by hand
    voice = Voice.load(Path(args.voice_dir))
    ckpt_dir = voice.train_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    drop_broken_checkpoint(ckpt_dir)

    if args.export_only:
        return 0 if export_model(voice, ckpt_dir) else 1

    import torch
    from f5_tts.model import CFM, DiT, Trainer
    from f5_tts.model.utils import get_tokenizer

    if args.debug_tiny:
        vocab_path = str(voice.train_dir / "vocab.txt")
        chars = sorted({ch for c in voice.enabled_clips() for ch in c.text} | {" "})
        Path(vocab_path).write_text("\n".join(chars) + "\n", encoding="utf-8")
        cfg = TINY_CFG
    else:
        marker = voice.train_dir / "base_model.txt"
        if (ckpt_dir / "model_last.pt").exists() and marker.is_file() and marker.read_text().strip() != args.base:
            raise SystemExit(
                f"Обучение этого голоса начато с базовой модели «{marker.read_text().strip()}». "
                "Выберите её же или нажмите «Удалить файлы обучения», чтобы начать заново."
            )
        marker.write_text(args.base)
        voice.base_model = args.base
        voice.save()
        ckpt_path, vocab_path = base_files(args.base)
        if not (ckpt_dir / "model_last.pt").exists():
            link_or_copy(ckpt_path, ckpt_dir / ("pretrained_" + os.path.basename(ckpt_path)))
        cfg = MODEL_CFG

    vocab_char_map, vocab_size = get_tokenizer(vocab_path, "custom")
    dataset, clips = build_dataset(voice)
    seconds = sum(c.duration for c in clips)

    total_frames = seconds * TARGET_SAMPLE_RATE / HOP_LENGTH
    batches = max(1, math.ceil(total_frames / args.batch_frames))
    updates = math.ceil(batches / args.grad_accum) * args.epochs
    warmup = max(10, min(int(updates * 0.05), 1000))
    # often: a PC that switches off mid-training loses at most a few minutes (a checkpoint is ~5 GB, ~15 s to write)
    save_every = max(20, min(100, updates // 20))
    resumed = (ckpt_dir / "model_last.pt").exists()
    say("status", f"Данные: {len(clips)} фрагментов, {seconds / 60:.1f} мин речи; базовая модель {args.base}.")
    say("status", f"План: {args.epochs} эпох × {batches} батчей = {updates} шагов; батч {args.batch_frames} кадров, "
                  f"скорость обучения {args.learning_rate:g}; контрольная точка каждые {save_every} шагов.")
    say("status", "Продолжаю с последней контрольной точки." if resumed else "Начинаю с базовой модели.")

    mixed = "no"
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        mixed = "bf16" if torch.cuda.is_bf16_supported() and props.major >= 8 else ("fp16" if props.major >= 7 else "no")
        free, total = torch.cuda.mem_get_info()
        say("status", f"Видеокарта: {props.name}, свободно {free / 2**30:.1f} из {total / 2**30:.1f} ГБ, "
                      f"точность {mixed}, PyTorch {torch.__version__}.")
    else:
        say("status", "Видеокарта не найдена — обучение на CPU будет очень долгим.")

    model = CFM(
        transformer=DiT(**cfg, text_num_embeds=vocab_size, mel_dim=MEL_KWARGS["n_mel_channels"]),
        mel_spec_kwargs=MEL_KWARGS,
        vocab_char_map=vocab_char_map,
    )
    throttle(model, on_gpu=torch.cuda.is_available())  # one forward = one training step (with its backward)
    trainer = Trainer(
        model,
        args.epochs,
        args.learning_rate,
        num_warmup_updates=warmup,
        save_per_updates=10**9,
        keep_last_n_checkpoints=0,
        last_per_updates=save_every,
        checkpoint_path=str(ckpt_dir),
        batch_size_per_gpu=args.batch_frames,
        batch_size_type="frame",
        max_samples=64,
        grad_accumulation_steps=args.grad_accum,
        max_grad_norm=1.0,
        logger=None,
        bnb_optimizer=args.bnb,
        accelerate_kwargs={"mixed_precision": mixed},
    )
    started = time.time()
    say("status", "Обучение началось. Первые шаги идут медленнее, дальше скорость выравнивается.")
    try:
        # saves model_last.pt every save_every steps and at the end
        if args.workers <= 0:
            load_batches_in_process()
        trainer.train(dataset, num_workers=max(1, args.workers), resumable_with_seed=666)
    except torch.cuda.OutOfMemoryError:
        # the window lowers the batch and starts again; training continues from the last checkpoint
        say("oom", f"Не хватило видеопамяти при батче {args.batch_frames} кадров.")
        return EXIT_OUT_OF_MEMORY
    say("status", f"Обучение завершено за {(time.time() - started) / 60:.0f} мин.")
    del trainer, model
    return 0 if export_model(voice, ckpt_dir) else 1


def run(argv=None) -> int:
    """main() with every failure reported as an "@@ error" line the window can show as it is."""
    try:
        return main(argv)
    except SystemExit as stop:
        if isinstance(stop.code, str):
            say("error", stop.code)
            return 1
        raise
    except Exception as error:
        import traceback

        traceback.print_exc()
        say("error", f"{error.__class__.__name__}: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(run())
