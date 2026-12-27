# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 27/12/2569 BE (27 December 2026 CE)
# 2. File     : train.py
# 3. Version  : 3.5
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by RVC-Project
# 5. Location : infer\modules\train\train.py
# 6. Changes  :
#    - v3.0: 100% dataset segment coverage, grad norm clipping, warmup, auto best-studio export.
#    - v3.1: Silenced noisy DEBUG/tensor/matplotlib/mel_processing/hps logs on CMD;
#            added clean divider bars with emoji status focused strictly on Epoch progress.
#    - v3.2: Auto-detect v1/v2 from filelist feature folder (3_feature768 vs 3_feature256)
#            and auto-resolve matching pretrained G/D before loading (fixes size mismatch RuntimeError).
#    - v3.3: Guard 0-batch DataLoader / bucket filtering, fix stuck FP16 GradScaler on NaN
#            discriminator loss, auto-fallback to FP32 if an entire epoch skips all batches,
#            and show concise dataset/batch/step counts on startup and Epoch lines.
#    - v3.5: Align training dynamics with original RVC (commons.clip_grad_value_, disable
#            cudnn.benchmark for variable-length batches, safe min_frames bucket boundaries,
#            FP32 mel L1 loss, TensorBoard scalar logging), add graceful stop-and-save signal
#            (logs/<exp>/.stop_training), and verify/update usable assets/weights/<name>.pth.
# ==============================================================================

import ctypes
import os
import time
import signal
import sys
import logging
import warnings

warnings.filterwarnings("ignore")
import datetime

now_dir = os.getcwd()
if now_dir not in sys.path:
    sys.path.insert(0, now_dir)

# ป้องกันโพรเซสฝึกสอนหยุดทำงานเมื่อปิดหน้าเว็บเบราว์เซอร์
if hasattr(signal, "SIGPIPE"):
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
if hasattr(signal, "SIGHUP"):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

# ปิด Log รกๆ จากไลบรารีภายนอกและโมดูล tensor/matplotlib ทันที
for _noisy_lib in (
    "matplotlib",
    "matplotlib.font_manager",
    "PIL",
    "numba",
    "urllib3",
    "asyncio",
    "infer.lib.train.mel_processing",
    "infer.lib.infer_pack.models",
    "infer.lib.infer_pack",
    "fairseq",
):
    logging.getLogger(_noisy_lib).setLevel(logging.ERROR)

from random import randint
from time import sleep, time as ttime

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from infer.lib.train import utils
from infer.lib.train.data_utils import (
    DistributedBucketSampler,
    TextAudioCollate,
    TextAudioCollateMultiNSFsid,
    TextAudioLoader,
    TextAudioLoaderMultiNSFsid,
)
from infer.lib.train import losses, mel_processing, process_ckpt
from infer.lib.infer_pack import commons

from infer.modules.train.rvc_train_utils import (
    CheckpointHelper,
    DeviceHelper,
    GpuDataCache,
    MuteDatasetHelper,
    load_pretrained,
    resolve_matching_pretrained,
)

LINE_SEP = "-" * 84
logger = logging.getLogger(__name__)
global_step = 0


def _silence_noisy_loggers() -> None:
    """บังคับปิด DEBUG log ของ mel_processing, matplotlib และ root logger หลัง utils.get_logger()"""
    logging.getLogger().setLevel(logging.WARNING)
    for name in (
        "matplotlib",
        "matplotlib.font_manager",
        "PIL",
        "numba",
        "urllib3",
        "asyncio",
        "infer.lib.train.mel_processing",
        "infer.lib.infer_pack.models",
        "infer.lib.infer_pack",
        "fairseq",
    ):
        logging.getLogger(name).setLevel(logging.ERROR)


def _install_safe_stream_guard() -> None:
    """ป้องกัน BrokenPipeError เมื่อหน้าเว็บ Gradio หรือเบราว์เซอร์ปิดตัวลงระหว่างการเทรน"""
    if os.name == "nt":
        try:
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass
    try:
        safe_threads = max(1, (os.cpu_count() or 2) - 1)
        torch.set_num_threads(safe_threads)
        os.environ.setdefault("OMP_NUM_THREADS", str(safe_threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(safe_threads))
    except Exception:
        pass
    class _ResilientStream:
        def __init__(self, stream):
            self._stream = stream

        def write(self, data):
            if self._stream is None:
                return 0
            try:
                return self._stream.write(data)
            except (BrokenPipeError, OSError, ValueError):
                return 0

        def flush(self):
            if self._stream is None:
                return
            try:
                self._stream.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass

        def isatty(self):
            return False

    if sys.stdout is not None:
        sys.stdout = _ResilientStream(sys.stdout)
    if sys.stderr is not None:
        sys.stderr = _ResilientStream(sys.stderr)


class EpochRecorder:
    def __init__(self):
        self.last_time = ttime()

    def record(self):
        now_time = ttime()
        elapsed_time = now_time - self.last_time
        self.last_time = now_time
        elapsed_str = str(datetime.timedelta(seconds=int(elapsed_time)))
        current_time = datetime.datetime.now().strftime("%H:%M:%S")
        return f"[{current_time}] | ใช้เวลา {elapsed_str}"


def _create_models(hps, device):
    """สร้าง Generator และ Discriminator ตามเวอร์ชัน v1/v2 และ if_f0"""
    if hps.version == "v1":
        from infer.lib.infer_pack.models import (
            MultiPeriodDiscriminator,
            SynthesizerTrnMs256NSFsid as RVC_Model_f0,
            SynthesizerTrnMs256NSFsid_nono as RVC_Model_nof0,
        )
    else:
        from infer.lib.infer_pack.models import (
            SynthesizerTrnMs768NSFsid as RVC_Model_f0,
            SynthesizerTrnMs768NSFsid_nono as RVC_Model_nof0,
            MultiPeriodDiscriminatorV2 as MultiPeriodDiscriminator,
        )

    common_kwargs = {
        "is_half": hps.train.fp16_run,
        **hps.model,
    }

    if hps.if_f0 == 1:
        net_g = RVC_Model_f0(
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            **common_kwargs,
            sr=hps.sample_rate,
        )
    else:
        net_g = RVC_Model_nof0(
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            **common_kwargs,
        )

    net_d = MultiPeriodDiscriminator(hps.model.use_spectral_norm)
    return net_g.to(device), net_d.to(device)


def _flush_logger(log) -> None:
    """บังคับเขียน Log ลงดิสก์ทันทีเพื่อให้ WebUI แสดงความคืบหน้าแบบเรียลไทม์"""
    if log is None:
        return
    for hdl in getattr(log, "handlers", []):
        try:
            hdl.flush()
        except OSError:
            pass


def _create_train_loader(hps, rank, n_gpus, log=None):
    """สร้าง DataLoader ตาม if_f0 พร้อม DistributedBucketSampler ที่ครอบคลุมความยาวเสียงทุกชิ้น"""
    if rank == 0:
        MuteDatasetHelper.ensure_mute_assets(
            hps.data.training_files,
            hps.data.sampling_rate,
            version=hps.version,
            use_f0=(hps.if_f0 == 1),
            log=log,
        )

    if hps.if_f0 == 1:
        train_dataset = TextAudioLoaderMultiNSFsid(hps.data.training_files, hps.data)
        collate_fn = TextAudioCollateMultiNSFsid()
    else:
        train_dataset = TextAudioLoader(hps.data.training_files, hps.data)
        collate_fn = TextAudioCollate()

    if len(train_dataset) == 0:
        raise RuntimeError(
            f"❌ [ERR] ไม่พบข้อมูลเสียงใน filelist ({hps.data.training_files}) กรุณาตรวจสอบขั้นตอนเตรียมข้อมูลและสกัดฟีเจอร์"
        )

    effective_bs = min(int(hps.train.batch_size), max(1, len(train_dataset) // max(1, n_gpus)))
    min_frames = max(32, int(hps.train.segment_size) // max(1, int(hps.data.hop_length)))
    bucket_boundaries = [
        min_frames, 300, 400, 500, 600, 700, 800, 900, 1000, 1600, 2400, 4000
    ]
    train_sampler = DistributedBucketSampler(
        train_dataset,
        effective_bs * n_gpus,
        bucket_boundaries,
        num_replicas=n_gpus,
        rank=rank,
        shuffle=True,
    )

    if len(train_sampler) == 0:
        raise RuntimeError(
            f"❌ [ERR] DataLoader ไม่มี batch ให้เทรน (พบ {len(train_dataset)} คลิป แต่ถูกคัดออกโดย bucket_boundaries) กรุณาตรวจสอบความยาวไฟล์เสียงใน 0_gt_wavs"
        )

    if rank == 0 and log is not None:
        log.info(
            f"📊 [DATA] {len(train_dataset)} clips | {len(train_sampler)} batches/epoch | bs={effective_bs} | {hps.version} {hps.sample_rate} | cache_gpu={bool(hps.if_cache_data_in_gpu)}"
        )

    has_cuda = torch.cuda.is_available()
    is_win = os.name == "nt"
    # Windows Embedded Python: force num_workers=0 to prevent multiprocessing spawn deadlock
    num_workers = 0 if is_win else 4
    loader_kwargs = {
        "num_workers": num_workers,
        "shuffle": False,
        "pin_memory": has_cuda,
        "collate_fn": collate_fn,
        "batch_sampler": train_sampler,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4

    return DataLoader(train_dataset, **loader_kwargs)


def main():
    _install_safe_stream_guard()
    hps = utils.get_hparams()
    os.environ["CUDA_VISIBLE_DEVICES"] = hps.gpus.replace("-", ",")

    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False

    n_gpus = len(hps.gpus.split("-"))
    if not torch.cuda.is_available():
        n_gpus = 1

    visible = torch.cuda.device_count()
    if torch.cuda.is_available() and n_gpus > visible:
        n_gpus = max(1, visible)

    main_logger = utils.get_logger(hps.model_dir)
    _silence_noisy_loggers()
    main_logger.setLevel(logging.INFO)

    target_epochs = int(getattr(hps, "total_epoch", getattr(hps.train, "epochs", 200)))
    main_logger.info(LINE_SEP)
    main_logger.info(
        f"🚀 [TRAIN] เริ่มฝึกสอนโมเดล '{hps.name}' | เป้าหมาย: {target_epochs} Epochs | Save ทุกๆ {hps.save_every_epoch} Epochs"
    )
    main_logger.info(LINE_SEP)

    if n_gpus <= 1:
        try:
            _flush_logger(main_logger)
            run(0, 1, hps, main_logger)
        except Exception as _train_exc:
            import traceback as _tb
            main_logger.error(f"❌ [FATAL] เกิดข้อผิดพลาดระหว่างฝึกสอนโมเดล: {_train_exc}\n{_tb.format_exc()}")
            _flush_logger(main_logger)
            raise
        return

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(randint(20000, 55555))

    children = []
    for i in range(n_gpus):
        subproc = mp.Process(target=run, args=(i, n_gpus, hps))
        children.append(subproc)
        subproc.start()

    for subproc in children:
        subproc.join()


def run(rank, n_gpus, hps, logger: logging.Logger = None):
    global global_step
    _install_safe_stream_guard()

    if logger is None:
        logger = utils.get_logger(hps.model_dir) if rank == 0 else logging.getLogger(__name__)
    _silence_noisy_loggers()
    if rank == 0:
        logger.setLevel(logging.INFO)

    device = DeviceHelper.get_device(rank)
    if device.type == "cpu":
        hps.train.fp16_run = False

    if n_gpus > 1:
        backend = DeviceHelper.select_ddp_backend()
        dist.init_process_group(
            backend=backend, init_method="env://", world_size=n_gpus, rank=rank
        )

    torch.manual_seed(hps.train.seed)
    DeviceHelper.set_device(rank)

    if rank == 0:
        writer = SummaryWriter(log_dir=hps.model_dir)
        writer_eval = SummaryWriter(log_dir=os.path.join(hps.model_dir, "eval"))
    else:
        writer = writer_eval = None

    # Auto-align hps.version with actual HuBERT feature dir in filelist.txt (3_feature768 -> v2, 3_feature256 -> v1)
    try:
        if os.path.isfile(hps.data.training_files):
            with open(hps.data.training_files, "r", encoding="utf-8", errors="replace") as _fl:
                _sample = _fl.read(4096).replace("\\", "/")
            if "3_feature768" in _sample:
                hps.version = "v2"
            elif "3_feature256" in _sample:
                hps.version = "v1"
    except OSError:
        pass

    if rank == 0:
        logger.info(
            f"⚙️ [INIT] อุปกรณ์ฝึกสอน: {device} | FP16={hps.train.fp16_run} | กำลังเตรียมชุดข้อมูล..."
        )
        _flush_logger(logger)
    train_loader = _create_train_loader(hps, rank, n_gpus, log=logger)
    if rank == 0:
        logger.info(f"🧠 [INIT] กำลังสร้างและโหลดโมเดล RVC เข้าสู่ {device}...")
        _flush_logger(logger)
    net_g, net_d = _create_models(hps, device)

    optim_g = torch.optim.AdamW(
        net_g.parameters(),
        hps.train.learning_rate,
        betas=hps.train.betas,
        eps=hps.train.eps,
    )
    optim_d = torch.optim.AdamW(
        net_d.parameters(),
        hps.train.learning_rate,
        betas=hps.train.betas,
        eps=hps.train.eps,
    )

    if n_gpus > 1:
        if torch.cuda.is_available():
            net_g = DDP(net_g, device_ids=[rank])
            net_d = DDP(net_d, device_ids=[rank])
        else:
            net_g = DDP(net_g)
            net_d = DDP(net_d)

    GradScaler, autocast = DeviceHelper.setup_amp()
    scaler = GradScaler(enabled=hps.train.fp16_run)

    # --- Resume / Pretrained ---
    epoch_str = 1
    global_step = 0
    is_fresh_start = False
    try:
        _, _, _, epoch_str = CheckpointHelper.load_checkpoint(
            CheckpointHelper.latest_checkpoint_path(hps.model_dir, "D_*.pth"),
            net_d,
            optim_d,
        )
        _, _, _, epoch_str = CheckpointHelper.load_checkpoint(
            CheckpointHelper.latest_checkpoint_path(hps.model_dir, "G_*.pth"),
            net_g,
            optim_g,
        )
        global_step = max(0, (epoch_str - 1) * len(train_loader))
        if rank == 0:
            logger.info(f"🔄 [RESUME] ดำเนินการฝึกสอนต่อจาก Epoch {epoch_str}")
    except (FileNotFoundError, RuntimeError, ValueError, KeyError):
        epoch_str = 1
        global_step = 0
        is_fresh_start = True
        pg_path = resolve_matching_pretrained(
            hps.pretrainG, hps.version, hps.sample_rate, hps.if_f0, is_generator=True
        )
        pd_path = resolve_matching_pretrained(
            hps.pretrainD, hps.version, hps.sample_rate, hps.if_f0, is_generator=False
        )
        load_pretrained(net_g, pg_path, logger)
        load_pretrained(net_d, pd_path, logger)

    total_epochs = int(getattr(hps, "total_epoch", getattr(hps.train, "epochs", 200)))

    stop_signal_path = os.path.join(hps.model_dir, ".stop_training")
    if rank == 0 and os.path.isfile(stop_signal_path):
        try:
            os.remove(stop_signal_path)
        except OSError:
            pass

    if epoch_str > total_epochs:
        if rank == 0:
            _, saved_path = _export_inference_weight(net_g, hps, hps.name, total_epochs, logger)
            logger.info(LINE_SEP)
            logger.info(f"🎉 [COMPLETE] ฝึกสอนครบ {total_epochs} Epochs แล้ว | โมเดล: {saved_path}")
            logger.info(LINE_SEP)
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
        return

    for opt in (optim_g, optim_d):
        for group in opt.param_groups:
            group.setdefault("initial_lr", hps.train.learning_rate)

    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(
        optim_g, gamma=hps.train.lr_decay, last_epoch=epoch_str - 2
    )
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(
        optim_d, gamma=hps.train.lr_decay, last_epoch=epoch_str - 2
    )

    cache = GpuDataCache(
        enabled=hps.if_cache_data_in_gpu,
        use_f0=hps.if_f0 == 1,
        device=device,
    )

    warmup_steps = min(40, max(10, len(train_loader) * 2)) if is_fresh_start else 0
    quality_tracker = {
        "best_mel_ema": float("inf"),
        "current_mel_ema": None,
        "best_epoch": 0,
        "min_best_epoch": max(10, int(total_epochs * 0.15)),
        "warmup_steps": warmup_steps,
        "base_lr": float(hps.train.learning_rate),
    }

    try:
        for epoch in range(epoch_str, total_epochs + 1):
            stopped_gracefully = train_and_evaluate(
                rank,
                epoch,
                hps,
                net_g,
                net_d,
                optim_g,
                optim_d,
                scheduler_g,
                scheduler_d,
                scaler,
                train_loader,
                logger,
                writer,
                writer_eval,
                cache,
                device,
                autocast,
                total_epochs,
                quality_tracker,
            )
            scheduler_g.step()
            scheduler_d.step()

            if stopped_gracefully or epoch >= total_epochs:
                break
    finally:
        cache.clear()
        if writer is not None:
            writer.close()
        if writer_eval is not None:
            writer_eval.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _stop_signal_exists(model_dir: str) -> bool:
    return os.path.isfile(os.path.join(model_dir, ".stop_training"))


def _export_inference_weight(net_g, hps, save_name: str, epoch: int, logger) -> tuple:
    """ส่งออกโมเดล .pth สำหรับนำไปใช้แปลงเสียงทันที พร้อมตรวจสอบไฟล์จริงบนดิสก์"""
    ckpt = net_g.module.state_dict() if hasattr(net_g, "module") else net_g.state_dict()
    res = process_ckpt.savee(
        ckpt, hps.sample_rate, hps.if_f0, save_name, epoch, hps.version, hps
    )
    weight_path = os.path.abspath(process_ckpt.get_weight_path(save_name))
    if res == "Success." and os.path.isfile(weight_path) and os.path.getsize(weight_path) > 0:
        size_mb = os.path.getsize(weight_path) / (1024 * 1024)
        if logger is not None:
            logger.info(
                f"📦 [WEIGHT] บันทึกโมเดลพร้อมใช้งาน: {weight_path} ({size_mb:.2f} MB)"
            )
            _flush_logger(logger)
        return True, weight_path
    if logger is not None:
        logger.error(f"❌ [ERR] บันทึกโมเดล {save_name}.pth ไม่สำเร็จ: {res}")
        _flush_logger(logger)
    return False, str(res)


def _save_checkpoints_and_weight(
    net_g, net_d, optim_g, optim_d, hps, epoch: int, step: int, logger, reason: str = "CHECKPOINT"
) -> None:
    """บันทึก Checkpoint (G/D) และส่งออกไฟล์ .pth ที่พร้อมนำไปใช้เรนเดอร์ทันที"""
    current_lr = float(optim_g.param_groups[0]["lr"])
    if hps.if_latest == 0:
        g_path = os.path.join(hps.model_dir, f"G_{step}.pth")
        d_path = os.path.join(hps.model_dir, f"D_{step}.pth")
    else:
        g_path = os.path.join(hps.model_dir, "G_2333333.pth")
        d_path = os.path.join(hps.model_dir, "D_2333333.pth")

    CheckpointHelper.save_checkpoint(net_g, optim_g, current_lr, epoch, g_path)
    CheckpointHelper.save_checkpoint(net_d, optim_d, current_lr, epoch, d_path)
    if logger is not None:
        logger.info(f"💾 [{reason}] บันทึกจุดพักการฝึกสอน Epoch {epoch} (step={step}) เรียบร้อยค่ะ")
        _flush_logger(logger)

    if reason == "STOP-SAVE":
        _export_inference_weight(net_g, hps, hps.name, epoch, logger)
    elif hps.save_every_weights == "1":
        _export_inference_weight(net_g, hps, f"{hps.name}_e{epoch}_s{step}", epoch, logger)
        _export_inference_weight(net_g, hps, hps.name, epoch, logger)


def train_and_evaluate(
    rank,
    epoch,
    hps,
    net_g,
    net_d,
    optim_g,
    optim_d,
    scheduler_g,
    scheduler_d,
    scaler,
    train_loader,
    logger,
    writer,
    writer_eval,
    cache,
    device,
    autocast,
    total_epochs=None,
    quality_tracker=None,
):
    global global_step

    target_epochs = total_epochs if total_epochs is not None else int(getattr(hps, "total_epoch", hps.train.epochs))
    net_g.train()
    net_d.train()

    train_loader.batch_sampler.set_epoch(epoch)

    data_iterator = cache.iter_epoch(train_loader, epoch)
    epoch_recorder = EpochRecorder()

    epoch_mel_sum = 0.0
    epoch_valid_steps = 0
    epoch_skipped_steps = 0
    total_batches = len(train_loader)
    warmup_steps = quality_tracker["warmup_steps"] if quality_tracker else 0
    base_lr = quality_tracker["base_lr"] if quality_tracker else float(hps.train.learning_rate)
    step_log_interval = max(1, total_batches // 5)
    epoch_start_t = time.perf_counter()
    last_step_log_t = epoch_start_t

    if rank == 0:
        logger.info(
            f"▶️ [EPOCH-START] เริ่ม Epoch {epoch}/{target_epochs} ({total_batches} steps)..."
        )
        _flush_logger(logger)

    for _batch_idx, info in data_iterator:
        if warmup_steps > 0 and global_step < warmup_steps:
            warmup_scale = 0.25 + 0.75 * ((global_step + 1) / float(warmup_steps))
            warm_lr = base_lr * warmup_scale
            for group in optim_g.param_groups:
                group["lr"] = warm_lr
            for group in optim_d.param_groups:
                group["lr"] = warm_lr

        if hps.if_f0 == 1:
            (
                phone,
                phone_lengths,
                pitch,
                pitchf,
                spec,
                spec_lengths,
                wave,
                wave_lengths,
                sid,
            ) = info
        else:
            (
                phone,
                phone_lengths,
                spec,
                spec_lengths,
                wave,
                wave_lengths,
                sid,
            ) = info

        if not cache:
            phone = phone.to(device, non_blocking=True)
            phone_lengths = phone_lengths.to(device, non_blocking=True)
            if hps.if_f0 == 1:
                pitch = pitch.to(device, non_blocking=True)
                pitchf = pitchf.to(device, non_blocking=True)
            sid = sid.to(device, non_blocking=True)
            spec = spec.to(device, non_blocking=True)
            spec_lengths = spec_lengths.to(device, non_blocking=True)
            wave = wave.to(device, non_blocking=True)
            wave_lengths = wave_lengths.to(device, non_blocking=True)

        with autocast(enabled=hps.train.fp16_run):
            if hps.if_f0 == 1:
                (
                    y_hat,
                    ids_slice,
                    x_mask,
                    z_mask,
                    (z, z_p, m_p, logs_p, m_q, logs_q),
                ) = net_g(
                    phone, phone_lengths, pitch, pitchf, spec, spec_lengths, sid
                )
            else:
                (
                    y_hat,
                    ids_slice,
                    x_mask,
                    z_mask,
                    (z, z_p, m_p, logs_p, m_q, logs_q),
                ) = net_g(phone, phone_lengths, spec, spec_lengths, sid)

            mel = mel_processing.spec_to_mel_torch(
                spec,
                hps.data.filter_length,
                hps.data.n_mel_channels,
                hps.data.sampling_rate,
                hps.data.mel_fmin,
                hps.data.mel_fmax,
            )
            y_mel = commons.slice_segments(
                mel, ids_slice, hps.train.segment_size // hps.data.hop_length
            )

            with autocast(enabled=False):
                y_hat_mel = mel_processing.mel_spectrogram_torch(
                    y_hat.float().squeeze(1),
                    hps.data.filter_length,
                    hps.data.n_mel_channels,
                    hps.data.sampling_rate,
                    hps.data.hop_length,
                    hps.data.win_length,
                    hps.data.mel_fmin,
                    hps.data.mel_fmax,
                )

            if hps.train.fp16_run:
                y_hat_mel = y_hat_mel.half()

            wave = commons.slice_segments(
                wave, ids_slice * hps.data.hop_length, hps.train.segment_size
            )

            y_d_hat_r, y_d_hat_g, _, _ = net_d(wave, y_hat.detach())
            with autocast(enabled=False):
                loss_disc, losses_disc_r, losses_disc_g = losses.discriminator_loss(
                    y_d_hat_r, y_d_hat_g
                )

        if not torch.isfinite(loss_disc):
            optim_d.zero_grad(set_to_none=True)
            if hps.train.fp16_run:
                scaler.update(max(1.0, float(scaler.get_scale()) * 0.5))
            epoch_skipped_steps += 1
            global_step += 1
            continue

        optim_d.zero_grad(set_to_none=True)
        scaler.scale(loss_disc).backward()
        scaler.unscale_(optim_d)
        grad_norm_d = commons.clip_grad_value_(net_d.parameters(), None)
        scaler.step(optim_d)

        with autocast(enabled=hps.train.fp16_run):
            y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(wave, y_hat)
            with autocast(enabled=False):
                loss_mel = F.l1_loss(y_mel.float(), y_hat_mel.float()) * hps.train.c_mel
                loss_kl = losses.kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * hps.train.c_kl
                loss_fm = losses.feature_loss(fmap_r, fmap_g)
                loss_gen, losses_gen = losses.generator_loss(y_d_hat_g)
                loss_gen_all = loss_gen + loss_fm + loss_mel + loss_kl

        if not torch.isfinite(loss_gen_all):
            optim_g.zero_grad(set_to_none=True)
            scaler.update()
            epoch_skipped_steps += 1
            global_step += 1
            continue

        optim_g.zero_grad(set_to_none=True)
        scaler.scale(loss_gen_all).backward()
        scaler.unscale_(optim_g)
        grad_norm_g = commons.clip_grad_value_(net_g.parameters(), None)
        scaler.step(optim_g)
        scaler.update()

        mel_val = float(loss_mel.item())
        epoch_mel_sum += mel_val
        epoch_valid_steps += 1

        if rank == 0 and writer is not None and (global_step % max(1, int(hps.train.log_interval)) == 0):
            lr_now = float(optim_g.param_groups[0]["lr"])
            utils.summarize(
                writer=writer,
                global_step=global_step,
                scalars={
                    "loss/g/total": float(loss_gen_all.item()),
                    "loss/d/total": float(loss_disc.item()),
                    "loss/g/fm": float(loss_fm.item()),
                    "loss/g/mel": min(75.0, mel_val),
                    "loss/g/kl": min(9.0, float(loss_kl.item())),
                    "learning_rate": lr_now,
                    "grad_norm_d": float(grad_norm_d),
                    "grad_norm_g": float(grad_norm_g),
                },
            )

        global_step += 1

        if rank == 0:
            now_t = time.perf_counter()
            step_num = _batch_idx + 1
            if (
                step_num == 1
                or step_num == total_batches
                or (step_num % step_log_interval == 0)
                or (now_t - last_step_log_t >= 15.0)
            ):
                last_step_log_t = now_t
                step_pct = min(100.0, (step_num / max(1, total_batches)) * 100.0)
                logger.info(
                    f"⏳ [STEP] Epoch {epoch}/{target_epochs} | Step {step_num}/{total_batches} ({step_pct:.0f}%) | mel={mel_val:.3f} | {now_t - epoch_start_t:.1f}s"
                )
                _flush_logger(logger)

        if _stop_signal_exists(hps.model_dir):
            if rank == 0:
                logger.info(
                    f"🛑 [STOP-SIGNAL] ได้รับคำสั่งหยุดแบบบันทึกโมเดลที่ Epoch {epoch}/{target_epochs} Step {_batch_idx + 1}/{total_batches}..."
                )
                _save_checkpoints_and_weight(
                    net_g, net_d, optim_g, optim_d, hps, epoch, global_step, logger, reason="STOP-SAVE"
                )
                try:
                    os.remove(os.path.join(hps.model_dir, ".stop_training"))
                except OSError:
                    pass
                logger.info(
                    f"✅ [STOP-DONE] บันทึกโมเดล '{hps.name}.pth' พร้อมใช้งานและหยุดการฝึกสอนอย่างปลอดภัยแล้ว!"
                )
                _flush_logger(logger)
            return True

    # --- Auto Best-Studio Model Tracking ---
    avg_epoch_mel = epoch_mel_sum / max(1, epoch_valid_steps)
    if rank == 0 and quality_tracker is not None and epoch_valid_steps > 0:
        prev_ema = quality_tracker["current_mel_ema"]
        mel_ema = avg_epoch_mel if prev_ema is None else (0.7 * prev_ema + 0.3 * avg_epoch_mel)
        quality_tracker["current_mel_ema"] = mel_ema

        if (
            epoch >= quality_tracker["min_best_epoch"]
            and mel_ema < (quality_tracker["best_mel_ema"] - 0.05)
        ):
            quality_tracker["best_mel_ema"] = mel_ema
            quality_tracker["best_epoch"] = epoch
            _export_inference_weight(net_g, hps, f"{hps.name}_best_studio", epoch, logger)

    # --- Save checkpoint ตามรอบที่กำหนด ---
    if epoch % hps.save_every_epoch == 0 and rank == 0:
        _save_checkpoints_and_weight(
            net_g, net_d, optim_g, optim_d, hps, epoch, global_step, logger, reason="CHECKPOINT"
        )

    if epoch_valid_steps == 0 and epoch_skipped_steps > 0 and hps.train.fp16_run:
        hps.train.fp16_run = False
        if rank == 0:
            logger.warning(
                f"⚠️ [FP16->FP32] Epoch {epoch} ข้ามครบทั้ง {epoch_skipped_steps} batches (NaN/Inf) — สลับเป็น FP32 อัตโนมัติ"
            )

    # แสดงผลเฉพาะ Epoch ปัจจุบัน เปอร์เซ็นต์ จำนวน step และเวลาที่ใช้ (ไม่พ่น tensor/loss รกตา)
    if rank == 0:
        pct = min(100.0, (epoch / max(1, target_epochs)) * 100.0)
        skip_tag = f" | skip={epoch_skipped_steps}" if epoch_skipped_steps > 0 else ""
        logger.info(
            f"🏋️ [EPOCH] {epoch}/{target_epochs} ({pct:.1f}%) | steps={epoch_valid_steps}/{total_batches}{skip_tag} | {epoch_recorder.record()}"
        )
        _flush_logger(logger)

    # --- Training done ---
    if epoch >= target_epochs and rank == 0:
        _, saved_path = _export_inference_weight(net_g, hps, hps.name, epoch, logger)
        logger.info(LINE_SEP)
        logger.info(f"🎉 [COMPLETE] ฝึกสอนโมเดล '{hps.name}' ครบ {target_epochs} Epochs เรียบร้อยแล้วค่ะ!")
        logger.info(f"📦 [MODEL] บันทึกโมเดลเสร็จสมบูรณ์: {saved_path}")
        logger.info(LINE_SEP)
        _flush_logger(logger)
        sleep(1)
        return False

    return False


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn")
    main()