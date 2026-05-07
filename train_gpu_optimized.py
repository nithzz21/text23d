# train_gpu_optimized.py - MAXIMUM GPU PERFORMANCE (FIXED)
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import itertools
import os
import time
import argparse
import json
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from env import AttrDict, build_env
from meldataset import MelDataset, mel_spectrogram, get_dataset_filelist
from models import Generator, MultiPeriodDiscriminator, MultiScaleDiscriminator, feature_loss, generator_loss, \
    discriminator_loss
from utils import plot_spectrogram, scan_checkpoint, load_checkpoint, save_checkpoint

# Enable cuDNN auto-tuner for maximum performance
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.enabled = True

# Set CUDA optimizations
os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
os.environ['TORCH_CUDNN_V8_API_ENABLED'] = '1'

def train(rank, a, h):
    if torch.cuda.is_available():
        device = torch.device('cuda')
        torch.cuda.set_device(0)
        
        # Print GPU info
        print(f"\n{'='*60}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"cuDNN Version: {torch.backends.cudnn.version()}")
        print(f"{'='*60}\n")
        
        # Clear GPU cache
        torch.cuda.empty_cache()
    else:
        device = torch.device('cpu')
        print("WARNING: CUDA not available, using CPU")

    # Initialize models
    generator = Generator(h).to(device)
    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)

    os.makedirs(a.checkpoint_path, exist_ok=True)
    print(f"Checkpoints directory: {a.checkpoint_path}")

    # Load checkpoint if exists
    cp_g = scan_checkpoint(a.checkpoint_path, 'g_')
    cp_do = scan_checkpoint(a.checkpoint_path, 'do_')

    steps = 0
    if cp_g is None or cp_do is None:
        state_dict_do = None
        last_epoch = -1
        print("Starting fresh training...")
    else:
        state_dict_g = load_checkpoint(cp_g, device)
        state_dict_do = load_checkpoint(cp_do, device)
        generator.load_state_dict(state_dict_g['generator'])
        mpd.load_state_dict(state_dict_do['mpd'])
        msd.load_state_dict(state_dict_do['msd'])
        steps = state_dict_do['steps'] + 1
        last_epoch = state_dict_do['epoch']
        print(f"Resumed from checkpoint at step {steps}")

    # Optimizers with gradient clipping for stability
    optim_g = torch.optim.AdamW(generator.parameters(), h.learning_rate, betas=[h.adam_b1, h.adam_b2])
    optim_d = torch.optim.AdamW(itertools.chain(msd.parameters(), mpd.parameters()),
                                h.learning_rate, betas=[h.adam_b1, h.adam_b2])

    if state_dict_do is not None:
        optim_g.load_state_dict(state_dict_do['optim_g'])
        optim_d.load_state_dict(state_dict_do['optim_d'])

    # Mixed precision training scaler
    scaler = GradScaler()

    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=h.lr_decay, last_epoch=last_epoch)
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=h.lr_decay, last_epoch=last_epoch)

    # Data loaders with pinned memory for faster transfer
    training_filelist, validation_filelist = get_dataset_filelist(a)

    trainset = MelDataset(training_filelist, h.segment_size, h.n_fft, h.num_mels,
                          h.hop_size, h.win_size, h.sampling_rate, h.fmin, h.fmax, n_cache_reuse=0,
                          shuffle=True, fmax_loss=h.fmax_for_loss, device=device,
                          fine_tuning=False, base_mels_path=None)

    # FIXED: Remove prefetch_factor when num_workers=0
    if h.num_workers > 0:
        train_loader = DataLoader(trainset, num_workers=h.num_workers, shuffle=True,
                                  batch_size=h.batch_size,
                                  pin_memory=True,
                                  drop_last=True,
                                  prefetch_factor=2)
    else:
        train_loader = DataLoader(trainset, num_workers=0, shuffle=True,
                                  batch_size=h.batch_size,
                                  pin_memory=True,
                                  drop_last=True)

    validset = MelDataset(validation_filelist, h.segment_size, h.n_fft, h.num_mels,
                          h.hop_size, h.win_size, h.sampling_rate, h.fmin, h.fmax, False, False, n_cache_reuse=0,
                          fmax_loss=h.fmax_for_loss, device=device, fine_tuning=False,
                          base_mels_path=None)
    
    if h.num_workers > 0:
        validation_loader = DataLoader(validset, num_workers=2, shuffle=False,
                                       sampler=None,
                                       batch_size=1,
                                       pin_memory=True,
                                       drop_last=True,
                                       prefetch_factor=2)
    else:
        validation_loader = DataLoader(validset, num_workers=0, shuffle=False,
                                       sampler=None,
                                       batch_size=1,
                                       pin_memory=True,
                                       drop_last=True)

    sw = SummaryWriter(os.path.join(a.checkpoint_path, 'logs'))

    generator.train()
    mpd.train()
    msd.train()
    
    # Training loop with performance tracking
    start_time = time.time()
    steps_per_epoch = len(train_loader)
    
    for epoch in range(max(0, last_epoch), a.training_epochs):
        epoch_start = time.time()
        print(f"\n{'='*60}")
        print(f"Epoch: {epoch + 1}/{a.training_epochs}")
        print(f"Steps per epoch: {steps_per_epoch}")
        print(f"{'='*60}")

        epoch_loss = 0
        epoch_mel_error = 0
        
        for i, batch in enumerate(train_loader):
            batch_start = time.time()
            x, y, _, y_mel = batch
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            y_mel = y_mel.to(device, non_blocking=True)
            y = y.unsqueeze(1)

            # Forward pass with mixed precision
            with autocast():
                y_g_hat = generator(x)
                y_g_hat_mel = mel_spectrogram(y_g_hat.squeeze(1), h.n_fft, h.num_mels, h.sampling_rate, 
                                              h.hop_size, h.win_size, h.fmin, h.fmax_for_loss)

                # Discriminator loss
                y_df_hat_r, y_df_hat_g, _, _ = mpd(y, y_g_hat.detach())
                loss_disc_f, _, _ = discriminator_loss(y_df_hat_r, y_df_hat_g)
                y_ds_hat_r, y_ds_hat_g, _, _ = msd(y, y_g_hat.detach())
                loss_disc_s, _, _ = discriminator_loss(y_ds_hat_r, y_ds_hat_g)
                loss_disc_all = loss_disc_s + loss_disc_f

            # Backward pass for discriminator
            optim_d.zero_grad(set_to_none=True)
            scaler.scale(loss_disc_all).backward()
            scaler.unscale_(optim_d)
            torch.nn.utils.clip_grad_norm_(mpd.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(msd.parameters(), 1.0)
            scaler.step(optim_d)

            # Generator loss
            with autocast():
                loss_mel = F.l1_loss(y_mel, y_g_hat_mel) * 45
                y_df_hat_r, y_df_hat_g, fmap_f_r, fmap_f_g = mpd(y, y_g_hat)
                y_ds_hat_r, y_ds_hat_g, fmap_s_r, fmap_s_g = msd(y, y_g_hat)
                loss_fm_f = feature_loss(fmap_f_r, fmap_f_g)
                loss_fm_s = feature_loss(fmap_s_r, fmap_s_g)
                loss_gen_f, _ = generator_loss(y_df_hat_g)
                loss_gen_s, _ = generator_loss(y_ds_hat_g)
                loss_gen_all = loss_gen_s + loss_gen_f + loss_fm_s + loss_fm_f + loss_mel

            # Backward pass for generator
            optim_g.zero_grad(set_to_none=True)
            scaler.scale(loss_gen_all).backward()
            scaler.unscale_(optim_g)
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
            scaler.step(optim_g)
            
            scaler.update()

            # Track metrics
            mel_error = F.l1_loss(y_mel, y_g_hat_mel).item()
            epoch_loss += loss_gen_all.item()
            epoch_mel_error += mel_error

            # Progress logging
            if steps % a.stdout_interval == 0:
                gpu_memory = torch.cuda.memory_allocated(device) / 1e9 if torch.cuda.is_available() else 0
                steps_per_sec = 1 / (time.time() - batch_start) if (time.time() - batch_start) > 0 else 0
                print(f'Step: {steps:6d} | Gen Loss: {loss_gen_all:6.3f} | Mel Error: {mel_error:5.3f} | '
                      f'Steps/sec: {steps_per_sec:4.2f} | GPU Mem: {gpu_memory:.2f}GB')

            # Save checkpoints
            if steps % a.checkpoint_interval == 0 and steps != 0:
                checkpoint_path = f"{a.checkpoint_path}/g_{steps:08d}"
                save_checkpoint(checkpoint_path, {'generator': generator.state_dict()})
                checkpoint_path = f"{a.checkpoint_path}/do_{steps:08d}"
                save_checkpoint(checkpoint_path, {
                    'mpd': mpd.state_dict(),
                    'msd': msd.state_dict(),
                    'optim_g': optim_g.state_dict(),
                    'optim_d': optim_d.state_dict(),
                    'steps': steps,
                    'epoch': epoch
                })

            # TensorBoard logging
            if steps % a.summary_interval == 0:
                sw.add_scalar("training/gen_loss_total", loss_gen_all, steps)
                sw.add_scalar("training/mel_spec_error", mel_error, steps)

            # Validation
            if steps % a.validation_interval == 0 and steps != 0:
                generator.eval()
                val_err_tot = 0
                with torch.no_grad():
                    for j, batch in enumerate(validation_loader):
                        x, y, _, y_mel = batch
                        y_g_hat = generator(x.to(device))
                        y_mel = y_mel.to(device)
                        y_g_hat_mel = mel_spectrogram(y_g_hat.squeeze(1), h.n_fft, h.num_mels, h.sampling_rate,
                                                      h.hop_size, h.win_size, h.fmin, h.fmax_for_loss)
                        val_err_tot += F.l1_loss(y_mel, y_g_hat_mel).item()
                    val_err = val_err_tot / (j + 1)
                    sw.add_scalar("validation/mel_spec_error", val_err, steps)
                    print(f"\n🔍 Validation - Step: {steps}, Mel Error: {val_err:.4f}\n")
                generator.train()

            steps += 1

        # Epoch summary
        epoch_time = time.time() - epoch_start
        avg_loss = epoch_loss / steps_per_epoch
        avg_mel_error = epoch_mel_error / steps_per_epoch
        print(f"\n✅ Epoch {epoch + 1} Summary:")
        print(f"   Avg Loss: {avg_loss:.4f} | Avg Mel Error: {avg_mel_error:.4f}")
        print(f"   Time: {epoch_time:.1f} seconds")
        
        scheduler_g.step()
        scheduler_d.step()

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"Total time: {total_time/3600:.2f} hours")
    print(f"Final steps: {steps}")
    print(f"{'='*60}")


def main():
    print('='*60)
    print('HiFi-GAN Training - GPU Optimized Mode')
    print('='*60)

    parser = argparse.ArgumentParser()
    parser.add_argument('--input_wavs_dir', default='wavs_22k')
    parser.add_argument('--input_mels_dir', default='ft_dataset')
    parser.add_argument('--checkpoint_path', default='checkpoints')
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--training_epochs', default=100, type=int)
    parser.add_argument('--stdout_interval', default=25, type=int)
    parser.add_argument('--checkpoint_interval', default=5000, type=int)
    parser.add_argument('--summary_interval', default=100, type=int)
    parser.add_argument('--validation_interval', default=1000, type=int)

    a = parser.parse_args()

    with open(a.config) as f:
        data = f.read()

    json_config = json.loads(data)
    h = AttrDict(json_config)
    build_env(a.config, 'config.json', a.checkpoint_path)

    torch.manual_seed(h.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(h.seed)
        h.num_gpus = torch.cuda.device_count()
        h.batch_size = int(h.batch_size / h.num_gpus) if h.num_gpus > 0 else h.batch_size
        print(f'Batch size: {h.batch_size}')
        print(f'GPUs detected: {h.num_gpus}')

    train(0, a, h)


if __name__ == '__main__':
    main()