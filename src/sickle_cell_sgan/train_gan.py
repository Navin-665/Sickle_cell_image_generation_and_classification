"""
DSGAN Training Module
======================
Trains the Generator, Discriminator, and Reconstructor using:
- Multi-scale adversarial loss
- Cycle-consistency loss (reconstructor verifies class info)
- Gradient accumulation for effective larger batch sizes
- Gradient clipping for stability
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
from torchvision.utils import save_image, make_grid

from .models import Generator, MultiScaleDiscriminator, Reconstructor
from . import config


def train_dsgan(train_loader):
    """Train the DSGAN (Generator + Multi-Scale Discriminator + Reconstructor)."""

    # ── Build Models ───────────────────────────────────────────────────────
    G = Generator(config.Z_DIM, config.NUM_CLASSES, config.CHANNELS, config.GEN_FEATURES).to(config.DEVICE)
    D = MultiScaleDiscriminator(config.CHANNELS, config.NUM_CLASSES, config.DISC_FEATURES).to(config.DEVICE)
    F = Reconstructor(config.CHANNELS, config.NUM_CLASSES).to(config.DEVICE)

    # ── Optimizers & Schedulers ────────────────────────────────────────────
    opt_G = optim.Adam(G.parameters(), lr=config.LR_GAN, betas=(config.BETA1, config.BETA2))
    opt_D = optim.Adam(D.parameters(), lr=config.LR_GAN, betas=(config.BETA1, config.BETA2))
    opt_F = optim.Adam(F.parameters(), lr=config.LR_GAN, betas=(config.BETA1, config.BETA2))

    sched_G = optim.lr_scheduler.StepLR(opt_G, step_size=config.LR_DECAY_EPOCH, gamma=config.LR_DECAY_GAMMA)
    sched_D = optim.lr_scheduler.StepLR(opt_D, step_size=config.LR_DECAY_EPOCH, gamma=config.LR_DECAY_GAMMA)
    sched_F = optim.lr_scheduler.StepLR(opt_F, step_size=config.LR_DECAY_EPOCH, gamma=config.LR_DECAY_GAMMA)

    # ── Loss Functions ─────────────────────────────────────────────────────
    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()

    G_losses, D_losses = [], []
    accum_steps = config.GRAD_ACCUM_STEPS

    print(f"[*] Training DSGAN on {config.DEVICE}")
    print(f"    LR={config.LR_GAN} | LAMBDA_CYC={config.LAMBDA_CYC}")
    if torch.cuda.is_available():
        print(f"    GPU: {torch.cuda.get_device_name(0)}")
        print(f"    Effective batch: {config.BATCH_SIZE_GAN} x {accum_steps} = {config.BATCH_SIZE_GAN * accum_steps}")

    # ── Training Loop ──────────────────────────────────────────────────────
    for epoch in range(config.EPOCHS_GAN):
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.EPOCHS_GAN}")

        opt_G.zero_grad()
        opt_D.zero_grad()
        opt_F.zero_grad()

        for batch_idx, (real_imgs, labels) in enumerate(pbar):
            real_imgs = real_imgs.to(config.DEVICE)
            labels = labels.to(config.DEVICE)
            batch_size = real_imgs.size(0)

            # Spatial noise input (FCGAN-style)
            z = torch.randn(batch_size, config.Z_DIM, config.Z_SPATIAL, config.Z_SPATIAL, device=config.DEVICE)

            # ── Train Discriminator ────────────────────────────────────
            with torch.no_grad():
                fake_imgs = G(z, labels)

            (adv1_real, cls1_real), (adv2_real, cls2_real) = D(real_imgs)
            (adv1_fake, cls1_fake), (adv2_fake, cls2_fake) = D(fake_imgs.detach())

            # Label smoothing: real=0.9, fake=0.1
            r1 = torch.full_like(adv1_real, 0.9)
            f1 = torch.full_like(adv1_fake, 0.1)
            r2 = torch.full_like(adv2_real, 0.9)
            f2 = torch.full_like(adv2_fake, 0.1)

            loss_d_adv = (bce(adv1_real, r1) + bce(adv1_fake, f1) +
                          bce(adv2_real, r2) + bce(adv2_fake, f2)) / 4
            loss_d_cls = (ce(cls1_real, labels) + ce(cls2_real, labels) +
                          ce(cls1_fake, labels) + ce(cls2_fake, labels)) / 4
            loss_D = (loss_d_adv + loss_d_cls) / accum_steps

            loss_D.backward()
            if (batch_idx + 1) % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(D.parameters(), max_norm=1.0)
                opt_D.step()
                opt_D.zero_grad()

            # ── Train Generator & Reconstructor ────────────────────────
            fake_imgs = G(z, labels)
            (adv1_fake, cls1_fake), (adv2_fake, cls2_fake) = D(fake_imgs)
            
            g1 = torch.full_like(adv1_fake, 0.9)
            g2 = torch.full_like(adv2_fake, 0.9)
            loss_g_adv = (bce(adv1_fake, g1) + bce(adv2_fake, g2)) / 2
            loss_g_cls = (ce(cls1_fake, labels) + ce(cls2_fake, labels)) / 2

            # Reconstructor: verifies synthetic images carry correct class info
            pred_real = F(real_imgs)
            loss_f_real = ce(pred_real, labels)

            pred_fake = F(fake_imgs)
            loss_cyc = ce(pred_fake, labels)

            loss_G = (loss_g_adv + loss_g_cls +
                      config.LAMBDA_CYC * loss_cyc) / accum_steps
            loss_F = (loss_f_real + config.LAMBDA_REG * loss_cyc) / accum_steps

            loss_G.backward(retain_graph=True)
            loss_F.backward()

            if (batch_idx + 1) % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1.0)
                torch.nn.utils.clip_grad_norm_(F.parameters(), max_norm=1.0)
                opt_G.step()
                opt_F.step()
                opt_G.zero_grad()
                opt_F.zero_grad()

            if (batch_idx + 1) % accum_steps == 0:
                G_losses.append(loss_G.item() * accum_steps)
                D_losses.append(loss_D.item() * accum_steps)
                pbar.set_postfix({
                    'D': f"{loss_D.item() * accum_steps:.3f}",
                    'G': f"{loss_G.item() * accum_steps:.3f}",
                    'LR': f"{sched_G.get_last_lr()[0]:.6f}"
                })

        sched_G.step()
        sched_D.step()
        sched_F.step()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Save visual sample every epoch
        save_sample(G, epoch + 1)
        print(f"[*] Epoch {epoch+1} complete. LR: {sched_G.get_last_lr()[0]:.6f}")

    # ── Save Models ────────────────────────────────────────────────────────
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    torch.save(G.state_dict(), os.path.join(config.OUTPUT_DIR, 'generator_v2.pth'))
    torch.save(D.state_dict(), os.path.join(config.OUTPUT_DIR, 'discriminator_v2.pth'))
    torch.save(F.state_dict(), os.path.join(config.OUTPUT_DIR, 'reconstructor_v2.pth'))

    # ── Plot Losses ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(G_losses, label='G_loss', color='#2ecc71', alpha=0.8)
    axes[0].set_title('Generator Loss')
    axes[0].set_xlabel('Iteration')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(D_losses, label='D_loss', color='#e74c3c', alpha=0.8)
    axes[1].set_title('Discriminator Loss')
    axes[1].set_xlabel('Iteration')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('DSGAN Training Losses', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, 'gan_losses_v2.png'), dpi=150)
    plt.close()

    print("[*] GAN training complete. Models saved to", config.OUTPUT_DIR)
    return G, F


def save_sample(G, epoch, n=8):
    """Save a grid of synthetic samples for visual inspection."""
    G.eval()
    with torch.no_grad():
        z = torch.randn(n*2, config.Z_DIM, config.Z_SPATIAL, config.Z_SPATIAL, device=config.DEVICE)
        labels = torch.tensor([0]*n + [1]*n, device=config.DEVICE)
        fake = G(z, labels)
        grid = make_grid(fake, nrow=n, normalize=True, value_range=(-1, 1))
        save_image(grid, os.path.join(config.SAMPLE_DIR, f'sample_epoch{epoch:03d}.png'))

        for i in range(min(4, n*2)):
            save_image(fake[i], os.path.join(config.SAMPLE_DIR, f'epoch{epoch:03d}_sample{i}.png'),
                       normalize=True, value_range=(-1, 1))
    G.train()
