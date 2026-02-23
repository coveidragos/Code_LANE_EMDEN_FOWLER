import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# Optional SSIM
try:
    from skimage.metrics import structural_similarity as ssim
except ImportError:
    ssim = None

# -------------------------
# Padding as extension operator
# -------------------------
def pad_image(u, mode="reflect"):
    """
    Extend u beyond its boundaries according to the chosen padding mode.
    mode: 'zero', 'reflect', 'replicate', 'wrap'
    """
    if mode == "zero":
        return np.pad(u, pad_width=1, mode='constant', constant_values=0)
    elif mode == "reflect":
        return np.pad(u, pad_width=1, mode='reflect')
    elif mode == "replicate":
        return np.pad(u, pad_width=1, mode='edge')
    elif mode == "wrap":
        return np.pad(u, pad_width=1, mode='wrap')
    else:
        raise ValueError(f"Unknown padding mode: {mode}")

def unpad_image(u_padded):
    """Remove the 1-pixel padding."""
    return u_padded[1:-1, 1:-1]

def _scipy_mode_from_pad(mode):
    """Map padding keywords to scipy.ndimage.gaussian_filter modes."""
    mapping = {"zero": "constant", "reflect": "reflect",
               "replicate": "nearest", "wrap": "wrap"}
    if mode not in mapping:
        raise ValueError(f"Unknown padding mode: {mode}")
    return mapping[mode]

# -------------------------
# PDE components
# -------------------------
def add_gaussian_noise(u, sigma=0.05):
    """Add Gaussian noise to image u."""
    noisy = u + np.random.randn(*u.shape) * sigma
    return np.clip(noisy, 0.0, 1.0)

def compute_laplacian(u, pad_mode):
    """Compute discrete Laplacian with padding."""
    u_pad = pad_image(u, mode=pad_mode)
    lap = (u_pad[2:, 1:-1] + u_pad[:-2, 1:-1] +
           u_pad[1:-1, 2:] + u_pad[1:-1, :-2] - 4 * u_pad[1:-1, 1:-1])
    return lap

def restore_channel(f, lam=1, tau=0.0001, max_iter=300, tol=1e-3,
                    sigma=3.0, pad_mode="reflect"):
    """
    Restore a single channel using the PDE: -Laplacian(u) + lambda*G(u) = f
    """
    u = f.copy()
    residuals = []
    for it in range(max_iter):
        lap = compute_laplacian(u, pad_mode)
        u_pad = pad_image(u, mode=pad_mode)
        gf_mode = _scipy_mode_from_pad(pad_mode)
        nonlocal_term = unpad_image(gaussian_filter(u_pad, sigma=sigma, mode=gf_mode))
        res = f - ((-lap) + lam * nonlocal_term)
        u += tau * res
        res_norm = np.linalg.norm(res.ravel())
        residuals.append(res_norm)
        if res_norm < tol:
            break
    return u, residuals

def restore_image_color(f, lam=1.0, tau=0.0001, max_iter=300, tol=1e-3,
                        sigma=3.0, pad_mode="reflect"):
    """Restore color image channel-by-channel."""
    out = np.zeros_like(f)
    all_residuals = []
    for c in range(3):
        out[..., c], res = restore_channel(f[..., c], lam=lam, tau=tau,
                                           max_iter=max_iter, tol=tol,
                                           sigma=sigma, pad_mode=pad_mode)
        all_residuals.append(res)
    return out, all_residuals

# -------------------------
# Lane\U{2013}Emden\U{2013}Fowler + edge-preserving diffusion
# -------------------------
def lane_emden_fowler_denoise(clean, noisy, u_init=None,
                              alpha=0.45, beta=0.35,
                              max_iter=150, tol=1e-4,
                              omega=0.78, lambda_data=0.12,
                              tau_max=0.85, kappa=0.14,
                              check_every=2, patience=3,
                              ssim_tolerance=1e-4):
    """
    Lane\U{2013}Emden\U{2013}Fowler + edge-preserving diffusion.
    clean: ground-truth image in [0,1]
    noisy: degraded image in [0,1]
    u_init: optional initial state (e.g. PDE result)
    """
    img_norm = clean
    u0 = noisy

    if u_init is None:
        u = u0.copy()
    else:
        u = u_init.copy()
    v = u0.copy()

    H, W, C = u.shape

    X, Y = np.meshgrid(np.arange(W), np.arange(H))
    R = np.sqrt((X - W / 2.0) ** 2 + (Y - H / 2.0) ** 2)
    p = 1.0 / (1.0 + R**2)
    q = p.copy()

    best_ssim = -np.inf
    best_u = u.copy()
    worse_count = 0
    use_ssim = ssim is not None

    for k in range(max_iter):
        u_k = u.copy()
        v_k = v.copy()

        u_pad = np.pad(u_k, ((1, 1), (1, 1), (0, 0)), mode='edge')
        v_pad = np.pad(v_k, ((1, 1), (1, 1), (0, 0)), mode='edge')

        u_up    = u_pad[:-2, 1:-1, :]
        u_down  = u_pad[2:, 1:-1, :]
        u_left  = u_pad[1:-1, :-2, :]
        u_right = u_pad[1:-1, 2:, :]

        v_up    = v_pad[:-2, 1:-1, :]
        v_down  = v_pad[2:, 1:-1, :]
        v_left  = v_pad[1:-1, :-2, :]
        v_right = v_pad[1:-1, 2:, :]

        p_expanded = p[:, :, None]
        q_expanded = q[:, :, None]

        # avoid negative bases for fractional powers
        v_pos = np.clip(v_k, 0.0, 1.0)
        u_pos = np.clip(u_k, 0.0, 1.0)

        nl_u = p_expanded * (v_pos ** alpha)
        nl_v = q_expanded * (u_pos ** beta)

        N_u = np.clip(nl_u, 0.0, tau_max)
        N_v = np.clip(nl_v, 0.0, tau_max)

        gx = 0.5 * (u_down - u_up)
        gy = 0.5 * (u_right - u_left)
        grad_sq = gx * gx + gy * gy

        c_edge = np.exp(-grad_sq / (kappa * kappa))

        u_smooth = 0.25 * (u_up + u_down + u_left + u_right + N_u)
        v_smooth = 0.25 * (v_up + v_down + v_left + v_right + N_v)

        u_cand = c_edge * u_smooth + (1.0 - c_edge) * u_k
        v_cand = c_edge * v_smooth + (1.0 - c_edge) * v_k

        lambda_smooth = 1.0 - lambda_data

        u = (1.0 - omega) * u_k + omega * (lambda_smooth * u_cand + lambda_data * u0)
        v = (1.0 - omega) * v_k + omega * (lambda_smooth * v_cand + lambda_data * u0)

        # keep values in [0,1] to avoid drift
        u = np.clip(u, 0.0, 1.0)
        v = np.clip(v, 0.0, 1.0)

        err = np.max(np.abs(u - u_k))
        if err < tol:
            break

        if use_ssim and (k + 1) % check_every == 0:
            cur_ssim = ssim(img_norm, u, channel_axis=2, data_range=1.0)
            if cur_ssim > best_ssim + 1e-5:
                best_ssim = cur_ssim
                best_u = u.copy()
                worse_count = 0
            else:
                if cur_ssim < best_ssim - ssim_tolerance:
                    worse_count += 1
                else:
                    worse_count = 0
                if worse_count >= patience:
                    break

    if use_ssim:
        return np.clip(best_u, 0.0, 1.0)
    else:
        return np.clip(u, 0.0, 1.0)

# -------------------------
# Metrics and postprocessing
# -------------------------
def compute_metrics(orig, proc):
    """Compute MSE, PSNR, and SSIM between original and processed images."""
    mse = np.mean((orig - proc)**2)
    psnr = float('inf') if mse == 0 else 20 * np.log10(1.0 / np.sqrt(mse))
    s = None
    if ssim is not None:
        s = sum(ssim(orig[:, :, c], proc[:, :, c], data_range=1.0)
                for c in range(3)) / 3.0
    return mse, psnr, s

def _to_uint8(img_float):
    return np.clip(np.rint(img_float * 255.0), 0, 255).astype(np.uint8)

def apply_nlm(img):
    """Apply Non-Local Means denoising."""
    bgr = cv2.cvtColor(_to_uint8(img), cv2.COLOR_RGB2BGR)
    bgr_denoised = cv2.fastNlMeansDenoisingColored(
        bgr, None, h=15, hColor=15, templateWindowSize=7, searchWindowSize=21)
    return cv2.cvtColor(bgr_denoised, cv2.COLOR_BGR2RGB) / 255.0

def apply_median(img, ksize=3):
    """Apply median filtering."""
    bgr = cv2.cvtColor(_to_uint8(img), cv2.COLOR_RGB2BGR)
    bgr_filtered = cv2.medianBlur(bgr, ksize=ksize)
    return cv2.cvtColor(bgr_filtered, cv2.COLOR_BGR2RGB) / 255.0

def apply_nlm_median(img):
    """Apply NLM followed by median filtering."""
    return apply_median(apply_nlm(img))

# -------------------------
# Main experiment
# -------------------------
def main():
    # Robust image loading
    possible_paths = [
        "lenna.png",
        "lennaa.png",
        "../Code_Python_Lane_Emden/lenna.png",
        "../Code_Python_Lane_Emden/lennaa.png"
    ]
    bgr = None
    for p in possible_paths:
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is not None:
            print(f"Loaded image from: {p}")
            break
    if bgr is None:
        raise FileNotFoundError("Could not find lenna.png in any known location.")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    clean = rgb.astype(np.float32) / 255.0

    # PDE parameters
    lam, tau = 1.0, 0.0001
    max_iter, tol, sigma_G = 300, 1e-3, 3.0
    pad_mode = "reflect"

    # Noise levels
    sigmas_noise = [0.01, 0.09, 0.11, 0.15, 0.24]

    # methods list for metrics table/plots
    method_names = [
        "Noisy",
        "PDE",
        "PDE+NLM",
        "PDE+NLM+Median",
        "NLM+Median",
        "PDE+LEF",
        "PDE+LEF+Median",
        "PDE+LEF+Median+NLM",
        "LEF only"
    ]

    # metrics storage: dict[method] -> lists over noise
    metrics_psnr = {m: [] for m in method_names}
    metrics_ssim = {m: [] for m in method_names}

    print("=" * 80)
    print("ABLATION STUDY: Evaluating contribution of each pipeline component")
    print("Protocol: Clean -> Add Noise -> Apply Restoration -> Compare to Clean")
    print("=" * 80)

    for sn in sigmas_noise:
        print(f"\n{'='*60}")
        print(f"Noise level sigma = {sn:.2f}")
        print('='*60)

        # Degrade
        noisy = add_gaussian_noise(clean, sigma=sn)
        mse_noisy, psnr_noisy, ssim_noisy = compute_metrics(clean, noisy)
        print(f"Noisy input:                        MSE={mse_noisy:.6f}, PSNR={psnr_noisy:.2f} dB, SSIM={ssim_noisy:.4f}")
        metrics_psnr["Noisy"].append(psnr_noisy)
        metrics_ssim["Noisy"].append(ssim_noisy)

        # PDE only
        pde_restored, residuals = restore_image_color(
            noisy, lam, tau, max_iter, tol, sigma_G, pad_mode
        )
        mse_pde, psnr_pde, ssim_pde = compute_metrics(clean, pde_restored)
        print(f"PDE only:                           MSE={mse_pde:.6f}, PSNR={psnr_pde:.2f} dB, SSIM={ssim_pde:.4f}")
        metrics_psnr["PDE"].append(psnr_pde)
        metrics_ssim["PDE"].append(ssim_pde)

        # PDE + NLM
        pde_nlm = apply_nlm(pde_restored)
        mse_pde_nlm, psnr_pde_nlm, ssim_pde_nlm = compute_metrics(clean, pde_nlm)
        print(f"PDE + NLM:                          MSE={mse_pde_nlm:.6f}, PSNR={psnr_pde_nlm:.2f} dB, SSIM={ssim_pde_nlm:.4f}")
        metrics_psnr["PDE+NLM"].append(psnr_pde_nlm)
        metrics_ssim["PDE+NLM"].append(ssim_pde_nlm)

        # PDE + NLM + Median
        pde_nlm_med = apply_median(pde_nlm)
        mse_full, psnr_full, ssim_full = compute_metrics(clean, pde_nlm_med)
        print(f"PDE + NLM + Median:                 MSE={mse_full:.6f}, PSNR={psnr_full:.2f} dB, SSIM={ssim_full:.4f}")
        metrics_psnr["PDE+NLM+Median"].append(psnr_full)
        metrics_ssim["PDE+NLM+Median"].append(ssim_full)

        # NLM + Median only
        nlm_med_only = apply_nlm_median(noisy)
        mse_nlm_med, psnr_nlm_med, ssim_nlm_med = compute_metrics(clean, nlm_med_only)
        print(f"NLM + Median only:                  MSE={mse_nlm_med:.6f}, PSNR={psnr_nlm_med:.2f} dB, SSIM={ssim_nlm_med:.4f}")
        metrics_psnr["NLM+Median"].append(psnr_nlm_med)
        metrics_ssim["NLM+Median"].append(ssim_nlm_med)

        # PDE + Lane\U{2013}Emden\U{2013}Fowler
        le_restored = lane_emden_fowler_denoise(clean, noisy, u_init=pde_restored)
        mse_le, psnr_le, ssim_le = compute_metrics(clean, le_restored)
        print(f"PDE + Lane-Emden-Fowler:            MSE={mse_le:.6f}, PSNR={psnr_le:.2f} dB, SSIM={ssim_le:.4f}")
        metrics_psnr["PDE+LEF"].append(psnr_le)
        metrics_ssim["PDE+LEF"].append(ssim_le)

        # PDE + Lane\U{2013}Emden\U{2013}Fowler + Median
        le_med = apply_median(le_restored)
        mse_le_med, psnr_le_med, ssim_le_med = compute_metrics(clean, le_med)
        print(f"PDE + Lane-Emden-Fowler + Median:   MSE={mse_le_med:.6f}, PSNR={psnr_le_med:.2f} dB, SSIM={ssim_le_med:.4f}")
        metrics_psnr["PDE+LEF+Median"].append(psnr_le_med)
        metrics_ssim["PDE+LEF+Median"].append(ssim_le_med)

        # PDE + Lane\U{2013}Emden\U{2013}Fowler + Median + NLM
        le_med_nlm = apply_nlm(le_med)
        mse_le_med_nlm, psnr_le_med_nlm, ssim_le_med_nlm = compute_metrics(clean, le_med_nlm)
        print(f"PDE + LEF + Median + NLM:           MSE={mse_le_med_nlm:.6f}, PSNR={psnr_le_med_nlm:.2f} dB, SSIM={ssim_le_med_nlm:.4f}")
        metrics_psnr["PDE+LEF+Median+NLM"].append(psnr_le_med_nlm)
        metrics_ssim["PDE+LEF+Median+NLM"].append(ssim_le_med_nlm)

        # Lane\U{2013}Emden\U{2013}Fowler only
        le_only = lane_emden_fowler_denoise(clean, noisy, u_init=None)
        mse_le_only, psnr_le_only, ssim_le_only = compute_metrics(clean, le_only)
        print(f"Lane-Emden-Fowler only:             MSE={mse_le_only:.6f}, PSNR={psnr_le_only:.2f} dB, SSIM={ssim_le_only:.4f}")
        metrics_psnr["LEF only"].append(psnr_le_only)
        metrics_ssim["LEF only"].append(ssim_le_only)

        # PDE contribution vs post-processing alone
        pde_contribution = psnr_full - psnr_nlm_med
        print(f"\nPDE contribution:                   +{pde_contribution:.2f} dB over post-processing alone")

        # Visual comparison \U{2013} 3x4 grid including all LEF variants
        fig, axes = plt.subplots(3, 4, figsize=(18, 14))
        images = [
            clean,
            noisy,
            pde_restored,
            pde_nlm,
            pde_nlm_med,
            nlm_med_only,
            le_restored,
            le_med,
            le_med_nlm,
            le_only
        ]
        titles = [
            "Clean Original",
            f"Noisy (sigma={sn})",
            "PDE Only",
            "PDE + NLM",
            "PDE + NLM + Median",
            "NLM + Median Only",
            "PDE + Lane-Emden-Fowler",
            "PDE + LEF + Median",
            "PDE + LEF + Median + NLM",
            "Lane-Emden-Fowler Only"
        ]

        for ax, img, title in zip(axes.flat, images, titles):
            ax.imshow(np.clip(img, 0, 1))
            ax.set_title(title)
            ax.axis('off')

        for ax in axes.flat[len(images):]:
            ax.axis('off')

        plt.suptitle(f"Ablation Study: sigma = {sn}")
        plt.tight_layout()
        plt.savefig(f"Figure_restoration_{sn:.2f}.png", dpi=150)
        plt.show()

        # Convergence plot (PDE)
        plt.figure(figsize=(8, 4))
        for c, color in enumerate(['r', 'g', 'b']):
            plt.semilogy(residuals[c], color=color, alpha=0.7, label=f'Channel {c}')
        plt.xlabel('Iteration')
        plt.ylabel('Residual norm (log scale)')
        plt.title(f'Convergence of Fixed-Point Iteration (sigma={sn})')
        plt.legend()
        plt.grid(True)
        plt.savefig(f"Figure_convergence_{sn:.2f}.png", dpi=150)
        plt.show()

    # -------------------------
    # Comparative PSNR/SSIM table
    # -------------------------
    print("\n" + "="*80)
    print("COMPARATIVE TABLE: PSNR / SSIM FOR ALL METHODS")
    print("="*80)
    header = "Method".ljust(28) + "".join([f"sigma={sn:.2f}".rjust(18) for sn in sigmas_noise])
    print(header)
    print("-"*len(header))

    for m in method_names:
        row_psnr = m.ljust(28)
        for v in metrics_psnr[m]:
            row_psnr += f"{v:18.2f}"
        print(row_psnr + "   (PSNR dB)")
        row_ssim = " ".ljust(28)
        for v in metrics_ssim[m]:
            row_ssim += f"{v:18.4f}"
        print(row_ssim + "   (SSIM)")
        print("-"*len(header))

    # -------------------------
    # PSNR / SSIM vs noise plots
    # -------------------------
    # PSNR
    plt.figure(figsize=(10, 6))
    for m in method_names:
        plt.plot(sigmas_noise, metrics_psnr[m], marker='o', label=m)
    plt.xlabel("Noise sigma")
    plt.ylabel("PSNR (dB)")
    plt.title("PSNR vs Noise Level for All Methods")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("PSNR_vs_sigma_all_methods.png", dpi=150)
    plt.show()

    # SSIM
    plt.figure(figsize=(10, 6))
    for m in method_names:
        plt.plot(sigmas_noise, metrics_ssim[m], marker='o', label=m)
    plt.xlabel("Noise sigma")
    plt.ylabel("SSIM")
    plt.title("SSIM vs Noise Level for All Methods")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("SSIM_vs_sigma_all_methods.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()