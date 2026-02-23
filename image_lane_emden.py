import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import os

# Create results directory if it doesn't exist
os.makedirs("results", exist_ok=True)

# ============================================================
# 1. Load image and add Gaussian noise
# ============================================================

# Path adjustments to find the image relative to this script
img_path = "../Code_Python_Lane_Emden/lenna.png"
if not os.path.exists(img_path):
    # Fallback/Check: try simple filename if user moved it
    if os.path.exists("lenna.png"):
        img_path = "lenna.png"
    else:
        print(f"Error: Could not find image at {img_path}")
        exit(1)

img = Image.open(img_path).convert("RGB")
img_array = np.array(img, dtype=np.float64)
img_norm = img_array / 255.0

height, width, channels = img_norm.shape

# Gaussian noise parameters
sigma = 0.01   # standard deviation of noise
np.random.seed(0)

noise = sigma * np.random.randn(height, width, channels)
u0 = np.clip(img_norm + noise, 0, 1)

# ============================================================
# 2. Initialize u and v with the noisy image
# ============================================================

u = u0.copy()
v = u0.copy()

# ============================================================
# 3. Parameters
# ============================================================

alpha = 0.45
beta  = 0.35
max_iter = 150
tol = 1e-4

omega = 0.78  # relaxation
lambda_data = 0.12
lambda_smooth = 1.0 - lambda_data

tau_max = 0.85

# Edge-preserving diffusion parameter
kappa = 0.14

# Early stopping based on SSIM
check_every = 2
patience = 3
ssim_tolerance = 1e-4

best_ssim = -np.inf
best_iter = 0
best_u = u.copy()
worse_count = 0

# ============================================================
# 4. Compute p(x,y) = 1/(1+R^2)
# ============================================================

x_center = width / 2.0
y_center = height / 2.0
X, Y = np.meshgrid(np.arange(width), np.arange(height))
R = np.sqrt((X - x_center)**2 + (Y - y_center)**2)

p = 1.0 / (1.0 + R**2)
q = p.copy()

# ============================================================
# 5. Iterative Lane-Emden-Fowler + Edge-preserving diffusion
# ============================================================

print("Starting restoration Loop...")
for k in range(max_iter):

    u_k = u.copy()
    v_k = v.copy()

    # Pad for neighbors
    u_pad = np.pad(u_k, ((1,1),(1,1),(0,0)), mode='edge')
    v_pad = np.pad(v_k, ((1,1),(1,1),(0,0)), mode='edge')
    
    u_up = u_pad[:-2, 1:-1, :]
    u_down = u_pad[2:, 1:-1, :]
    u_left = u_pad[1:-1, :-2, :]
    u_right = u_pad[1:-1, 2:, :]
    
    v_up = v_pad[:-2, 1:-1, :]
    v_down = v_pad[2:, 1:-1, :]
    v_left = v_pad[1:-1, :-2, :]
    v_right = v_pad[1:-1, 2:, :]

    # Nonlinear terms
    # p is (H,W), extend to (H,W,C)
    p_expanded = p[:, :, np.newaxis]
    q_expanded = q[:, :, np.newaxis]
    
    nl_u = p_expanded * (v_k ** alpha)
    nl_v = q_expanded * (u_k ** beta)
    
    N_u = np.clip(nl_u, 0.0, tau_max)
    N_v = np.clip(nl_v, 0.0, tau_max)
    
    # Gradients for edge conductance (central difference for interior)
    gx = 0.5 * (u_down - u_up)
    gy = 0.5 * (u_right - u_left)
    grad_sq = gx*gx + gy*gy
    
    c_edge = np.exp(-grad_sq / (kappa * kappa))
    
    u_smooth = 0.25 * (u_up + u_down + u_left + u_right + N_u)
    v_smooth = 0.25 * (v_up + v_down + v_left + v_right + N_v)
    
    u_cand = c_edge * u_smooth + (1.0 - c_edge) * u_k
    v_cand = c_edge * v_smooth + (1.0 - c_edge) * v_k
    
    u = (1 - omega) * u_k + omega * (lambda_smooth * u_cand + lambda_data * u0)
    v = (1 - omega) * v_k + omega * (lambda_smooth * v_cand + lambda_data * u0)

    # Error check
    err = max(np.max(np.abs(u - u_k)), np.max(np.abs(v - v_k)))
    print(f"Iteration {k+1}: error = {err:.2e}", end='\r')

    if err < tol:
        print("\nConvergence achieved based on error tolerance!")
        break

    # SSIM-based early stopping
    if (k + 1) % check_every == 0:
        current_ssim = ssim(img_norm, np.clip(u, 0, 1),
                            channel_axis=2, data_range=1.0)
        if current_ssim > best_ssim + 1e-5:
            best_ssim = current_ssim
            best_iter = k + 1
            best_u = u.copy()
            worse_count = 0
        else:
            if current_ssim < best_ssim - ssim_tolerance:
                worse_count += 1
            else:
                worse_count = 0

        if worse_count >= patience:
            print(f"\nEarly stopping: SSIM started to degrade (best at iter {best_iter}).")
            break

restored = best_u

# ============================================================
# 6. Compute metrics
# ============================================================

mse_noisy = np.mean((img_norm - u0) ** 2)
psnr_noisy = psnr(img_norm, u0, data_range=1.0)
ssim_noisy = ssim(img_norm, u0, channel_axis=2, data_range=1.0)

mse_rest = np.mean((img_norm - restored) ** 2)
psnr_rest = psnr(img_norm, restored, data_range=1.0)
ssim_rest = ssim(img_norm, restored, channel_axis=2, data_range=1.0)

print("\n=== Noisy Image Metrics ===")
print(f"MSE  = {mse_noisy:.6f}")
print(f"PSNR = {psnr_noisy:.4f} dB")
print(f"SSIM = {ssim_noisy:.4f}")

print("\n=== Restored Image Metrics ===")
print(f"MSE  = {mse_rest:.6f}")
print(f"PSNR = {psnr_rest:.4f} dB")
print(f"SSIM = {ssim_rest:.4f}")

# ============================================================
# 7. Save results
# ============================================================

plt.imsave("results/original.png", np.clip(img_norm, 0, 1))
plt.imsave("results/noisy.png", np.clip(u0, 0, 1))
plt.imsave("results/restored.png", np.clip(restored, 0, 1))

print("Images saved to 'results/' directory.")