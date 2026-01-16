from __future__ import annotations
import pickle
from pathlib import Path

import numpy as np
import torch

import vae_and_linkers as vl
import diffusion as diff


# ---------------------------------------------------------------
# CONFIG (keep as your original)
# ---------------------------------------------------------------
CONFIG = {
    "MESH_DIR": "./npz",
    "FACES_PATH": "./topology.txt",
    "PARAM_CSV": "./femaleParameters_77x47.csv",
    "OUT_DIR": "./vae_only_linkers_out",

    # VAE core
    "HIDDEN_DIMS": [768, 384],
    "LATENT_DIM": 256,
    "BATCH_SIZE": 16,
    "EPOCHS": 120,
    "LR": 1e-3,
    "WEIGHT_DECAY": 0.0,
    "VAL_SPLIT": 0.15,
    "SEED": 42,
    "CKPT_NAME": "vae.pt",

    # Anti-collapse
    "BETA_TARGET": 5e-3,
    "KL_CYCLES": 4,
    "FREE_BITS_NATS": 0.3,
    "DROPOUT_P": 0.05,
    "LN_EPS": 1e-5,
    "LATENT_DROPOUT_P": 0.10,
    "MIXUP_W": 0.15,
    "MIXUP_ALPHA": 0.4,

    # Parameter selection (for linkers)
    "PARAM_SELECT": {"mode": "top_k_range", "k": 12},

    # Linker
    "LINKER_TYPE": "mlp",     # "linear" or "mlp"
    "RIDGE_ALPHA": 1e-3,
    "MLP_HIDDEN": [256, 256],
    "MLP_DROPOUT": 0.05,
    "MLP_EPOCHS": 800,
    "MLP_LR": 1e-3,
    "MLP_BATCH": 64,

    # saved scalers
    "SAVE_SCALER_AS": "scaler_mean_std.pkl",
    "SAVE_Y_SCALER_AS": "y_scaler_mean_std.pkl",
}

DIFFCFG = {
    "Z_DIM": CONFIG["LATENT_DIM"],
    "N_SAMPLES": 16,
    "HIDDEN": [1536, 1536],
    "TIME_EMB_DIM": 256,
    "LR": 2e-4,
    "WEIGHT_DECAY": 0.0,
    "BATCH_SIZE": 32,
    "EPOCHS": 400,
    "PRINT_EVERY": 50,

    "T_STEPS": 1000,
    "BETA_SCHED": "cosine",
    "BETA_START": 1e-4,
    "BETA_END": 0.02,

    "WHITEN": True,
    "WHITEN_STATS": "latent_whiten.pkl",

    "NFE": 200,
    "SAMPLE_INIT_TEMP": 1.2,
    "ETA": 0.0,

    "SEED": CONFIG["SEED"],
}


def main():
    vl.set_seed(CONFIG["SEED"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[INFO] device =", device)

    out_dir = Path(CONFIG["OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) load data
    X_raw, (n_verts, _), mesh_files = vl.load_dataset(CONFIG["MESH_DIR"])
    Y_raw, Y_names = vl.load_params_csv(CONFIG["PARAM_CSV"])
    assert X_raw.shape[0] == Y_raw.shape[0], "Mesh count must match parameter rows."

    # 2) select params + standardize X and Y
    Y_sel, Y_names_sel, _ = vl.select_param_columns(Y_raw, Y_names, CONFIG["PARAM_SELECT"])
    Xz, muX, sdX = vl.standardize_fit_transform(X_raw)
    Yz, muY, sdY = vl.standardize_fit_transform(Y_sel)

    # save scalers
    with open(out_dir / CONFIG["SAVE_SCALER_AS"], "wb") as f:
        pickle.dump({"mu": muX, "sd": sdX, "D": X_raw.shape[1], "n_verts": n_verts}, f)
    with open(out_dir / CONFIG["SAVE_Y_SCALER_AS"], "wb") as f:
        pickle.dump({"mu": muY, "sd": sdY, "names": Y_names_sel}, f)
    print("[SAVE] scalers saved.")

    # 3) train VAE + save latents
    vae = vl.train_vae_and_save_latents(Xz, CONFIG, out_dir, device)

    # 4) train linkers
    Z_mu = np.load(out_dir / "Z_mu.npy")
    vl.train_and_save_linkers(Yz, Z_mu, CONFIG, out_dir, device)

    # 5) train diffusion on latents
    diff.train_diffusion(DIFFCFG, out_dir, device)

    # 6) export OBJs
    faces = vl.load_faces_robust(CONFIG["FACES_PATH"], n_verts=n_verts)

    # 6a) diffusion samples
    diffusion_dir = out_dir / "diffusion"
    diffusion_dir.mkdir(parents=True, exist_ok=True)

    ddpm_z = diff.ddpm_sample_z(n=DIFFCFG["N_SAMPLES"], out_dir=out_dir, device=device, nfe=DIFFCFG["NFE"])

    # unwhiten if enabled
    if DIFFCFG["WHITEN"]:
        with open(out_dir / DIFFCFG["WHITEN_STATS"], "rb") as f:
            wz = pickle.load(f)
        ddpm_z = diff.undo_whiten(ddpm_z, wz)

    with torch.no_grad():
        for i in range(ddpm_z.shape[0]):
            zi = torch.from_numpy(ddpm_z[i:i+1]).float().to(device)
            xz = vae.decode(zi).cpu().numpy()
            X_rec = vl.standardize_inverse(xz, muX, sdX).reshape(n_verts, 3)
            vl.write_obj(diffusion_dir / f"diffusion_sample_{i:03d}.obj", X_rec, faces)
    print("[GEN] diffusion objs written ->", diffusion_dir)

    # 6b) linker-conditioned single sample 
    y_target_std = Yz[:1].astype(np.float32)
    vl.export_linker_conditioned_obj(
        vae=vae,
        y_target_std=y_target_std,
        muX=muX,
        sdX=sdX,
        faces=faces,
        n_verts=n_verts,
        out_path=out_dir / "linker_cond_000.obj",
        cfg=CONFIG,
        device=device,
    )

    # 6c) VAE reconstructions 
    vl.export_vae_latent_reconstructions(
        vae=vae,
        Z_mu=Z_mu,
        muX=muX,
        sdX=sdX,
        faces=faces,
        mesh_files=mesh_files,
        n_verts=n_verts,
        out_dir=out_dir / "vae_latent",
        device=device,
    )

    # 6d) VAE prior samples 
    vl.export_vae_prior_samples(
        vae=vae,
        muX=muX,
        sdX=sdX,
        faces=faces,
        n_verts=n_verts,
        out_dir=out_dir / "vae_prior",
        n_samples=24,
        device=device,
    )

    print("[DONE] full pipeline finished.")


if __name__ == "__main__":
    main()
