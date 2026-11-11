"""Save the MiniPET detector-gap mask, resized like Simone's load_miniPET_sino: (111, 210) bool, True = measured."""
import nibabel as nib, numpy as np, torch
import torchvision.transforms.functional as TF

data = np.asarray(nib.load("sino40min.sino.mnc").get_fdata())          # (planes, radial, views)
gap2d = (np.abs(data) <= 1e-3).mean(axis=0) >= 0.5                     # same gap pattern in every plane
valid = torch.as_tensor((~gap2d)[None].astype(np.float32))              # (1, 147, 180)
mask = TF.resize(valid, [111, 210])[0] > 0.999                          # (111, 210); partly-gap bins = gap
torch.save(mask, "data/gap_mask_minipet.pt")
print(f"saved: {100 * (1 - mask.float().mean()):.1f}% gaps")