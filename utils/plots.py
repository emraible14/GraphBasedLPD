from einops import rearrange
import math
import sys
import os

sys.path.append(os.getcwd())

import matplotlib.pyplot as plt
from utils.scanners import Scanner

def plot_sino(scan: Scanner, sino):
    cols = 7
    rows = math.ceil(scan.proj.lor_descriptor.num_planes / cols)

    _, ax = plt.subplots(rows, cols, figsize=(2 * cols, 2 * rows))
    ax = ax.ravel()

    for i in range(rows * cols):
        if i < scan.proj.lor_descriptor.num_planes:
            ax[i].imshow(
                sino[:, :, i].T,
                cmap="grey",
            )
            ax[i].set_title(f"sino plane {i}", fontsize="medium")
        else:
            ax[i].set_axis_off()
    plt.tight_layout()
    plt.show()

def plot_img(scan: Scanner, img):
    cols = 4
    rows = math.ceil(scan.IMG_DEPTH / cols)

    _, ax = plt.subplots(rows, cols, figsize=(2 * cols, 2 * rows))
    ax = ax.ravel()

    for i in range(rows * cols):
        if i < scan.IMG_DEPTH:
            ax[i].imshow(
                img[:, i, :].T, cmap="grey"
            )
            ax[i].set_title(f"img plane {i}", fontsize="medium")
        else:
            ax[i].set_axis_off()

    plt.tight_layout()
    plt.show()