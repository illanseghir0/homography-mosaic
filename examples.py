"""Regenerates every figure of the README from the photos in images/ (python examples.py, about 30 s)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from homography import (homography_extraction, homography_projection, homography_cross_projection,
                        homography_cross_projection_carre, mib_to_image, mosaique_plusieurs)

# Photos of a laptop keyboard, rotated as in the original project
images = [np.rot90(np.array(Image.open(f"images/keyboard_{i}.jpeg")), k=1) for i in range(1, 6)]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"figures/{name}.png", dpi=100)
    plt.close(fig)


def show(ax, img, title):
    ax.imshow(img)
    ax.set_title(title)
    ax.axis("off")


# 1. Projection into a tilted quadrangle, then extraction (rectification) back
src = images[1]
scene = np.full((700, 1000, 3), 225, dtype=np.uint8)
qx = np.array([200, 820, 930, 90])
qy = np.array([90, 160, 600, 520])
projected = homography_projection(src, scene, qx, qy)
rectified = homography_extraction(projected, qx, qy, 800, 600)
Image.fromarray(projected).save("demo/sample.jpg", quality=90)  # sample photo of the browser demo
assert np.abs(rectified.astype(int) - src[::2, ::2][:600, :800].astype(int)).mean() < 40  # same content back

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
show(ax[0], src, "Source photo")
show(ax[1], projected, "Projected into a quadrangle")
ax[1].scatter(qx, qy, c="red", s=40)
show(ax[2], rectified, "Extracted and rectified")
save(fig, "projection_extraction")

# 2. Cross projection: swap two regions of different sizes, two methods
img = images[1]
x1, y1 = np.array([20, 420, 420, 20]), np.array([880, 880, 1150, 1150])
x2, y2 = np.array([700, 1300, 1300, 700]), np.array([150, 150, 450, 450])
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
show(ax[0], img, "Source: red and blue regions")
ax[0].scatter(x1, y1, c="red", s=30)
ax[0].scatter(x2, y2, c="blue", s=30)
show(ax[1], homography_cross_projection(img, x1, y1, x2, y2), "Swap: extract then project")
show(ax[2], homography_cross_projection_carre(img, x1, y1, x2, y2), "Swap: through a virtual square")
save(fig, "cross_projection")

# 3. Mosaic of 5 photos: the same key's 4 corners are picked in every photo
points = {
    0: (np.array([183, 342, 339, 179]), np.array([328, 330, 469, 469])),
    1: (np.array([1295, 1469, 1473, 1298]), np.array([180, 184, 344, 341])),
    2: (np.array([1234, 1411, 1415, 1237]), np.array([897, 901, 1070, 1071])),
    3: (np.array([124, 301, 294, 116]), np.array([964, 966, 1129, 1131])),
    4: (np.array([687, 877, 880, 689]), np.array([501, 506, 681, 689])),
}
fig, ax = plt.subplots(1, 5, figsize=(20, 3.4))
for i, im in enumerate(images):
    show(ax[i], im, f"Photo {i + 1}")
    ax[i].scatter(*points[i], c="red", s=12)
save(fig, "mosaic_inputs")

mosaic = mib_to_image(mosaique_plusieurs(images, points))
Image.fromarray(mosaic).resize((mosaic.shape[1] // 2, mosaic.shape[0] // 2)).save("figures/mosaic.jpg", quality=88)
print("Figures written to figures/")
