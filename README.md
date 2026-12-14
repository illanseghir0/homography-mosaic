# Image rectification and mosaics with homographies

**[Live demo](https://illanseghir0.github.io/homography-mosaic/demo/)**: click the 4 corners of a tilted area in a photo, and this project's Python code straightens it, right in your browser (via Pyodide). You can use your own photo; it stays on your computer.

A homography is the transformation that maps one quadrangle onto another, such as a flat surface seen from two viewpoints.
This project implements it from scratch in numpy, then builds on it:
- **estimation**: fit a homography from point pairs;
- **rectification**: turn a tilted area back into a straight rectangle;
- **projection**: paste an image into any quadrangle;
- **cross projection**: swap the content of two areas;
- **mosaics**: stitch several overlapping photos into one.

Image processing course project (TS225), ENSEIRB-MATMECA, 2nd year, 2025–2026. Pair project.

## Results

**Projection, then rectification.** A photo is projected into a tilted quadrangle. Then it is extracted back from the 4 red corners:

![Projection and extraction](figures/projection_extraction.png)

**Cross projection.** Two areas of different sizes swap their content. Both methods give the same result: two passes (extract, then project), or a single pass through a virtual square:

![Cross projection](figures/cross_projection.png)

**Mosaic of 5 photos.** Five overlapping photos of a laptop keyboard. The 4 corners of the same key were clicked in each photo (red dots):

![Input photos](figures/mosaic_inputs.png)

![Mosaic](figures/mosaic.jpg)

The keyboard is reassembled, but you can see ghosting where photos overlap. The causes are listed in the limitations below.

## How it works

All the code is in [`homography.py`](homography.py) (numpy only). Function names are in French, as in the course.

| Function | What it does |
|---|---|
| `homography_estimate` | Each point pair gives 2 linear equations in the 8 unknowns of H (h33 = 1). With 4 or more pairs, it solves them by least squares |
| `homography_apply` | Applies H to points, including the projective division |
| `homography_extraction` | Rectifies a quadrangle into a w × h image. It maps every *output* pixel back into the source, which leaves no holes |
| `homography_projection` | Pastes an image into a quadrangle of another image |
| `homography_cross_projection`, `..._carre` | Swap two quadrangles: in two passes, or through a virtual square [-1, 1]² |
| `i_to_mib`, `mib_transform`, `mib_fusion` | Our MIB structure: Image, Mask of valid pixels, Bounding box in a shared frame. Overlaps are blended as (f1·m1 + f2·m2) / (m1 + m2) |
| `mosaique_2`, `mosaique_plusieurs` | Mosaic of 2 images, then of N images added one at a time |

To regenerate every figure (about 15 s):

```sh
pip install -r requirements.txt
python examples.py
```

## Limitations

- **Points picked by hand**: correspondences are clicked manually, 4 per image, with no automatic feature matching such as SIFT or RANSAC. A few pixels of error is enough to produce the ghosting in the mosaic.
- **Errors add up**: photos are added one after another, so errors accumulate along the chain. The keyboard keys are not perfectly flat, either.
- **Simple rendering**: nearest-neighbour interpolation and a plain average in overlaps, so seams stay visible.
- **Slow**: the core loop is pure Python, one pixel at a time. The 5-photo mosaic takes about 8 s.
- **Demo proportions**: the demo cannot know the real width/height ratio of the area, so it estimates it from the edge lengths.

## Who did what

Pair project with Anaëlle Croisant. We wrote every part together. For cross projection, each of us developed one of the two methods.

## Changes since the graded version

- The functions were separated from the test scripts into `homography.py`.
- `mosaique_plusieurs` read a global variable `points` instead of its `correspondances` argument. This is fixed.
- All figures are regenerated from our own photos only: the test images we had downloaded are not included. The top of photo 4, which showed a computer's taskbar, is masked.
- The browser demo was added.
