Brings one image onto another by an affine transformation (translation, rotation, scale, shear), defined by three
pairs of matching points: e.g. two cameras looking at the same target, a reference and a shot that moved, or an
image to put in the frame of a calibration image.

Images and points
-----------------

- **Images**: the first image (top combo) and the second image (bottom combo).
- Each image has a line of three points: **red** on the first image, **blue** on the second (the
  <img src="../../resources/icons/line.png" width="16" /> buttons open their windows, to type the coordinates). A
  line is shown only on its image. Put the three points of each line on the same three features, in the same order
  (point 1 on feature A in both images, and so on). Only the first three points of a line are used.
- The three points of a line must not be aligned: choose features far from each other, around the region of
  interest (the transformation is exact at the three points and extrapolated elsewhere).

The two matrices are updated when a point moves:

- **forward**: from the pixels of the first image to the pixels of the second,
  x' = A00 x + A01 y + A02, y' = A10 x + A11 y + A12;
- **backward**: its inverse, from the second image to the first.

The coefficients are in pixels (not in the units of the image scale).

Transform
---------

- **first to second**: the first image transformed into the frame of the second (forward); **second to first**:
  the other way. The pixels of the result are those of the target frame: pixel (i, j) of the result takes the value
  of the source image at the transformed position (bilinear interpolation), so the result can be compared to (or
  subtracted from) the other image pixel by pixel.
- The size of the result is that of the transformed image (its bounding box).
- The combo below gives the value of the pixels that fall outside the source image: **NaN** (ignored by most
  tools), **Min**, **Max**, **Mean** (of min and max) of the source image, or **0**.
- **crop**: keeps only the rectangle of the toolbar (<img src="../../resources/icons/rect.png" width="16" />
  **Crop rectangle**, in the pixels of the result).
- **erase previous**: the new result replaces the previous one instead of adding an image.

A message says when the transformation is invalid (aligned or coincident points, or a result too large).

Toolbar
-------

- <img src="../../resources/icons/remove.png" width="16" /> **Reset points**: the two lines and the crop rectangle back
  to their initial place.
- <img src="../../resources/icons/rect.png" width="16" /> **Crop rectangle**: shows the rectangle used by **crop**.
- <img src="../../resources/icons/refresh2.png" width="16" /> **Find shift**: for two images of the same size that
  differ by a translation only: measures the shift by phase correlation (in whole pixels) and places the blue line as
  the red one moved by it. The status bar gives the shift. Rotation or scale are not found: set the points by hand
  then.
