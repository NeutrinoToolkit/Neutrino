Draws on the image shown the contour line (iso-line) at a level around a centre: e.g. the half-maximum contour of a
focal spot, or the edge of a region above a threshold. The contour is a closed line of Neutrino: its window gives
its points (copy, export as text), the profile of the image along it, and extracts the region inside it as a new
image (**Extract path in new image**).

For the statistics of a focal spot (FWHM, energy inside the contour, encircled energy) use **FocalSpot**, which
traces the same contour.

Settings
--------

- **Blur** [px]: σ of the gaussian blur applied to a copy of the image before tracing (0: none), against the noise.
  The image itself is not changed. The blur widens a spot: keep it small compared to the size of the contour.
- **Level**: the value of the contour.
  - With **%** checked: a fraction of the range of the (blurred) image, level = min + (max − min) × value / 100
    (50%: the half maximum above the minimum, not above a background).
  - Unchecked: a value of the image, in its units.
- **Set image origin to contour centre**: after tracing, moves the origin of the image to the centre used (the
  maximum, see below), e.g. to read the distances from the spot on the rulers.
- **Draw**: traces the contour. The contour is not updated by itself: press it again after changing the image or a
  value.

The centre
----------

The contour drawn is the one that goes around the centre (an image can have several contours at the same level,
e.g. several spots): the line found going right from the centre until the level is crossed, followed until it
closes. The centre is:

- the **origin of the image** if it is not (0,0);
- otherwise the **maximum** of the blurred image.

So once an origin is set (by **Set image origin to contour centre** or by hand), the next contours are traced around
it: set the origin to (0,0) (e.g. in **Image list**) to go back to the maximum, or set it on another spot.

The centre must be above the level, otherwise there is no contour around it: the status bar says **cannot trace
contour** and the previous contour stays. A contour that reaches the border of the image is closed along the border.
Missing pixels (NaN) take the mean of their neighbours for the tracing.

The status bar gives the level used (in the units of the image) and the number of points of the contour.

Toolbar
-------

- <img src="../../resources/icons/center.png" width="16" /> **Set image origin**: the next double click on the image
  sets its origin there: the centre of the next contour (e.g. a secondary spot).
- <img src="../../resources/icons/line.png" width="16" /> **Show contour line window**: the window of the contour
  line (its points, colour, width, the profile along it).
