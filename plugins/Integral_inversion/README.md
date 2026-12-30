Abel inversion of an image of a cylindrically symmetric object: from a quantity integrated along the line of
sight (e.g. the phase of an interferogram) it gives the local quantity per unit length (e.g. the refractive index
or the density) as a function of the distance from the symmetry axis.

The inversion is done independently for each point of the axis, on the profile perpendicular to the axis:

    f(r) = -1/π ∫ F'(y) / √(y² - r²) dy      (y from r to ∞)

where F(y) is the image value at distance y (in pixels) from the axis and f(r) the result (in units of the
image per pixel).

Typical use
-----------

1. Choose the **image** (e.g. the `phase_2pi` of the Interferometry pan) and, if needed, a reference to
   **Subtract** (e.g. the phase without the plasma).
2. Show the axis (**line** button of the toolbar) and put it on the symmetry axis of the object.
3. Choose the algorithm and the physics (tab), then **Calculate**.

Axis
----

The axis is a line on the image (toolbar: **line** shows its window with the points). It is *monotone*: each column
(horizontal axis) or each row (vertical axis) crosses it once, and the profiles are taken perpendicular to it
(vertical profiles for a horizontal axis). The axis can be a polyline or a **bezier** curve, to follow an object
that is not straight. **flipline** switches between horizontal and vertical.

Each profile starts on the axis and goes to the border of the image; the two sides of the axis are inverted
separately, and the value on the axis is their average. Beyond the border the profile is continued with its last
value: only the derivative of the profile is used, so a constant background does not matter, but the profile
should be **flat at the border** of the image (a profile still decreasing at the border is cut, and the result
near the border is wrong).

Image
-----

The operations on the image, in order:

- **Subtract**: the reference image (same size) is subtracted.
- **Blur** [px]: gaussian blur before the inversion (off at 0). The inversion uses the derivative of the
  profile, which amplifies the noise, mostly near the axis: a blur of a few pixels is often needed.
- **Multiply**: the image is multiplied by this factor (nothing at 1). E.g. -1 if the phase of the plasma is
  positive.
- **Phase in fringes (×2π)**: the image is a phase in fringes (as from Interferometry), converted to radians
  before applying the physics (only for the **Neutral** and **Plasma** tabs).

Inversion Algorithm
-------------------

- **Abel**: direct integration of the formula above, exact for a profile linear between the pixels.
- **Abel-HF**: Hankel-Fourier method (Fourier transform of the profile, then inverse Hankel transform). More
  accurate than **Abel**, mostly near the axis (≈1e-4 against ≈1e-2 on a gaussian), with the same noise, but
  slower (≈1.5×).
- **Symmetric**: the two sides of the axis are averaged (over the length both sides have inside the image) and
  inverted once: the result is symmetric about the axis. It removes the asymmetries of the image (e.g. a tilt of
  the background) and reduces the noise, at the cost of the true asymmetries of the object. Beyond the length of
  the shorter side the result is 0.
- **Probe** [nm]: wavelength of the probe beam (Neutral and Plasma).
- **Scale** [µm/px]: size of the pixel in the object plane (all the physics).
- **Calibrate the image** (checked by default): the image (and the reference, if used) take this scale, in µm on
  both axes, at each change of the scale or of the image chosen; the rulers, the mouse, the lineouts, the Plot tab
  and the result then show µm. Opening the tool changes nothing. Uncheck it to keep the axes of the images as they
  are (e.g. calibrated otherwise: the scale used by the physics is still this one).

Physics
-------

The tab chosen when calculating sets the conversion of the result f (phase per pixel, in radians), with the
wavenumber k = 2π/λ of the probe and the pixel size Δx:

- **None**: the inverted image, in units of the image per pixel.
- **Neutral**: density of a neutral gas [m⁻³] from its **Molar Refractivity** K (Lorentz-Lorenz), with the
  refractive index n = 1 + f/(k Δx):

        N = N_A (n² - 1) / (3K)

  K[H2]=2.01e-6, K[He]=5.23e-7, K[Ar]=4.2e-6 [m³/mol].
- **Plasma**: electron density [m⁻³] from the cold plasma dispersion law, for a density much lower than the
  critical density n_c = ε₀ mₑ ω²/e²:

        n_e = -2 n_c f / (k Δx)

  The phase of a plasma is negative (n < 1): a positive phase gives a negative density (use **Multiply** -1).
- **Protons**: charge density [C m⁻³] for the proton radiography with protons of **Energy** [MeV], at
  **Distance** [cm] from the detector with **Magnification** M: the inverted image times
  2ε₀ M E / (d Δx), with E in eV (i.e. the voltage E/e). The scale of the result is set in cm.

Output
------

- **Min** / **Max**: the result is clipped to these values (empty: no limit).
- **Erase previous**: the new result replaces the previous one, otherwise a new image is added.
- **AutoUpdate**: the inversion runs again each time the axis is moved. If the axis moves during an inversion, one
  more inversion runs at its end with the last position. On large images an inversion takes some time (≈1.6 s for
  1500×1500 pixels): the result follows the axis with a delay.

During the calculation the progress is shown in the status bar of the pan, with a **Stop** button.

Uncertainty
-----------

With **Uncertainty** checked, an image **σ** is made next to the result (replaced with it by **Erase previous**),
in the units of the result. It combines in quadrature:

- **the noise of the input**, propagated exactly. Both inversions are linear: on each side of the axis the result
  is f = M F, with M the matrix of the inversion of a profile (including the padding beyond the border of the
  image). For a noise of σ per pixel, var f_i = σ² Σ_j M_ij². With **Blur** the noise is correlated (gaussian of the
  same radius) and its covariance is used. With **Symmetric**, the correlation of the two sides near the axis is
  also used (they share the axis pixel). The σ of the input, per pixel, after the reference and before the blur,
  in the units of the image:
  - **Manual σ**: given, e.g. the phase noise measured in a region without object, or from Interferometry;
  - **σ from the border**: measured on the outer 10% of each profile, from the differences of neighbouring pixels
    (a smooth background cancels). The object must not reach the border of the image. The value used is written in
    the status bar.

  The multiplication, the fringes→radians conversion and the physics are applied to the σ too. Gas is not linear:
  σ goes through it as (N(f+σ) − N(f−σ))/2.
- **the position of the axis** (**Axis ±1 px**): two more inversions with the axis moved by +1 and −1 px across it,
  half their difference. It is large where the profile changes fast and where the object is not symmetric about
  the axis. Each inversion takes the time of the main one.

The Min/Max cut is not applied to σ. The noise is strongly amplified near the axis (the derivative of the profile
and the 1/√(y²−r²) of the kernel): σ grows towards r = 0. Near the border of the image (within about three blur
radii) the blur mirrors the image, and σ is slightly underestimated there. The systematic errors of the parameters
(wavelength, resolution, molar refractivity) are not included.

Not symmetric, the two sides are inverted separately: half their difference at the same distance, |f₋ − f₊|/2,
is an independent check, shown in the Plot tab. If it is much larger than σ, the axis is not on the symmetry axis or
the object is not cylindrical.

Plot
----

The tab **Plot** shows a cut of the last inversion perpendicular to the axis (a column for a horizontal axis, a row
for a vertical one), through the axis point at **Cut at** (pixels of the image along the axis):

- in red (left scale) the **input**: the image as inverted, after the reference, the blur and the multiplication;
- in blue (right scale) the **inverted** profile: the result after the physics and the Min/Max cut, with its units.
- with **Uncertainty**: the band ±σ around the inverted profile, its two parts (σ noise, dashed; σ axis ±1 px,
  dash-dot) and the half difference of the two sides (green, dotted).

The horizontal scale is the distance from the axis, in the units of the image scale (px if the scale is 1); the
label gives the position of the cut. With **Follow the mouse** the cut moves with the mouse on the image (only
inside the extent of the axis), and the vertical marker of the plot shows the mouse. The right button on the plot
copies or saves the curves (text) and the picture. The plot is updated at each inversion.
