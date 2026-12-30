MUSE
====

Spectral cubes in FITS (e.g. of the MUSE spectrograph, or any FITS file with a 3D image `[λ][y][x]`): an image per
wavelength, and the spectrum of the point under the mouse.

**File → Open** (or a file dropped on the window) gives the FITS files with a cube to this window (if the file also
has 2D images, a dialog asks whether to open them in Neutrino or here); opened from the menu **Analysis**, the window
asks for a file (**O** opens another one). The images are shown with the first FITS row at the bottom (north up).

- The image shown is the plane of the current wavelength (the slider and the spin box), or the mean of all the
  planes (**Switch mean/plane**, M).
- The plot is the spectrum: the sum of the pixels within **radius** [px] of the mouse (a square of 2·radius+1
  pixels; 0: the pixel alone). With **Real time / click** (C) it follows the mouse, otherwise a click on the image
  chooses the point. A double click on the plot shows the plane of that wavelength. The title of the plot is the
  pixel (FITS, from 1) and its RA and Dec in degrees (from the TAN projection of the header).
- **%**: the colour range of the images keeps this percentage of the pixels.
- **Rest λ**: with the wavelength of a line at rest, the toolbar shows the redshift z = λ/λ<sub>rest</sub> − 1 of
  the current wavelength.
- The wavelengths come from the keywords `CRVAL3` and `CD3_3` of the header.

Shortcuts (on the image or on the window):

  - `Left`, `Right`: previous, next wavelength (with Shift: 10)
  - `P` or `Space`: play/stop the wavelength movie; `+`, `-`: faster, slower
  - `M`: switch between the plane and the mean image
  - `C`: spectrum in real time or on click
  - `Shift+S` (**Export txt**): saves the current spectrum in a text file, asking the folder and the prefix of the
    name; `S` saves it at once with the last ones (the name is the prefix and the pixel, e.g. `spec_012_034.txt`)
  - `O`: open a FITS file
