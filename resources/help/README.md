Neutrino shows and analyses images of physics experiments (cameras, image plates, interferograms, spectra...):
each image keeps its values (not only a picture), with a world scale and origin, and the analysis tools work on
them.

This help has a page for each tool that has one, listed on the left by menu. The search field shows only the pages
containing a text. <img src="../icons/help.png" width="16" /> at the right of the toolbar (or F1) opens this help; in a tool,
**Help** in its <img src="../icons/gearPy.png" width="16" /> menu (or F1) opens its page.

In the shortcuts, Ctrl is ⌘ on macOS. All of them are on the page [Keyboard shortcuts](help/keyboard_shortcuts.html)
(Ctrl+K), made from the menus of the window.

A first analysis
----------------

1. **File → Open** the reference and the shot (or drag them on the window).
2. Give the image its world units: **Image → Set origin** and the scale in **Mouse info** (or **Find peaks** on a
   grid, a ruler or a calibration spectrum), see *World coordinates* below.
3. Draw the region of interest (**Image → Paths**) and open the tool from the menu **Analysis** (the table *Which
   tool* below), e.g. **Interferometry** then **Integral inversion**, or **Visar**. The tools make new images (the
   results) and plots.
4. Keep the results: **Save Image** for an image with its values, the
   <img src="../icons/saveTxt.png" width="16" /> and <img src="../icons/saveClipboard.png" width="16" /> buttons of
   a tool for its curves and numbers (text, with the parameters in the header for some tools), **Save Session** to
   come back later, **File → Python recorder** or **Image → Copy as Python** to do it again on the next shot.

Images
------

- **File → Open** (Ctrl+O), or drag the files on the window. Neutrino reads:
  - tif (8, 16, 32 bit, float, multi-page), fits (the 2D images), txt (columns of numbers separated by spaces or
    tabs; `#` comments), HDF4 (`.hdf`), the sessions (`.neus`) and Neutrino binaries (`.neu`), and `.gz` of
    these;
  - camera and scanner files: Fuji image plates (`.inf` with its `.img`, converted to PSL), Princeton SPE, Andor
    SIF, PCO `.b16` and `.pcoraw`, Hamamatsu `.img`, `.imd`/`.imi`, Shimadzu `.dat`;
  - the usual picture formats (png, jpg, bmp...): grey levels, or the three colours as three images with
    **Separate RGB images** in the preferences.

  Some files are opened by a tool, which registers their extension: **HDF5** (`.h5`, `.hdf5`, `.nxs`, and the
  `.hdf` that are HDF5) by the window **OpenHdf5**, which shows the tree of the file to choose the datasets; the
  FITS **cubes** by **MUSE**. When both Neutrino and a tool can read a file, a dialog asks which one to use. A file
  that nobody can read goes to **Open RAW** (Ctrl+Shift+O), which reads raw numbers given the size, the type and the
  header to skip.
- **File → Open Glob** opens all the files matching a pattern (e.g. `*.tif`, several separated by `;`) in a
  folder and its subfolders; **Open Recent**, and **Reopen saved** (Ctrl+Shift+R) opens again the file of the shown
  image. **Monitor** (menu File) lists a folder and opens the new files as soon as they are written (e.g. during
  the shots).
- **Save Image** (Ctrl+S) saves the shown image; the extension chooses the format:

  | extension | values | scale, origin, name |
  |---|---|---|
  | `.fits` | double, lossless | scale and origin |
  | `.tif` | double (64-bit float) | scale, origin, units (and the non-linear axes) |
  | `.neu` | double (Neutrino binary, as in the sessions) | all, with the properties |
  | `.h5`, `.hdf5` | HDF5, double (dataset `/neutrino`, written by **OpenHdf5**) | scale, origin and names |
  | `.hdf` | HDF4 | scale and origin |
  | `.txt`, `.dat` | text, a row per line, tab separated, all the digits | scale, origin and units, in a `#` header |
  | `.png`, `.jpg`... | **the picture (the colours), not the values** | none |

  Saving as a picture asks first. The `#` header of the text files is skipped by other programs as a comment (e.g.
  `numpy.loadtxt`). A `.dat` is read back as text, unless it has the size of a Shimadzu file. A name without
  extension saves a session. **Save numbered images** saves all the images as `name0`, `name1`... in the chosen
  format.
- **Export** (Ctrl+E) saves what is seen (the colours, with the rulers and the colorbar; pdf and svg are vectorial),
  **Export all** (Ctrl+Shift+E) all the images, **Export all original name** each one with the name of its file.
- **Save Session** (Ctrl+Shift+S): all the images, the objects and the open tools with their values in one `.neus`
  file, opened again as it was. The images made by the tools are saved too, unless **Do not save dynamical images**
  is checked in the preferences.
- A window holds several images: **Image → Buffers** (Ctrl+Up, Ctrl+Down) goes through them, Ctrl+D closes the one
  shown. The list of the images (and their scale, origin, names) is
  <img src="../../plugins/Image_list/info.png" width="16" /> **Image list** (Alt+I); **Properties** (menu Image,
  Shift+P) shows the metadata read from the file and those added by the tools.
- **File → New** (Ctrl+N) opens another window.

View
----

- Zoom: +, −, = (fit), Ctrl+wheel, or a pinch on a touchpad.
- The mouse shows its position and the value of the pixel in the status bar. The arrows move the mouse cursor by
  a pixel (with Shift by 5), Return records the point (in **Mouse info**). **Image → Change mouse** (Ctrl+M) changes
  its shape.
- **Show/Hide ruler** (Ctrl+R) and **grid** (Ctrl+G): in world units.
- **Copy pixmap** (Ctrl+C) copies what is seen to the clipboard.

Colours
-------

- **Colortable**: Ctrl+Left and Ctrl+Right change the palette, **Colorscale** (Ctrl+Alt+C) chooses it and the range.
- **Rescale 99.9%** (Ctrl+9) puts the colour range on 99.9% of the pixels, Ctrl+[ and Ctrl+] show less or more
  of them, **Rescale reset** (Ctrl+A) the whole range. With Alt: all the images.
- Ctrl+drag on the image: the colour range of the pixels under the mouse.
- Gamma: > and <, . resets it.
- <img src="../icons/lockOpen.png" width="16" /> in the toolbar locks the colours: the next image shown takes the
  colour range and the gamma of the current one.

World coordinates
-----------------

Each image has an origin [px] and a scale [units/px] along x and y, used by the rulers, the mouse and the tools.

- **Image → Set origin** (Ctrl+0): the origin at the mouse (Ctrl+Shift+0: for all the images).
- The origin, the scale and the units can be written in **Mouse info** or in **Image list**; **Find peaks**
  calibrates them from the peaks of a grid or of a spectrum.
- An axis can be **non linear**, a polynomial of the pixel (e.g. the dispersion of a spectrometer): see
  **Image list**.

Objects
-------

**Image → Paths** (and <img src="../icons/rect.png" width="16" /> in the toolbar): lines, rectangles, points and
ellipses on the image, also used by the tools (lineouts, regions...). Tab goes through them.

- Drag an object or its points with the mouse; the arrows move the one with the focus (with Shift by 10).
- A double click (or W, or the menu of the right button) opens its window: position, size, colour, save and load.
- A line: A and P add a point at the end or at the start, D removes the last one, C closes it, B makes it a
  Bézier curve, X and Y make it horizontal or vertical, R a rectangle.
- A rectangle: X, Y or E expand it to the width, the height or the whole image.
- Backspace deletes the selected object (the objects of a tool close it, after a confirmation).

Image operations
----------------

**Image → Transform**: rotations by 90˚, flips, transpose (also <img src="../icons/rotateLeft.png" width="16" /> in
the toolbar). The other operations (crop, rotation by any angle, mathematics between images...) are in the menu
**Analysis**.

The tools
---------

The tools (menus **Analysis**, **Image**, **File**) are windows working on the image shown, and they follow it
when it changes. **Window → Open by name** (Ctrl+X) opens one by its name. At the right of their toolbar:

- <img src="../icons/loadPref.png" width="16" /> <img src="../icons/savePref.png" width="16" />: load and save
  their settings in a file. The settings are kept from one time to the next anyway; opening a tool holding Alt (or
  **Reset** in the menu below) starts again from the default ones.
- <img src="../icons/gearPy.png" width="16" />: **Help** (their page of this help, F1), **Copy as Python** (the commands that set the values of the window),
  **Show widget names** (their names for Python), a screenshot of the window.

Most tools that make images have **erase previous**: checked, the new results replace those of the previous run;
unchecked, they are added (e.g. to compare two settings). The long calculations (e.g. the wavelets) show their
progress in the status bar of the tool, with a **Stop** button.

Which tool
----------

The menu where each tool is, if it is not **Analysis**, is written after it; those with a page in this help are in
the list on the left.

| to... | tool |
|---|---|
| read the position, the value, distances and angles; set the scale and the units | **Mouse info** (Ctrl+Alt+M) |
| calibrate the axes from a grid, a ruler or a spectrum | **Find peaks** |
| plot a profile along a row, a column or both | **Lineout** → **Lineout H** (H), **Lineout V** (V), **Lineout H V** |
| plot a profile along any line | a line (**Image → Paths**), the plot in its window (double click) |
| average a rectangle along x and y (with the mean and the standard deviation) | **Lineout** → **Box lineout** |
| compare the same line on several images | **Lineout** → **Compare lines** |
| the phase of an interferogram (shot and reference), then the density | **Interferometry**, then **Integral inversion** |
| the phase of a single interferogram | **Wavelet** |
| velocity, reflectivity and temperature from VISAR and SOP streaks | **Visar** (before: **Ghost fringes** if a window gives ghost fringes) |
| the size and the energy of a focal spot | **FocalSpot** |
| contour lines at a level | **Contours** |
| Fourier transforms and filters | **Spectral analysis** |
| arithmetic between images, blur, median, log, crop, resize... | **Math operations** |
| any formula of the pixels and of the images | **Function** |
| ratio shot/reference (reflectivity, transmission) | **Reflectivity** |
| rotate by any angle | **Rotate** (90˚ and flips: **Image → Transform**) |
| align two images by points (translation, rotation, scale, shear) | **Affine transformation** |
| keep or replace the inside of a region | **RegionPath** |
| mask the pixels above or below a cutoff value | **Cutoff mask** |
| fill a region from the pixels around it (e.g. a defect) | **Interpolate path** |
| cut several image plates out of a scan, with the fading correction | **XRD** |
| the datasets of an HDF5 file | **OpenHdf5** |
| a spectral cube (FITS) | **MUSE** |
| the colour table and its range | **Colorscale** (menu Image) |
| a magnified view around the mouse | **ZoomWin** (menu Image, Ctrl+Alt+Z) |
| images from a camera, a folder that fills during the shots | **Camera**, **Monitor** (menu File) |

Preferences
-----------

**Preferences** (also in the toolbar of the tools): among the others,

- **Icons**: the size of the icons of the toolbars, in pixels (the window, its tools, and the windows opened later),
  and their theme.
- **Global font**: the font of the image (rulers, colorbar) and of the plots of the tools.
- **Panels font**: the font and size of the tools (and of the Python recorder), applied at once to those open and
  to those opened later.
- **Open new window**: each file opened in a new window. **Separate RGB images**: the colour pictures as three
  images (red, green, blue) instead of the grey levels.
- **New images defaults**: when **Enable** is checked, each file opened afterwards is changed as set there (rotation,
  crop, flips, origin, scale, subtraction and multiplication, median, blur, colours) before it is shown. Practical
  for a series of shots of the same detector, but the values read are then not those of the file: uncheck it when it
  is not needed (it is kept from one time to the next). When they change an image the status bar says so, and the
  name of the image says how (e.g. `open_defaults(shot.tif, fast_rotate=90, crop=...)`, in **Image list** and
  **Properties**); **Copy as Python** and the **Python recorder** write them in the script
  (`w.setProperty("newImageDefaults", ...)`), which then gives the same images on another computer.
- **Force use of dot decimal separator**: the numbers written and read with a dot whatever the language of the
  system (the text files exported for other programs).

The preferences and the values of the tools are kept in `~/Library/Preferences/com.neutrino.plist` (macOS),
`~/.config/neutrino.conf` (Linux) or the registry `HKEY_CURRENT_USER\Software\neutrino` (Windows). With the
environment variable `NEUTRINO_SETTINGS` set to a folder, Neutrino uses `neutrino.ini` in that folder instead: a
separate profile (e.g. for a beamtime, or for scripts and tests that must not change the usual settings).

Python
------

The `neutrino` module (`pip install neutrino-toolkit`) opens Neutrino windows from Python, with the images as
numpy arrays and the tools driven by script: `win.openPan("Find_peaks")`, then `pan.set(name, value)`,
`pan.button(name)`... with the names of the widgets (<img src="../icons/gearPy.png" width="16" /> → **Show widget
names**, or **Copy as Python** for all the values of a tool).

- **File → Python recorder**: **Record** writes what is done in the window as a Python script (open files, open
  tools, the values changed, the buttons pressed, the image operations); **Copy** and **Save** take it. While
  recording, a red dot is in the status bar. Only what the user does is written: what a tool or a session does by
  itself is replayed by the commands (e.g. the tools of a `.neus` are taken with `w.getPan(...)`).
- **Image → Copy as Python**: the script that makes the shown image again from its history: the files it comes
  from, then the tools that made it with their values and their commands, in the order they ran.

For a series of shots: the **Shot number change** of **Visar**, **File → Open Glob**, the **Monitor**, or a
script recorded once and run in a loop over the files (an example on the page [Python](PythonREADME.html)).

The full description is on the page [Python](PythonREADME.html).
