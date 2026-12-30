The content of HDF5 files (`.h5`, `.hdf5`, `.nxs`, and the `.hdf` that are HDF5: Neutrino itself reads the HDF4
ones): the tree of the groups, the datasets and their attributes, to open the images and see the data.

**File → Open** (or a file dropped on the window) opens an HDF5 file here; the window can also be opened from the
menu **Analysis** and its <img src="../../resources/icons/plus.png" width="16" /> **Open** button. Several files
can be open in the tree at the same time.

The tree
--------

One line per group, dataset and attribute, with its type (e.g. `int16`, `float64`, `string`, `compound`) and its
dimensions. The status bar shows the path of the line in the file.

**Double click** on a dataset:

- 2D numbers: opened as an image (with the name of the dataset as short name, the path as name);
- 3D numbers `[frame][y][x]` (e.g. a series of camera frames): a menu, **Open mean of the frames** (the NaN are
  skipped), **Open frame...** (its number, from 0) or **Open all frames** (asks above 20 frames);
- 1D numbers, and 2D ones that look like a few columns of data (one size up to 3, or up to 16 with the other
  one at least 8 times larger): a table of the values;
- small 2D datasets (both sizes below 100) can be both: a menu, with the guess in bold;
- a dataset whose elements are 2D arrays: the image of their mean.

Strings, compound types (tables of records) and the datasets of more than 3 dimensions are shown but cannot be
opened.

The right button on a line gives the same choices, and **Copy values** (the numbers to the clipboard, one row per
line, tab separated, with a dot as decimal separator) and **Copy path** (the path in the file, e.g. for a script).
The table window has **Copy** (Ctrl+C): the selected rows, or all of them.

**erase previous**: the images opened replace those opened before by this window (to go through the datasets
without filling the image list).

Metadata
--------

The attributes of a dataset are in the tree, under it. When an image is opened, the attributes written by Neutrino
(`physOrigin`, `physScale`, `physName`, `physShortName`) set its origin, scale and names, and all the other
attributes become properties of the image (**Properties**, menu Image; `img.properties()` in python): those of the
dataset, and those of the groups containing it up to the file (the nearest wins, e.g. an exposure time on the
dataset over one on the file). Numbers stay numbers, two numbers become a pair, strings and lists of up to 64
numbers become text; longer ones stay only in the tree. An attribute with the name of a property of Neutrino
(`origin`, `scale`, `units`..., `phys_`...) gets the prefix `hdf5_`.

Toolbar
-------

- <img src="../../resources/icons/plus.png" width="16" /> **Open**: one or more HDF5 files.
- <img src="../../resources/icons/remove.png" width="16" /> **Close**: removes the files of the selected lines from
  the tree.
- <img src="../../resources/icons/saveClipboard.png" width="16" /> **Copy**: the path of the selected line.
- <img src="../../resources/icons/save.png" width="16" /> **Save**: writes the image shown in Neutrino in an
  HDF5 file, as the dataset `/neutrino` (float64, compressed if the library can), with its origin, scale and names
  as attributes: it is opened back with them. **Save Image** of the window writes the same with the extension
  `.h5` or `.hdf5`, without this window open (`.hdf` is HDF4).

From Python: `w.fileOpen("shot.h5")` opens the file in this window (`w.fileOpen("file.hdf", "OpenHdf5")` to choose
it); the datasets are then opened from the tree. To read many datasets in a script, `h5py` gives them as numpy arrays,
and `w.addShowPhys(array, name)` shows them.
