Contributing to Neutrino
========================

This is the guide for developers: how to build, how the code is organised, how to write a plugin, how the python
module and the releases work. The user documentation is elsewhere: the [README](README.md) (installation),
the help of the program ([resources/help/README.md](resources/help/README.md)), the help of each pan
(`plugins/<name>/README.md`) and the [python module](python/README.md).

Build
-----

CMake >= 3.18 (>= 3.26 for the python wheel), a C++17 compiler, git (the version is computed from the history:
clone the repository, don't use a tarball) and:

| needed | for |
|---|---|
| Qt 6: Core, Gui, Widgets, Svg, PrintSupport, Network, Multimedia, MultimediaWidgets | everything (Multimedia: only the Camera pan) |
| FFTW 3 with `fftw3_threads` (not on Windows) | Fourier transforms |
| GSL and `gslcblas` | maths |
| libtiff, libjpeg, zlib | file formats |
| OpenMP (optional only with MSVC/clang-cl) | parallel loops |

Optional (found automatically, otherwise the feature is left out with a message from cmake):

| optional | without it |
|---|---|
| HDF4 (`mfhdf` and `df`/`hdf`) | no `.hdf` (HDF4) images |
| HDF5 (C library) | no `OpenHdf5` pan |
| CFITSIO | no `.fits` images, no `MUSE` pan |
| pandoc (>= 2.19 preferred) | no help pages (Help buttons hidden) |
| python3 + `rsvg-convert` (librsvg) or Inkscape | the dark mode uses the light icons |

The dependencies are found in [resources/cmake/FindNeutrinoDeps.cmake](resources/cmake/FindNeutrinoDeps.cmake);
the CI ([.github/workflows/main.yml](.github/workflows/main.yml)) is the reference for the package names of each
system.

### macOS (Homebrew)

```
brew install cmake qt fftw gsl libtiff jpeg-turbo libomp cfitsio hdf5 pandoc librsvg
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
open build/src/Neutrino.app                 # runs from the build tree (rpath to the build libraries)
```

`libomp` is found through `brew --prefix libomp` (top [CMakeLists.txt](CMakeLists.txt)); give another Qt with
`-DCMAKE_PREFIX_PATH=<Qt>`. HDF4 is not in Homebrew core (the CI uses `iltommi/brews/hdf4`). A standalone bundle:
`make install` (copies the app and its libraries into `build/Neutrino.app`), then
`../resources/macPackage/prepareapp.sh` from `build` (macdeployqt, `.dmg` and `.zip`). The Intel job of the CI uses
MacPorts instead (see its OpenMP flags).

### Linux

Debian/Ubuntu/Mint:

```
sudo apt install g++ cmake git qt6-base-dev qt6-base-private-dev qt6-svg-dev qt6-multimedia-dev qt6-tools-dev \
     libxkbcommon-dev libgl1-mesa-dev libvulkan-dev libfftw3-dev libgsl-dev libtiff-dev libhdf4-dev libhdf5-dev libcfitsio-dev pandoc librsvg2-bin lsb-release
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
build/src/Neutrino
```

Fedora: `dnf install gcc-c++ cmake git qt6-*-devel fftw-devel gsl-devel libtiff-devel hdf-devel hdf5-devel
cfitsio-devel pandoc librsvg2-tools lsb_release rpm-build`. `make package` makes the `.deb` or `.rpm` (CPack,
[resources/cmake/Package.cmake](resources/cmake/Package.cmake), it needs `lsb_release`); the AppImage is made by
linuxdeploy (job `AppImage` of the CI).

### Windows

The packages of the releases are **cross-compiled with MinGW from Fedora** (job `windows` of the CI:
`mingw64-cmake ..; make package` → NSIS installer and zip; FFTW and HDF4 are compiled there). A native MSVC/clang-cl
build is used only for the python wheel (vcpkg, [python/ci/before_all_windows.sh](python/ci/before_all_windows.sh));
it is the starting point for a native build of the app, which is not tested by the CI.

### Debug build

`-DCMAKE_BUILD_TYPE=Debug` adds `-O0 -ggdb -D__phys_debug=10` (verbosity: `-DDEBUG_LEVEL=n`); the `DEBUG(...)` and
`DEBUG(level, ...)` macros of [nPhysImage/tools.h](nPhysImage/tools.h) print only then. Release builds define `QT_NO_DEBUG_OUTPUT` (no `qDebug`).

Layout
------

```
nPhysImage/   the image library, no Qt: nPhysImageF<T> (physD = nPhysImageF<double>), file formats (physFormat),
              maths (physMath), wavelets/unwrap (physWave), the property map (anymap.h: anydata = std::variant)
src/          the application, built as libNeutrino (shared; static for the wheel) + a small main.cc
  neutrino.*      the main window: images (nPhysD*), file open/save, sessions (.neus), menus built from the plugins
  nGenericPan.*   base class of every tool window ("pan"): image combos, saved values, threads, scripting, help
  nPanPlug.*      the plugin registry (NEUTRINO_PLUGIN)
  nPhysD.h        nPhysD = physD + its display cache (palette, gamma, display range)
  nCore.*         application-wide state shared by the windows (log, palettes, preferences, exceptions)
  nRecorder.*     records the user's actions as a python script
  graphics/       the view (nView), overlay objects (nLine, nRect, nPoint, nEllipse), plots (vendored QCustomPlot)
  pans/           pans built in the app (preferences, raw file opener)
plugins/<Name>/  one directory per pan (a few contain sub-plugins, e.g. Lineout/Lineout_H)
python/         the nanobind module `neutrino` (neutrino_python.cc), its wheel build, CI scripts, examples, tests
tests/          the tests (ctest), one program per test (see Tests below)
resources/      cmake modules, icons, colormaps, help, packaging (macPackage, linuxPackage, winPackage), test-files
```

Architecture
------------

* **Images.** `nPhysImageF<T>` owns its pixels in a `std::vector<T>`; `Timg_buffer` (flat) and `Timg_matrix`
  (rows, `[y][x]`) are raw aliases into it, refreshed by every copy/move. Copies are deep (no reference counting);
  use moves for big images. Metadata (name, origin, scale, history, display range...) is in
  `prop`, a `std::map<std::string, anydata>`; note that `prop["key"]` inserts the key, use `prop.have("key")` to test.
* **Windows.** Each `neutrino` (QMainWindow) owns its images as raw `nPhysD*` (`getBufferList()`): add them with
  `addPhys`/`addShowPhys`, replace with `replacePhys`, delete with `removePhys`. Anyone else holding an `nPhysD*`
  must check it with `nPhysExists()` before using it: there are no shared or weak pointers. The window emits
  `physAdd`, `physDel`, `bufferChanged`, `mouseAtMatrix`, ...; the pans listen to them.
* **Pans.** A pan is an `nGenericPan` (a QMainWindow) whose `.ui` is loaded with `setupUi(this)` and which calls
  `show()` at the end of its constructor. The `nGenericPan` constructor connects the window's signals to its virtual
  slots (`mouseAtMatrix`, `bufferChanged`, `imageMousePress`...: override the ones you need); `show()` adds the
  toolbar buttons (help, settings, python), fills the image combos and restores the saved values. Conventions in the `.ui` (dynamic properties, `stdset="0"`):
  * `neutrinoImage` (bool) on a `QComboBox`: it is filled and kept in sync with the images of the window; read it
    with `getPhysFromCombo(combo)`;
  * `neutrinoSave` (bool) on any input widget: its value is saved (QSettings, and the `.ini` of the pan) and
    restored, and recorded in the python scripts;
  * a QToolBar named `toolBar` gets the standard buttons.
  The object names are the names used by python (`pan.set("name", value)`, `pan.button("name")`), so renaming a
  widget breaks the users' scripts.
* **Images made by a pan** go through `nGenericPan::addShowPhys`/`replacePhys` (not `nparent->...`), so they get
  the history of the pan (`stampHistory`).
* **Long calculations**: `runThread(params, func, title, n)` runs `void func(void *params, int &iter)` in a
  `panThread` while the pan is disabled and shows a progress bar (`iter` out of `n`) with a Stop button; `func`
  increments `iter` and must return when it finds `iter == -1` (stopped). Work on copies of the images: the main
  window stays usable meanwhile. OpenMP is used inside nPhysImage.
* **Plugins** are compiled into libNeutrino (not loaded at run time): every directory of `plugins/` with a
  `CMakeLists.txt` calling `ADD_NEUTRINO_PLUGIN()` ([resources/cmake/NeutrinoPlugin.cmake](resources/cmake/NeutrinoPlugin.cmake))
  is an OBJECT library made of all the `*.h *.cc *.cpp *.ui *.qrc` of its directory; its `README.md` becomes its
  help page (pandoc). At the end of its header, `NEUTRINO_PLUGIN(...)` ([src/nPanPlug.h](src/nPanPlug.h)) registers it
  during the static initialisation through an inline variable; the menus and the toolbar are built from
  `nPanPlug::all()`. Because the registration is a static initialiser, keep plugins as OBJECT libraries (in a
  static library the linker would drop them; the wheel links libNeutrino with `WHOLE_ARCHIVE` for this reason).

### `NEUTRINO_PLUGIN`

```
NEUTRINO_PLUGIN(Class, Menu;Submenu, ":icons/icon.png", QKeySequence, order, "ext1 ext2", canOpen);
```

Only the class is required. The menu path is written **without quotes** (it is stringified; `;` separates
submenus, empty = `Analysis`). A plugin with an icon also gets a toolbar button, placed by `order`. The menu text is
the class name with `_` shown as spaces.

**Opening files.** A plugin that lists extensions (lowercase, no dot, separated by spaces) must override
`virtual void openFile(QString)`; `canOpen` is an optional `bool(const QString&)`, quick, that looks inside the file
to claim only some of the files with those extensions (e.g. `OpenHdf5::canOpen`, `MUSE::canOpen` for 3D fits).
When the user opens a file (File → Open, drag and drop, command line, recent files), `neutrino::fileOpenAsk` lists
who can open it: neutrino itself (`physFormat::phys_can_open`, QImage, `.neus`) and `nPanPlug::forFile(fname)`. With
one candidate it is opened directly, with several the user chooses; the chosen plugin's pan is reused if already
open, otherwise created, and gets `openFile(fname)`. The plugin extensions are added to the filter of the Open
dialog. From python: `w.fileOpen(fname, "PluginName")`.

The formats are read and written by nPhysImage (`nPhysFormats`, and `nPhysHdf5` for HDF5), each optional library
behind its `HAVE_LIB...` (found in `resources/cmake/FindNeutrinoDeps.cmake`): a plugin like OpenHdf5 is the user
interface (the browser of the file), not the reader.

### A minimal plugin

`plugins/My_tool/CMakeLists.txt`:

```cmake
ADD_NEUTRINO_PLUGIN()
```

`plugins/My_tool/My_tool.h`:

```cpp
#ifndef My_tool_H_
#define My_tool_H_
#include "nGenericPan.h"
#include "ui_My_tool.h"          // from My_tool.ui (a QMainWindow named My_tool), generated by AUTOUIC

class My_tool : public nGenericPan, private Ui::My_tool {
    Q_OBJECT
public:
    Q_INVOKABLE My_tool(neutrino *);
public slots:
    void doIt();
};

NEUTRINO_PLUGIN(My_tool, Analysis);
#endif
```

`plugins/My_tool/My_tool.cc`:

```cpp
#include "My_tool.h"
#include "neutrino.h"

My_tool::My_tool(neutrino *parent) : nGenericPan(parent) {
    setupUi(this);
    connect(actionDo, &QAction::triggered, this, &My_tool::doIt);   // an action of the toolbar of the .ui
    show();                                                          // last: restores the saved values
}

void My_tool::doIt() {
    nPhysD *img = getPhysFromCombo(image);    // a QComboBox "image" with the property neutrinoImage
    if (!img) return;
    nPhysD *out = new nPhysD(*img);           // deep copy
    physMath::phys_multiply(*out, 2.0);
    out->TscanBrightness();
    addShowPhys(out);                         // the window owns it from now on
}
```

Add a `README.md` (help page) and optionally a `.qrc` with icons (a `.svg` next to a `.png` icon gives its dark
version). Re-run cmake (the plugin directories and files are globbed with `CONFIGURE_DEPENDS`). `plugins/Rotate` is
a short real example; `plugins/OpenHDF5` one that opens files. A pan can also be written in python, without
compiling: [python/examples/custom_pan.py](python/examples/custom_pan.py).

Python module
-------------

[python/neutrino_python.cc](python/neutrino_python.cc) (nanobind) wraps the windows, images (numpy copies in and out)
and pans; [python/README.md](python/README.md) is its user documentation and its help page in the app.

* development build: `cmake -DNEUTRINO_PYTHON_MODULE=ON ...` (nanobind from pip if installed, otherwise
  downloaded), then `PYTHONPATH=build/python python3 -c "import neutrino"`. The module must use the same Qt as
  PySide6: on macOS the build makes it use PySide6's Qt when the versions are equal (`NEUTRINO_PYSIDE_QT`, a warning
  otherwise).
* wheel: `pip install .` (scikit-build-core, [pyproject.toml](pyproject.toml)): `NEUTRINO_WHEEL=ON` makes
  nPhysImage, libNeutrino and the plugins static inside the module, linked to the Qt of the PySide6 package; the Qt
  used to build must not be newer than the minimum PySide6 of `pyproject.toml` ([python/Wheel.cmake](python/Wheel.cmake)
  checks it). No Camera pan in the wheel (no QtMultimedia). The CI builds them with cibuildwheel
  (`[tool.cibuildwheel]`, scripts in `python/ci/`).

Tests
-----

[tests/](tests) holds the tests of nPhysImage, of the application and of the plugins, built with Neutrino (CMake
option `NEUTRINO_TESTS`, on except for the wheel) and run by `ctest` in the build folder:

```
make -j6 && ctest --output-on-failure -j6
```

Each test is a program `tests/test_<name>.cc` that prints a line per check (`ok` or `FAIL` and what it checks) and
exits with the number of failures; `ctest -R visar -V` runs some of them and shows all their lines. ctest runs each
in its own folder of the build tree (`tests/work/<test>`), offscreen, with the settings in that folder
(`NEUTRINO_SETTINGS`): the preferences of the user are never touched. The files a test needs are made by the test
(images, directory trees of runs, HDF5 files), so nothing outside the repository is used. The CI runs them on Ubuntu
and macOS.

A new test: write `tests/test_<name>.cc` with [tests/nTest.h](tests/nTest.h) (`setup()` before the application,
`check(condition, what)`, `done()` at the end; `folder`, `write`, `writeTextImage`, `writeFrames` for the files,
`child` for the widgets of a pan) and add `neutrino_test(test_<name> [PLUGINS <plugin>...] [HDF5])` to
[tests/CMakeLists.txt](tests/CMakeLists.txt): `PLUGINS` gives the headers of the plugins it uses (they are compiled in
libNeutrino), `HDF5` builds it only when Neutrino reads HDF5. A pan is tested as the user drives it: create it on a
`neutrino` window (with the property `panWithoutSavedValues`, so that it starts from its defaults), set its widgets
(found by name) and check the images and the widgets.

Also:

* [python/tests/test_wheel.py](python/tests/test_wheel.py): a smoke test of the module (offscreen, no display), run
  by cibuildwheel on every wheel; run it locally with `QT_QPA_PLATFORM=offscreen python3 python/tests/test_wheel.py`
  after installing the wheel;
* sample files in [resources/test-files](resources/test-files) for manual checks of the readers.

Other programs that open windows or pans read and write the settings (the saved values of the pans, the recent
files...): run them with `NEUTRINO_SETTINGS=<folder>` so that they use `<folder>/neutrino.ini` instead of the
settings of the user (see `src/nSettings.h`), e.g. `NEUTRINO_SETTINGS=$(mktemp -d) QT_QPA_PLATFORM=offscreen ./mytest`.

Before pushing, build in Release (warnings are on: `-Wall`), run `ctest`, and open a few test files and the pans you
touched. A change that fixes a bug or adds a feature should come with a test.

Releases and versions
---------------------

* The version is `major.minor.patch`: `major.minor` is the `version` line of [pyproject.toml](pyproject.toml), `patch`
  is the number of commits since the commit that last changed that line
  ([python/ci/version.py](python/ci/version.py); the app gets the same number in
  [resources/cmake/GitVersion.cmake](resources/cmake/GitVersion.cmake)). A full clone is needed (the CI checks out
  with `fetch-depth: 0`). To start a new minor version change that line only.
* The CI runs on every push to any branch and builds all the packages and wheels. On `master` and `modernization`
  the `release` job then replaces the assets of the prerelease `latest` (master) or `latest-<branch>`, tag moved to
  the pushed commit; it needs at least the `mac-arm` and `windows` jobs to succeed (the others are
  `continue-on-error`: check their status yourself).
* PyPI (`neutrino-toolkit`, trusted publishing, jobs `pypi-check` and `pypi`, only from `master` and `modernization`):
  the wheels are published when the last commit of the push has `[pypi]` in its message, or automatically for the
  first build of a new `major.minor`. All 15 wheels (3 pythons x 5 platforms) must have been built, otherwise nothing
  is published.
* So: don't put `[pypi]` in a commit message by accident, and don't bump `major.minor` in a commit you are not
  ready to publish.

Conventions
-----------

* C++17, Qt 6 API without the deprecated functions before Qt 5.15 (`QT_DISABLE_DEPRECATED_BEFORE`). Use function
  pointer `connect`s (no `SIGNAL`/`SLOT` strings), `override`, `nullptr`, `QPointer` for Qt objects that may be
  deleted under you.
* Class names: `n...` for the Qt side (`nGenericPan`, `nPhysD`), `phys...` for nPhysImage (no Qt in nPhysImage).
  Plugin class = directory name = `.ui` class = python name of the pan.
* Settings: always `nSettings` (`src/nSettings.h`), never `QSettings("neutrino","")` or `QSettings()`: one place
  decides where they are (and `NEUTRINO_SETTINGS`).
* Indentation: 4 spaces. Each file starts with the LGPL header.
* Warnings: keep the Release build free of new warnings (QCustomPlot is vendored, its warnings are known).
* Commits: a short message saying what changed and why; the history is the place for removed code, not comments.
* Don't commit build directories, `.neus` sessions or `CMakeLists.txt.user`.
