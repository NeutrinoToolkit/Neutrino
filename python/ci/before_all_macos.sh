#!/bin/bash
# cibuildwheel before-all on macOS: the dependencies of Neutrino from Homebrew (arm64) or MacPorts (x86_64), put in the
# wheel by delocate, and the official Qt in ~/Qt/current (aqtinstall, only to compile: the wheel uses the Qt of PySide6)
set -euxo pipefail
source "$(dirname "$0")/qt_version.sh"

if [ "$(uname -m)" = x86_64 ]; then
    # Homebrew has no more bottles for Intel: it compiled llvm and rust (for librsvg), over the 6 hours of the job.
    # MacPorts as in the mac-intel job of main.yml; cmake looks in /opt/local and not in /usr/local (pyproject.toml)
    if [ ! -x /opt/local/bin/port ]; then
        curl -fsSL -o /tmp/MacPorts.pkg https://github.com/macports/macports-base/releases/download/v2.12.7/MacPorts-2.12.7-15-Sequoia.pkg
        sudo installer -pkg /tmp/MacPorts.pkg -target /
    fi
    sudo /opt/local/bin/port -N selfupdate
    sudo /opt/local/bin/port -N install fftw-3 gsl cfitsio hdf5 hdf4 tiff libomp librsvg
    # pandoc: the official binary (MacPorts may build it locally, with ghc), where cmake finds it
    curl -fsSL -o /tmp/pandoc.zip https://github.com/jgm/pandoc/releases/download/3.7.0.2/pandoc-3.7.0.2-x86_64-macOS.zip
    echo "5495af2c548bd49fe00c28a7f6dadaa1348e6338b92368d3d6e29fd3e16061d1  /tmp/pandoc.zip" | shasum -a 256 -c -
    unzip -q -o /tmp/pandoc.zip -d /tmp
    sudo cp /tmp/pandoc-3.7.0.2-x86_64/bin/pandoc /opt/local/bin/
else
    # hdf5 and not hdf5-mpi (it would bring open-mpi in the wheel). No Homebrew qt: the official one must be found
    brew install libomp fftw gsl hdf5 libtiff jpeg-turbo cfitsio pandoc librsvg
    brew install iltommi/brews/hdf4 || echo "hdf4 not installed: built without it"
    if brew list qtbase >/dev/null 2>&1 || brew list qt >/dev/null 2>&1; then
        echo "warning: Homebrew Qt is installed, CMAKE_PREFIX_PATH must point to the official Qt"
    fi
fi

python3 -m venv /tmp/aqt
/tmp/aqt/bin/pip install aqtinstall
/tmp/aqt/bin/aqt install-qt mac desktop $QT_VERSION clang_64 -m qtmultimedia --outputdir $HOME/Qt
ln -sfn $HOME/Qt/$QT_VERSION/macos $HOME/Qt/current
# ls $HOME/Qt/current/lib/cmake | head -50
ls $HOME/Qt/current/lib/cmake
