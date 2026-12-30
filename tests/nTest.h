/*
 *
 *    Copyright (C) 2013 Alessandro Flacco, Tommaso Vinci All Rights Reserved
 *
 *    This file is part of neutrino.
 *
 *    Neutrino is free software: you can redistribute it and/or modify
 *    it under the terms of the GNU Lesser General Public License as published by
 *    the Free Software Foundation, either version 3 of the License, or
 *    (at your option) any later version.
 *
 *    Neutrino is distributed in the hope that it will be useful,
 *    but WITHOUT ANY WARRANTY; without even the implied warranty of
 *    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *    GNU Lesser General Public License for more details.
 *
 *    You should have received a copy of the GNU Lesser General Public License
 *    along with neutrino.  If not, see <http://www.gnu.org/licenses/>.
 *
 *    Contact Information:
 *	Alessandro Flacco <alessandro.flacco@polytechnique.edu>
 *	Tommaso Vinci <tommaso.vinci@polytechnique.edu>
 *
 */
#ifndef nTest_H
#define nTest_H

// What the tests share (CONTRIBUTING.md, Tests): the checks, the folder they work in and the files they make.
// Each test is a program: it prints a line per check ("ok" or "FAIL" and what was checked) and its exit code is
// the number of failures. ctest runs it in its own folder of the build tree, offscreen, with the settings in that
// folder (NEUTRINO_SETTINGS): the preferences of the user are never read nor written.

#include <QByteArray>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QObject>
#include <QString>
#include <QStringList>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef HAVE_LIBHDF5
#include <hdf5.h>
#endif

namespace nTest {

inline int &failures() { static int n = 0; return n; }

inline void check(bool ok, const QString &what) {
    fprintf(stderr, "%s %s\n", ok ? "ok  " : "FAIL", what.toUtf8().constData());
    if (!ok) failures()++;
}
inline void check(bool ok, const std::string &what) { check(ok, QString::fromStdString(what)); }
inline void check(bool ok, const char *what) { check(ok, QString::fromUtf8(what)); }

inline void info(const QString &what) { fprintf(stderr, "     %s\n", what.toUtf8().constData()); }

// the end of a test: the number of failures as exit code. Without the teardown of the windows (std::_Exit): it
// would save their settings and is not what is tested
[[noreturn]] inline void done() {
    fprintf(stderr, "failures: %d\n", failures());
    fflush(stderr);
    fflush(stdout);
    std::_Exit(failures() > 255 ? 255 : failures());
}

// before the application: offscreen and the settings in the folder of the test, also when a test is run by hand
// (ctest sets them already)
inline void setup() {
    if (qgetenv("QT_QPA_PLATFORM").isEmpty()) qputenv("QT_QPA_PLATFORM", "offscreen");
    if (qgetenv("NEUTRINO_SETTINGS").isEmpty()) qputenv("NEUTRINO_SETTINGS", QFile::encodeName(QDir::currentPath() + "/settings"));
}

// a folder for the files of a test (made empty)
inline QString folder(const QString &name) {
    QDir d(QDir::currentPath() + "/" + name);
    d.removeRecursively();
    QDir().mkpath(d.path());
    return d.path();
}

// a file with some text (the folders are made)
inline bool write(const QString &path, const QByteArray &content = QByteArray()) {
    QDir().mkpath(QFileInfo(path).path());
    QFile f(path);
    if (!f.open(QIODevice::WriteOnly)) return false;
    f.write(content);
    return true;
}

// a text image w x h, all of value v (the text format of neutrino: one row per line)
inline bool writeTextImage(const QString &path, int w, int h, double v) {
    QByteArray row;
    for (int x = 0; x < w; x++) row += QByteArray::number(v, 'g', 17) + (x + 1 < w ? " " : "\n");
    QByteArray all;
    for (int y = 0; y < h; y++) all += row;
    return write(path, all);
}

// the child of a pan, also with the suffix of a tab (Visar: name-VISAR1)
template <class T> T *child(QObject *parent, const QString &name, const QString &suffix = QString()) {
    T *x = suffix.isEmpty() ? nullptr : parent->findChild<T *>(name + suffix);
    if (!x) x = parent->findChild<T *>(name);
    if (!x) info("missing widget " + name);
    return x;
}

#ifdef HAVE_LIBHDF5
// an HDF5 file like the ones of a VISAR at European XFEL: in the group (e.g. /VISAR_1w) the dataset image of the
// frames [n][h][w] (uint16, frame k all of values[k]), the dataset type with the label of each frame and the
// dataset trainId
inline bool writeFrames(const QString &path, const std::string &group, const std::vector<std::string> &labels,
                        const std::vector<int> &values, const std::vector<unsigned long long> &trainIds,
                        int w = 5, int h = 4) {
    QDir().mkpath(QFileInfo(path).path());
    const size_t n = values.size();
    // a file there gets another group
    hid_t f = QFile::exists(path) ? H5Fopen(QFile::encodeName(path).constData(), H5F_ACC_RDWR, H5P_DEFAULT)
                                  : H5Fcreate(QFile::encodeName(path).constData(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (f < 0) return false;
    hid_t g = H5Gcreate2(f, group.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    hsize_t d[3] = {n, (hsize_t)h, (hsize_t)w};
    std::vector<unsigned short> v(n * w * h);
    for (size_t i = 0; i < v.size(); i++) v[i] = values[i / (w * h)];
    hid_t s = H5Screate_simple(3, d, nullptr);
    hid_t ds = H5Dcreate2(g, "image", H5T_STD_U16LE, s, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    H5Dwrite(ds, H5T_NATIVE_USHORT, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
    hsize_t nl = labels.size();
    hid_t s1 = H5Screate_simple(1, &nl, nullptr);
    hid_t st = H5Tcopy(H5T_C_S1);
    H5Tset_size(st, H5T_VARIABLE);
    std::vector<const char *> cl;
    for (auto &l : labels) cl.push_back(l.c_str());
    if (nl) {
        hid_t dt = H5Dcreate2(g, "type", st, s1, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(dt, st, H5S_ALL, H5S_ALL, H5P_DEFAULT, cl.data());
        H5Dclose(dt);
    }
    hsize_t nt = trainIds.size();
    hid_t s2 = H5Screate_simple(1, &nt, nullptr);
    if (nt) {
        hid_t di = H5Dcreate2(g, "trainId", H5T_STD_U64LE, s2, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(di, H5T_NATIVE_ULLONG, H5S_ALL, H5S_ALL, H5P_DEFAULT, trainIds.data());
        H5Dclose(di);
    }
    H5Sclose(s2);
    H5Tclose(st);
    H5Sclose(s1);
    H5Dclose(ds);
    H5Sclose(s);
    H5Gclose(g);
    return H5Fclose(f) >= 0;
}
#endif

} // namespace nTest

#endif
