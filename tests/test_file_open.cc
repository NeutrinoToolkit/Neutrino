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
// opening files: an .h5 is an image of neutrino only if written by it, other HDF5 files go to the HDF5 browser; a
// known format that cannot be read is an error, the raw reader only for unknown extensions (one window for all)
#include <QApplication>
#include <QMessageBox>
#include <QTimer>
#include "neutrino.h"
#include "nPanPlug.h"
#include "nPhysFormats.h"
#include "nPhysHdf5.h"
#include "nTest.h"
using namespace nTest;

int main(int argc, char **argv) {
    setup();
    QApplication app(argc, argv);
    neutrino *nw=new neutrino();
    const QString d=folder("files");
    const QString visar=d+"/VISAR_p013356_r0060.h5";
    check(writeFrames(visar, "/VISAR_1w", {"reference", "shot"}, {600, 601}, {}), "an HDF5 file of frames written");
    const std::string vs=QFile::encodeName(visar).toStdString();
    check(!physFormat::phys_can_open(vs), "an HDF5 file of frames is not an image of the core");
    check(physFormat::phys_open(vs).empty(), "the core reads nothing from it");
    // an h5 written by neutrino
    physD img(4, 3, 1.5, "x");
    img.TscanBrightness();
    const QString mine=d+"/mine.h5";
    std::string err;
    check(nHdf5::writeImage(img, QFile::encodeName(mine).toStdString(), "test", err), "an .h5 written by neutrino");
    check(physFormat::phys_can_open(QFile::encodeName(mine).toStdString()), "is an image of the core");
    auto back=physFormat::phys_open(QFile::encodeName(mine).toStdString());
    check(back.size()==1 && back[0].getW()==4 && back[0].point(1,1)==1.5, "and reads back");
    check(nPanPlug::forFile(visar).size()==1, "the HDF5 plugin registered .h5");
    // Neutrino chosen for the HDF5 file of frames: the plugin, not the raw reader
    nw->fileOpen(visar, "Neutrino");
    check(!nw->getPan("nOpenRAW"), "Neutrino chosen for an HDF5 file of frames: no raw reader");
    check(nw->getPan("OpenHdf5")!=nullptr, "the HDF5 browser instead");
    // a known format that cannot be read: the error of its reader, no raw reader
    const QString bad=d+"/bad.tif";
    write(bad, "not a tiff at all");
    QString dialog;
    QTimer t;
    QObject::connect(&t, &QTimer::timeout, [&] { if (auto *m=qobject_cast<QMessageBox*>(QApplication::activeModalWidget())) { dialog=m->text(); m->done(0); } });
    t.start(100);
    nw->fileOpen(bad);
    t.stop();
    info("error shown: "+dialog);
    check(!nw->getPan("nOpenRAW"), "a broken .tif: no raw reader");
    // an unknown extension: the raw reader, one window for all
    const QString unk=d+"/data.xyzraw";
    write(unk, QByteArray(64, '\0'));
    nw->fileOpen(unk);
    check(nw->getPan("nOpenRAW")!=nullptr, "an unknown extension: the raw reader");
    nw->fileOpen(unk);
    int raws=0;
    for (auto *p : nw->getPanList()) if (p->panName()=="nOpenRAW") raws++;
    check(raws==1, QString("a second unknown file: the same raw window (%1)").arg(raws));
    done();
}
