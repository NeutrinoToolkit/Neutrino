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
#include <QtGui>
#include <QWidget>

#include "nGenericPan.h"
#include "ui_OpenHdf5.h"

#ifndef OpenHdf5_H_
#define OpenHdf5_H_

// #include "hdf5.h"
// #include "hdf5_hl.h"
// the HDF5 reading and writing is in nHdf5io (no Qt, tested on its own)
#include "nHdf5io.h"

#include "neutrino.h"

class OpenHdf5 : public nGenericPan, private Ui::OpenHdf5 {
    Q_OBJECT

public:
    Q_INVOKABLE OpenHdf5(neutrino *);
    static bool canOpen(const QString &fname) { return nHdf5::isHdf5(QFile::encodeName(fname).toStdString()); }
    // for NEUTRINO_SAVER
    static bool saveImage(const physD &image, const QString &fname, QString &error);

public slots:
    QString getFilename(QTreeWidgetItem*);

    void itemEntered(QTreeWidgetItem*, int=-1);
    void openData(QTreeWidgetItem*, int=-1);
    void removeFile();
    void showFile();
    void showFile(QString);
    void openFile(QString fname) override { showFile(fname); }
    // void scanGroup(hid_t, QTreeWidgetItem *);
    // void scanAttribute(hid_t, QTreeWidgetItem *, nPhysD* = nullptr);
    // void scanDataset(hid_t, QTreeWidgetItem *);

    // int phys_write_Hdf5(nPhysD *phys, std::string fname);
    // nPhysD* phys_open_Hdf5(QString fname, std::string dataName);
    // void scan_attributes(hid_t aid, nPhysD *my_data);

    void copyPath();
    void saveFile();
    void contextMenu(QPoint);

private:
    void addNode(QTreeWidgetItem *, const nHdf5::Node &);
    void addAttributes(QTreeWidgetItem *, const std::vector<nHdf5::Attribute> &);
    QMenu *dataMenu(QTreeWidgetItem *);
    void openImage(QTreeWidgetItem *);
    void openFrame(QTreeWidgetItem *);
    void openAllFrames(QTreeWidgetItem *);
    void openFramesMean(QTreeWidgetItem *);
    void copyValues(QTreeWidgetItem *);
    void showTable(QTreeWidgetItem *);
    void showImages(std::vector<physD> &);
    QList<nPhysD*> openedPhys;      // images opened by this window (the ones "erase previous" removes)
};

// (hdf: neutrino opens the HDF4 ones itself, the HDF5 ones come here)
NEUTRINO_PLUGIN(OpenHdf5,File,"",QKeySequence(),1,"h5 hdf5 hdf nxs",OpenHdf5::canOpen);
// Save (and python fileSave) to .h5/.hdf5: the dataset /neutrino with origin and scale (.hdf stays HDF4)
NEUTRINO_SAVER(OpenHdf5, "h5 hdf5", OpenHdf5::saveImage);

//// ai posteri
//class OpenHdf5Plug : public QObject, nPanPlug {
//    Q_OBJECT
//    Q_INTERFACES(nPanPlug)
//    Q_PLUGIN_METADATA(IID "org.neutrino.plug")
//public:
//    OpenHdf5Plug() {qRegisterMetaType<OpenHdf5 *>(name()+"*");}
//    QByteArray name() {return "OpenHdf5";}
//    QString menuEntryPoint() { return QString("Analysis"); }
//};

#endif
