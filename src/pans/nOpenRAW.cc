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
#include "nOpenRAW.h"
#include "nSettings.h"
#include "neutrino.h"
#include "nCore.h"
#include "nPhysFormats.h"

// physWavelets

nOpenRAW::nOpenRAW(neutrino *nparent) : nGenericPan(nparent)
{
    setupUi(this);
    connect(okButton, &QPushButton::pressed, this, &nOpenRAW::doOpen);
    show();
}

void nOpenRAW::checkStringList() {
	fileList.removeDuplicates();
	if (fileList.size()>0) {
        okButton->setText(tr("Open ")+QLocale().toString(fileList.size())+tr(" image")+(fileList.size()>1?tr("s"):""));
	} else {
        okButton->setText(tr("No image"));
	}
}

void nOpenRAW::add(QString fname) {
	fileList << fname;
	checkStringList();
}

void nOpenRAW::add(QStringList fnames) {
	fileList << fnames;
	checkStringList();
}

void nOpenRAW::doOpen () {
	foreach (QString fname, fileList) {
        nPhysD *datamatrix = new nPhysD(widthSB->value(), heightSB->value(), 0.0,fname.toLocal8Bit().constData());
        datamatrix->setFromName(fname.toLocal8Bit().constData()); // the file read by phys_open_RAW
        // physFormat::phys_open_RAW(datamatrix,kind->currentIndex(), skipSB->value(), endian->isChecked());
        try {
            physFormat::phys_open_RAW(datamatrix,kind->currentIndex(), skipSB->value(), endian->isChecked());
        } catch (std::exception &e) {
            nCore::self()->showException((fname+": "+QString(e.what())).toUtf8().constData());
            delete datamatrix;
            continue;
        }
		if (datamatrix && datamatrix->getSurf()>0) {
			datamatrix->setShortName(QFileInfo(fname).fileName().toStdString());
			datamatrix->setFromName(fname.toStdString());
			datamatrix->setType(PHYS_FILE);
			nparent->addShowPhys(datamatrix);
			
			nSettings settings;
			QStringList listarecentfiles=settings.value("recentFiles").toStringList();
			foreach (QString str, listarecentfiles) {
				if (!QFile(str).exists()) {
					listarecentfiles.removeAll(str);
				}
			}
			listarecentfiles.prepend(fname);
			listarecentfiles.removeDuplicates();
			while (listarecentfiles.size()>20) {
				listarecentfiles.removeLast();
			}
			settings.setValue("recentFiles",listarecentfiles);
			
			nparent->updateRecentFileActions();
		}
	}
}

