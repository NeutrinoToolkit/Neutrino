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
// Visar with HDF5 files (one per run, all the cameras in it): the image in the file after the pattern
// (...\.h5$:/VISAR_1w/image[0]), the frames by number or by label (the dataset type of the group), the train ids,
// without the HDF5 browser and without images chosen before
#include <QApplication>
#include <QComboBox>
#include <QLineEdit>
#include <QStatusBar>
#include "neutrino.h"
#include "Visar.h"
#include "VisarShots.h"
#include "nPhysHdf5.h"
#include "nTest.h"
using namespace nTest;

int main(int argc, char **argv) {
    setup();
    QApplication app(argc, argv);
    // run 70: reference then shot; run 71: the other way round; run 72: no reference. Another camera (VISAR_2w) in
    // the same files. Frame values run*10 + frame
    const QString P=folder("tree")+"/online-processing/run_0051_0100";
    auto file=[&](int run) { return P+QString("/run_%1/VISAR/VISAR_p013356_r%1.h5").arg(run, 4, 10, QChar('0')); };
    check(writeFrames(file(70), "/VISAR_1w", {"reference", "shot"}, {700, 701}, {1000, 1001}) &&
          writeFrames(file(71), "/VISAR_1w", {"shot", "reference"}, {711, 710}, {1011, 1010}) &&
          writeFrames(file(72), "/VISAR_1w", {"shot", "dark"}, {720, 721}, {1020, 1021}), "HDF5 files written");
    for (int run : {70, 71, 72}) writeFrames(file(run), "/VISAR_2w", {"reference", "shot"}, {2000+run, 2001+run}, {});
    neutrino *nw=new neutrino();
    // as chosen once in the HDF5 browser: the frames 0 and 1 of /VISAR_1w/image of run 70
    nPhysD *ref=nullptr, *shot=nullptr;
    for (int k=0;k<2;k++) {
        physD img; std::string err;
        check(nHdf5::readNamed(QFile::encodeName(file(70)).toStdString(), "/VISAR_1w/image["+std::to_string(k)+"]", img, err), "frame "+QString::number(k)+" read "+QString::fromStdString(err));
        img.TscanBrightness();
        nPhysD *p=new nPhysD(std::move(img));
        nw->addShowPhys(p);
        (k ? shot : ref)=p;
    }
    check(ref->getShortName()=="VISAR_1w/image[0]" && shot->getShortName()=="VISAR_1w/image[1]" && !ref->prop.have("frameLabel"),
          QString("short names %1, %2: no label guessed").arg(QString::fromStdString(ref->getShortName()), QString::fromStdString(shot->getShortName())));
    nw->setProperty("panWithoutSavedValues", true);
    auto *v=new Visar(nw);
    auto *refC=child<QComboBox>(v, "refImage", "-VISAR1"), *shotC=child<QComboBox>(v, "shotImage", "-VISAR1");
    auto pick=[](QComboBox *c, nPhysD *p) { for (int i=0;i<c->count();i++) if (c->itemData(i).value<nPhysD*>()==p) c->setCurrentIndex(i); };
    pick(refC, ref);
    pick(shotC, shot);
    check(refC->currentText().endsWith("/VISAR_1w/image[0]"), "in the combo: "+refC->currentText());
    v->refreshGlob(0);
    auto *gRef=child<QLineEdit>(v, "globRef", "-VISAR1"), *gShot=child<QLineEdit>(v, "globShot", "-VISAR1");
    check(gRef->text()=="^run_\\d+_\\d+/run_\\d+/VISAR/VISAR_p\\d+_r(\\d+)\\.h5$:/VISAR_1w/image[0]", "refresh, reference: "+gRef->text());
    check(gShot->text().endsWith("\\.h5$:/VISAR_1w/image[1]"), "refresh, shot: "+gShot->text());
    auto *combo=v->findChild<QComboBox*>("comboShot");
    QStringList items;
    for (int i=0;i<combo->count();i++) items << combo->itemText(i);
    check(items==QStringList({"70", "71", "72"}), "the runs: "+items.join(" | "));
    auto val=[](QComboBox *c) { nPhysD *p=c->currentData().value<nPhysD*>(); return p ? (int)p->point(0,0) : -1; };
    combo->setCurrentText("71");
    check(val(refC)==711 && val(shotC)==710, QString("run 71 with [0] and [1]: the frames by number (reference %1, shot %2)").arg(val(refC)).arg(val(shotC)));
    nPhysD *r71=refC->currentData().value<nPhysD*>();
    check(r71 && QString::fromStdString(r71->getFromName()).endsWith("r0071.h5") && r71->getName()=="/VISAR_1w/image[0]", "from the file of run 71, the same image");
    check(!nw->getPan("OpenHdf5"), "the HDF5 browser was not opened");
    check(nw->physList.size()==2, QString("the images of the run before closed: %1 open").arg(nw->physList.size()));
    // the labels, written by hand
    QString f, it;
    VisarShots::split(gRef->text(), f, it);
    gRef->setText(f+":/VISAR_1w/image[reference]");
    gShot->setText(f+":/VISAR_1w/image[shot]");
    combo->setCurrentText("70");
    combo->setCurrentText("71");
    check(val(refC)==710 && val(shotC)==711, QString("run 71 with [reference] and [shot]: reference %1, shot %2").arg(val(refC)).arg(val(shotC)));
    check(refC->currentText().endsWith("/VISAR_1w/image[1] reference") && shotC->currentText().endsWith("/VISAR_1w/image[0] shot"), "read by label, shown in the combos: "+refC->currentText()+" / "+shotC->currentText());
    QString msg=v->statusBar()->currentMessage();
    check(msg.contains("reference 1010") && msg.contains("shot 1011"), "train ids in the status bar: "+msg);
    combo->setCurrentText("72");
    msg=v->statusBar()->currentMessage();
    check(msg.contains("no frame \"reference\""), "run 72 (no frame reference): "+msg);
    // another camera of the same files
    gRef->setText(f+":/VISAR_2w/image[0]");
    gShot->setText(f+":/VISAR_2w/image[1]");
    combo->setCurrentText("71");
    check(val(refC)==2071 && val(shotC)==2072, QString("VISAR_2w of the same file: %1, %2").arg(val(refC)).arg(val(shotC)));
    // no image chosen before (a new session): the patterns say it all
    for (nPhysD *p : QList<nPhysD*>(nw->physList)) nw->removePhys(p);
    gRef->setText(f+":/VISAR_1w/image[0]");
    gShot->setText(f+":/VISAR_1w/image[1]");
    combo->setCurrentText("70");
    check(val(refC)==700 && val(shotC)==701, QString("no images before: run 70 from the patterns (reference %1, shot %2)").arg(val(refC)).arg(val(shotC)));
    check(!refC->currentText().contains("reference"), "read by number: no label "+refC->currentText());
    done();
}
