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
// Visar: the list of the runs from the patterns and the change of run (the reference and the shot of the run
// opened, the ones of before closed; a run with several shots is one entry per shot, a run without reference is
// skipped)
#include <QApplication>
#include <QComboBox>
#include <QLineEdit>
#include "neutrino.h"
#include "Visar.h"
#include "nTest.h"
using namespace nTest;

int main(int argc, char **argv) {
    setup();
    QApplication app(argc, argv);
    // text images, all of value run*1000 + the last digits of their number
    const QString root=folder("tree")+"/online-processing";
    struct Run { QString group; int run; QStringList ids; };
    for (auto &r : QList<Run>{{"run_0001_0050", 13, {"111_reference"}}, {"run_0001_0050", 14, {"121_reference", "161_shot"}},
                              {"run_0051_0100", 72, {"221_reference", "261_shot"}}, {"run_0051_0100", 74, {"341_shot", "361_shot"}},
                              {"run_0051_0100", 75, {"421_reference", "461_shot", "481_shot"}}}) {
        for (auto &id : r.ids)
            writeTextImage(root+"/"+r.group+QString("/run_%1/VISAR/VISAR_1w_DEWARPED_2829000%2.txt").arg(r.run, 4, 10, QChar('0')).arg(id), 8, 6, r.run*1000+id.left(3).toInt());
    }
    neutrino *nw=new neutrino();
    const QString r14=root+"/run_0001_0050/run_0014/VISAR/";
    auto r=nw->fileOpen(r14+"VISAR_1w_DEWARPED_2829000121_reference.txt");
    auto s=nw->fileOpen(r14+"VISAR_1w_DEWARPED_2829000161_shot.txt");
    check(r.size()==1 && s.size()==1, "run 14 opened");
    if (r.isEmpty() || s.isEmpty()) done();
    nw->setProperty("panWithoutSavedValues", true);
    auto *v=new Visar(nw);
    auto *refC=child<QComboBox>(v, "refImage", "-VISAR1"), *shotC=child<QComboBox>(v, "shotImage", "-VISAR1");
    auto pick=[](QComboBox *c, nPhysD *p) { for (int i=0;i<c->count();i++) if (c->itemData(i).value<nPhysD*>()==p) c->setCurrentIndex(i); };
    pick(refC, r[0]);
    pick(shotC, s[0]);
    v->refreshGlob(0);
    info("base "+child<QLineEdit>(v, "globDirRef", "-VISAR1")->text()+", patterns "+child<QLineEdit>(v, "globRef", "-VISAR1")->text()+" "+child<QLineEdit>(v, "globShot", "-VISAR1")->text());
    auto *combo=v->findChild<QComboBox*>("comboShot");
    QStringList items;
    for (int i=0;i<combo->count();i++) items << combo->itemText(i);
    check(items==QStringList({"14", "72", "75 · 1", "75 · 2"}), "the runs: "+items.join(" | ")+" (13: no shot, 74: no reference)");
    auto value=[](QComboBox *c) { nPhysD *p=c->currentData().value<nPhysD*>(); return p ? (int)p->point(0,0) : -1; };
    combo->setCurrentText("72");
    check(value(refC)==72221 && value(shotC)==72261, QString("run 72: reference %1, shot %2").arg(value(refC)).arg(value(shotC)));
    combo->setCurrentText("75 · 2");
    check(value(refC)==75421 && value(shotC)==75481, QString("run 75 · 2: reference %1, shot %2 (the second shot)").arg(value(refC)).arg(value(shotC)));
    combo->setCurrentText("75 · 1");
    check(value(shotC)==75461, QString("run 75 · 1: shot %1").arg(value(shotC)));
    check(nw->physList.size()==2, QString("the images of the run before are closed: %1 images open").arg(nw->physList.size()));
    done();
}
