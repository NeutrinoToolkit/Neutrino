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
// Integral inversion: the image takes the resolution and the units, and the result keeps them
#include <QApplication>
#include <QCheckBox>
#include <QDoubleSpinBox>
#include <QComboBox>
#include <cmath>
#include "neutrino.h"
#include "Integral_inversion.h"
#include "nLine.h"
#include "nTest.h"
using namespace nTest;
int main(int argc, char **argv) {
    setup();
    QApplication app(argc, argv);
    neutrino *w=new neutrino();
    nPhysD *a=new nPhysD(100,61,0.0,"a"), *b=new nPhysD(100,61,0.0,"b");
    for (int y=0;y<61;y++) for (int x=0;x<100;x++) { double d=y-30; a->set(x,y, std::abs(d)<20 ? 2*std::sqrt(400-d*d) : 0); }
    a->TscanBrightness(); b->TscanBrightness();
    w->addShowPhys(b); w->addShowPhys(a);
    w->setProperty("panWithoutSavedValues", true);
    auto *pan=new Integral_inversion(w);
    auto pr=[](nPhysD *p){ return QString("%1 %2 %3 %4").arg(p->get_scale().x()).arg(p->get_scale().y()).arg(QString::fromStdString(p->prop["unitsX"].get_str())).arg(QString::fromStdString(p->prop["unitsY"].get_str())); };
    check(a->get_scale().x()==1 && b->get_scale().x()==1 && pr(a)=="1 1  ", "opening the tool changes nothing: "+pr(a));
    pan->findChild<QDoubleSpinBox*>("imgRes_sb")->setValue(2.5);
    nPhysD *in=pan->getPhysFromCombo(pan->findChild<QComboBox*>("image"));
    check(in && pr(in)=="2.5 2.5 µm µm", "scale changed: the image in µm: "+(in?pr(in):"none"));
    nPhysD *other = in==a ? b : a;
    check(pr(other)=="1 1  ", "the other image unchanged");
    auto *combo=pan->findChild<QComboBox*>("image");
    combo->setCurrentIndex(combo->findText(QString::fromStdString(other->getName()), Qt::MatchContains));
    check(pr(other)=="2.5 2.5 µm µm", "another image chosen: calibrated too");
    pan->findChild<QCheckBox*>("calibrateImage")->setChecked(false);
    pan->findChild<QDoubleSpinBox*>("imgRes_sb")->setValue(4);
    check(pr(other)=="2.5 2.5 µm µm", "unchecked: unchanged");
    pan->findChild<QCheckBox*>("calibrateImage")->setChecked(true);
    check(pr(other)=="4 4 µm µm", "checked again: at once");
    // the result keeps the calibration
    combo->setCurrentIndex(combo->findText(QString::fromStdString(a->getName()), Qt::MatchContains));
    pan->axis->setPoints(QPolygonF()<<QPointF(0,30)<<QPointF(99,30));
    pan->doInversion();
    check(pan->invertedPhys && pr(pan->invertedPhys)=="4 4 µm µm", "the result in µm: "+(pan->invertedPhys?pr(pan->invertedPhys):"none"));
    done();
}
