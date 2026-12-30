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
// Visar: the images take the scales and origin of the sweep, magnification and centre (linear and non-linear sweeps)
#include <QApplication>
#include <QCheckBox>
#include <QSpinBox>
#include <QDoubleSpinBox>
#include <QComboBox>
#include <QLineEdit>
#include <QToolButton>
#include "neutrino.h"
#include "Visar.h"
#include "nTest.h"
using namespace nTest;
template<class T> T* w(QObject *p, QString n) { T *x=p->findChild<T*>(n+"-VISAR1"); if (!x) x=p->findChild<T*>(n); if(!x) fprintf(stderr,"missing %s\n", n.toUtf8().constData()); return x; }
int main(int argc, char **argv) {
    setup();
    QApplication app(argc, argv);
    neutrino *nw=new neutrino();
    nPhysD *ref=new nPhysD(200,100,1.0,"ref"), *shot=new nPhysD(200,100,2.0,"shot");
    ref->TscanBrightness(); shot->TscanBrightness();
    nw->addShowPhys(ref); nw->addShowPhys(shot);
    nw->setProperty("panWithoutSavedValues", true);
    auto *v=new Visar(nw);
    check(ref->get_scale().x()==1 && ref->get_origin().x()==0 && shot->get_scale().y()==1, "opening Visar changes nothing");
    auto *refC=w<QComboBox>(v,"refImage"), *shotC=w<QComboBox>(v,"shotImage");
    refC->setCurrentIndex(refC->findText(QString::fromStdString(ref->getName()), Qt::MatchContains));
    shotC->setCurrentIndex(shotC->findText(QString::fromStdString(shot->getName()), Qt::MatchContains));
    fprintf(stderr,"     combos: %s / %s\n", refC->currentText().toUtf8().constData(), shotC->currentText().toUtf8().constData());
    w<QDoubleSpinBox>(v,"angle")->setValue(0); // fringes vertical: time along y
    auto *sweep=w<QLineEdit>(v,"physScale");
    sweep->setText("0.5"); emit sweep->editingFinished();
    w<QDoubleSpinBox>(v,"magnification")->setValue(3);
    auto *doWave=w<QToolButton>(v,"doWaveButton");
    doWave->setProperty("needWave", false);
    w<QSpinBox>(v,"physOriginSpace")->setValue(50);
    auto pr=[&](nPhysD *p){ return QString("scale %1 %2 origin %3 %4").arg(p->get_scale().x()).arg(p->get_scale().y()).arg(p->get_origin().x()).arg(p->get_origin().y()); };
    fprintf(stderr,"     ref: %s, shot: %s\n", pr(ref).toUtf8().constData(), pr(shot).toUtf8().constData());
    const bool timeY = ref->get_scale().y()==0.5;
    check((timeY && ref->get_scale().x()==3 && ref->get_origin().x()==50) || (!timeY && ref->get_scale().x()==0.5 && ref->get_scale().y()==3 && ref->get_origin().y()==50), "a value changed: the images calibrated (sweep 0.5, magnification 3, center 50)");
    check(pr(ref)==pr(shot), "reference and shot alike");
    check(!doWave->property("needWave").toBool(), "the calibration doesn't ask for a new wave");
    w<QDoubleSpinBox>(v,"physOrigin")->setValue(20); // time zero
    double t20 = timeY ? ref->to_world(PHYS_Y,20) : ref->to_world(PHYS_X,20);
    check(std::abs(t20)<1e-12, "time zero at pixel 20: T(20)="+QString::number(t20));
    w<QDoubleSpinBox>(v,"offsetTime")->setValue(5);
    t20 = timeY ? ref->to_world(PHYS_Y,20) : ref->to_world(PHYS_X,20);
    check(std::abs(t20-5)<1e-12, "offset 5: T(20)="+QString::number(t20));
    sweep->setText("0.5 0.01"); emit sweep->editingFinished();
    check(ref->has_scale_poly(timeY?PHYS_Y:PHYS_X), "non-linear sweep: non-linear axis");
    {
        const int tz=20; const double off=5; auto T=[](double p){ return 0.5*p+0.005*p*p; }; // Hamamatsu: A2/2
        const double o_t = timeY ? ref->get_origin().y() : ref->get_origin().x();
        check(o_t==tz, "non-linear sweep: origin at the time zero ("+QString::number(o_t)+")");
        double maxerr=0; for (int p=0;p<100;p++) maxerr=std::max(maxerr, std::abs((timeY?ref->to_world(PHYS_Y,p):ref->to_world(PHYS_X,p)) - (T(p)-T(tz)+off)));
        check(maxerr<1e-9, "time = T(p) - T(zero) + offset everywhere (max error "+QString::number(maxerr)+")");
        // the same values from another history: the same axes
        const QString a=pr(ref); const auto pa=ref->get_scale_poly(timeY?PHYS_Y:PHYS_X);
        ref->set_origin(519, 77); ref->set_scale_poly(timeY?PHYS_Y:PHYS_X, {}); ref->set_scale(2,2);
        w<QSpinBox>(v,"physOriginSpace")->setValue(51); w<QSpinBox>(v,"physOriginSpace")->setValue(50);
        check(pr(ref)==a && ref->get_scale_poly(timeY?PHYS_Y:PHYS_X)==pa, "another history, the same values: the same axes ("+pr(ref)+")");
    }
    w<QCheckBox>(v,"calibrateImages")->setChecked(false);
    const QString before=pr(ref);
    w<QDoubleSpinBox>(v,"magnification")->setValue(7);
    check(pr(ref)==before, "unchecked: the images keep their axes");
    w<QCheckBox>(v,"calibrateImages")->setChecked(true);
    check(ref->get_scale().x()==7 || ref->get_scale().y()==7, "checked again: calibrated at once");
    done();
}
