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
// Integral inversion: the result is shown (not the σ image), with and without erase previous
#include <QApplication>
#include <QCheckBox>
#include <QDoubleSpinBox>
#include <QGroupBox>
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
    nPhysD *img=new nPhysD(100,61,0.0,"cyl");
    for (int y=0;y<61;y++) for (int x=0;x<100;x++) { double d=y-30; img->set(x,y, std::abs(d)<20 ? 2*std::sqrt(400-d*d) : 0); }
    img->TscanBrightness();
    w->addShowPhys(img);
    w->setProperty("panWithoutSavedValues", true);
    auto *pan=new Integral_inversion(w);
    pan->axis->setPoints(QPolygonF()<<QPointF(0,30)<<QPointF(99,30));
    pan->findChild<QGroupBox*>("uncertaintyBox")->setChecked(true);
    pan->findChild<QDoubleSpinBox*>("sigmaInput")->setValue(0.1);
    for (bool erase : {true, false}) {
        pan->findChild<QCheckBox*>("erasePrevious")->setChecked(erase);
        for (int run=1; run<=2; run++) {
            pan->doInversion();
            check(pan->sigmaPhys && w->currentBuffer==pan->invertedPhys, QString("erase %1, run %2: the inversion is shown (current: %3)").arg(erase).arg(run).arg(QString::fromStdString(w->currentBuffer->getShortName())));
        }
    }
    // σ shown by the user, then a new inversion with erase previous: the inversion is shown
    pan->findChild<QCheckBox*>("erasePrevious")->setChecked(true);
    w->showPhys(pan->sigmaPhys);
    pan->doInversion();
    check(w->currentBuffer==pan->invertedPhys, "σ on screen before: the inversion is shown after");
    done();
}
