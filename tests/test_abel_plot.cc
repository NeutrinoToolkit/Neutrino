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
// Integral inversion: the plot of a cut of the input and of the result
#include <QApplication>
#include <QCheckBox>
#include <QSpinBox>
#include <cmath>
#include "neutrino.h"
#include "Integral_inversion.h"
#include "nLine.h"
#include "nCustomPlots.h"
#include "nTest.h"
using namespace nTest;


int main(int argc, char **argv) {
    setup();
    QApplication app(argc, argv);
    neutrino *w=new neutrino();
    const int W=200, H=121, R=40, yc=60;
    nPhysD *img=new nPhysD(W,H,0.0,"cyl");
    for (int y=0;y<H;y++) for (int x=0;x<W;x++) { double d=y-yc; img->set(x,y, std::abs(d)<R ? 2*std::sqrt(R*R-d*d) : 0); }
    img->set_scale(0.5,0.5);
    img->TscanBrightness();
    w->addShowPhys(img);
    w->setProperty("panWithoutSavedValues", true);
    auto *pan=new Integral_inversion(w);
    pan->axis->setPoints(QPolygonF()<<QPointF(20,yc)<<QPointF(180,yc));
    auto *plot=pan->findChild<nCustomPlotMouseX2Y*>("cutPlot");
    auto *pos=pan->findChild<QSpinBox*>("cutPosition");
    check(plot && pos, "plot tab widgets");
    pan->doInversion();
    check(pan->invertedPhys!=nullptr, "inverted");
    pos->setValue(100);
    auto g0=plot->graph(0)->data(), g1=plot->graph(1)->data();
    check(g0->size()==H && g1->size()==H, "cut has the height of the image: "+QString::number(g0->size()));
    // r=0 at the axis, scale 0.5: r from -30 to 30
    check(std::abs(g0->at(0)->key+yc*0.5)<1e-9 && std::abs(g0->at(H-1)->key-(H-1-yc)*0.5)<1e-9, "r in image units, 0 on the axis");
    check(std::abs(g0->at(yc)->value-2*R)<1e-9, "input on the axis: 2R: "+QString::number(g0->at(yc)->value));
    double inside=0; int n=0; for (int i=yc-R/2;i<=yc+R/2;i++) { inside+=g1->at(i)->value; n++; }
    inside/=n;
    double outside=std::abs(g1->at(5)->value);
    check(std::abs(inside-1)<0.05, "inverted inside the cylinder ≈ 1 (per pixel): "+QString::number(inside));
    check(outside<0.02, "inverted outside ≈ 0: "+QString::number(outside));
    // mouse
    pan->mouseCut(QPointF(150.3, 70.2));
    check(pos->value()==150, "cut follows the mouse: "+QString::number(pos->value()));
    pan->mouseCut(QPointF(195, 70));
    check(pos->value()==150, "mouse beyond the axis: cut stays");
    pan->findChild<QCheckBox*>("followMouse")->setChecked(false);
    pan->mouseCut(QPointF(60, 70));
    check(pos->value()==150, "follow off: cut stays");
    fprintf(stderr,"x label: %s / y2 label: %s\n", plot->xAxis->label().toUtf8().constData(), plot->yAxis2->label().toUtf8().constData());
    done();
}
