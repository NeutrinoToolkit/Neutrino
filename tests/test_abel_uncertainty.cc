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
// Integral inversion: the σ image (noise and axis parts) and its plot
#include <QApplication>
#include <QCheckBox>
#include <QSpinBox>
#include <QDoubleSpinBox>
#include <QComboBox>
#include <QGroupBox>
#include <QTabWidget>
#include <cmath>
#include <random>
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
    std::mt19937 gen(3); std::normal_distribution<double> nd(0,1);
    const int W=2000, H=121, R=40, yc=60; const double sig=0.3;
    nPhysD *img=new nPhysD(W,H,0.0,"cyl");
    for (int y=0;y<H;y++) for (int x=0;x<W;x++) { double d=y-yc; img->set(x,y, (std::abs(d)<R ? 2*std::sqrt(R*R-d*d) : 0) + sig*nd(gen)); }
    img->TscanBrightness();
    w->addShowPhys(img);
    w->setProperty("panWithoutSavedValues", true);
    auto *pan=new Integral_inversion(w);
    pan->axis->setPoints(QPolygonF()<<QPointF(0,yc)<<QPointF(W-1,yc));
    auto box=pan->findChild<QGroupBox*>("uncertaintyBox");
    box->setChecked(true);
    pan->findChild<QDoubleSpinBox*>("sigmaInput")->setValue(sig);
    pan->findChild<QCheckBox*>("axisShift")->setChecked(true);
    pan->doInversion();
    check(pan->invertedPhys && pan->sigmaPhys, "result and σ image");
    if (!pan->sigmaPhys) done();
    nPhysD *res=pan->invertedPhys, *s=pan->sigmaPhys;
    // the noise part: std of the result over the columns vs the σ noise (graph 4 of the plot at the cut)
    auto *plot=pan->findChild<nCustomPlotMouseX2Y*>("cutPlot");
    pan->findChild<QSpinBox*>("cutPosition")->setValue(W/2);
    auto gN=plot->graph(4)->data(), gA=plot->graph(5)->data(), gS=plot->graph(6)->data(), gUp=plot->graph(2)->data(), g1=plot->graph(1)->data();
    double worst=1; QString where;
    for (int y : {yc-30, yc-10, yc-2, yc, yc+3, yc+15, yc+35}) {
        double m=0, m2=0; for (int x=100;x<W-100;x++) { double v=res->point(x,y); m+=v; m2+=v*v; }
        int n=W-200; double sd=std::sqrt(m2/n-(m/n)*(m/n));
        double pred=gN->at(y)->value;
        double r=sd/pred; if (std::abs(r-1)>std::abs(worst-1)) { worst=r; where=QString("y-yc=%1 sd=%2 pred=%3").arg(y-yc).arg(sd).arg(pred); }
    }
    check(std::abs(worst-1)<0.08, "σ noise vs scatter of the result, worst ratio "+QString::number(worst)+" ("+where+")");
    // total = hypot(noise, axis); band = result ± total
    double dev=0; for (int y=5;y<H-5;y++) { double t=std::hypot(gN->at(y)->value, gA->at(y)->value); dev=std::max(dev, std::abs(t-s->point(W/2,y))); dev=std::max(dev, std::abs(gUp->at(y)->value-(g1->at(y)->value+t))); }
    check(dev<1e-9, "σ image = hypot(noise, axis), band = result ± σ");
    for (int y=yc+R-4; y<=yc+R+3; y++) fprintf(stderr,"     y-yc=%d res=%g noise=%g axis=%g\n", y-yc, g1->at(y)->value, gN->at(y)->value, gA->at(y)->value);
    // the axis error is large at the edge of the cylinder (steep) and small inside
    double in=0, out=0; int ni=0, no=0;
    for (int y=0;y<H;y++) { int d=std::abs(y-yc); if (d<R-2) { in+=gA->at(y)->value; ni++; } else if (d>R+2) { out+=gA->at(y)->value; no++; } }
    check(in/ni > 5*out/no, "axis error inside the object, ~0 outside: "+QString::number(in/ni)+" vs "+QString::number(out/no));
    // asymmetry ~ noise of the difference of the sides (the object is symmetric)
    check(gS->size()==H && std::isfinite(gS->at(yc+10)->value), "asymmetry curve");
    // σ from the border
    const double manualNoise=gN->at(yc+10)->value;
    pan->findChild<QComboBox*>("sigmaSource")->setCurrentIndex(1);
    pan->doInversion();
    double s2=pan->sigmaPhys ? pan->sigmaPhys->point(W/2,yc+10) : 0;
    double sNoise=pan->findChild<nCustomPlotMouseX2Y*>("cutPlot")->graph(4)->data()->at(yc+10)->value;
    check(std::abs(sNoise/manualNoise-1)<0.1 && sNoise!=manualNoise, "σ from the border close to the manual one: "+QString::number(sNoise)+" vs "+QString::number(manualNoise)+"; status: "+pan->statusBar()->currentMessage());
    (void)s2;
    // plasma physics: σ scales like the result
    pan->findChild<QComboBox*>("sigmaSource")->setCurrentIndex(0);
    pan->doInversion();
    const double res0=pan->invertedPhys->point(W/2,yc+10), sig0=plot->graph(4)->data()->at(yc+10)->value;
    pan->findChild<QDoubleSpinBox*>("imgRes_sb")->setValue(1.0);
    pan->findChild<QDoubleSpinBox*>("probeLambda_sb")->setValue(1000);
    pan->findChild<QTabWidget*>("physTabs")->setCurrentIndex(2);
    pan->doInversion();
    double ratioRes=pan->invertedPhys->point(W/2,yc+10)/res0;
    double ratioSig=plot->graph(4)->data()->at(yc+10)->value/sig0;
    check(std::abs(std::abs(ratioRes)/ratioSig-1)<1e-6 || std::abs(ratioSig/std::abs(ratioRes)-1)<1e-6, "plasma: σ scales with the result ("+QString::number(ratioSig)+")");
    // off: no σ image made, plot band empty
    box->setChecked(false);
    pan->doInversion();
    check(plot->graph(2)->data()->size()==0, "uncertainty off: no band");
    done();
}
