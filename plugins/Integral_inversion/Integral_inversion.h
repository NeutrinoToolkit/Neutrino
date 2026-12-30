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

#include <sstream>
#include <vector>

#include "nGenericPan.h"
#include "ui_Integral_inversion.h"

#ifndef INTEGRAL_INVERSION_H_
#define INTEGRAL_INVERSION_H_
#include "nPhysWave.h"

class neutrino;
class nLine;


void phys_invert_abel_transl(void *params, phys_progress&);

class Integral_inversion : public nGenericPan, private Ui::Integral_inversion {
    Q_OBJECT

public:
    Q_INVOKABLE Integral_inversion(neutrino *);

    QPointer<nLine> axis;
    nPhysD *invertedPhys;
    nPhysD *sigmaPhys=nullptr;      // the uncertainty of the result (Uncertainty)
private:
    physWave::abel_params my_abel_params;
    // an inversion is running (runThread handles the events: the axis moves meanwhile) / another one is wanted
    bool running=false, pending=false;
    void invert();

    // the Plot tab: a cut perpendicular to the axis of the last inversion, through the input as inverted (after
    // reference, blur and multiplication) and through the result (after the physics and the cutoff)
    physD cutInput, cutOutput;
    // the uncertainty in the units of the result: total, its parts, and half the difference of the two sides
    physD cutSigma, cutSigmaNoise, cutSigmaAxis, cutAsym;
    std::vector<vec2i> cutAxis;     // the axis points of the last inversion
    bool cutHorizontal=true;        // horizontal axis: vertical cuts (columns)

    bool calibrationReady=false; // the images are calibrated only after the constructor (opening the tool changes nothing)

public slots:
    // "Calibrate the image": the scale [µm/px] as the axes of the image (and of the reference), at each change
    void calibrateImages();

    void physDel(nPhysD*);
    void sceneChanged();
    void refphase_checkbChanged(int);
    void doInversion();
    void updateCut();
    void mouseCut(QPointF);

};

NEUTRINO_PLUGIN(Integral_inversion,Analysis);


#endif
