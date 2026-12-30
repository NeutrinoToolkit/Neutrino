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
#include "Integral_inversion.h"
#include "neutrino.h"

Integral_inversion::Integral_inversion(neutrino *nparent)
: nGenericPan(nparent),
  invertedPhys(nullptr)
{

    setupUi(this);

    axis =  new nLine(this,1);
	axis->forceMonotone = true;
	axis->setPoints(QPolygonF()<<QPointF(10, 10)<<QPointF(50, 50));

	connect(axis, &nLine::sceneChanged, this, &Integral_inversion::sceneChanged);

	QDoubleValidator *dVal = new QDoubleValidator(this);
	dVal->setNotation(QDoubleValidator::ScientificNotation);
    molarRefr_le->setValidator(dVal);
    molarRefr_le->setText(QLocale().toString(5.23e-7));

    connect(actionLine, &QAction::triggered, axis, &nLine::togglePadella);
    connect(actionFlipline, &QAction::triggered, axis, &nLine::switchOrdering);
    connect(actionBezier, &QAction::triggered, axis, qOverload<>(&nLine::toggleBezier));
    connect(refphase_checkb, &QCheckBox::toggled, this, [this](bool on) { refphase_checkbChanged(on ? Qt::Checked : Qt::Unchecked); });

    connect(doInversionB, &QPushButton::clicked, this, &Integral_inversion::doInversion);

    connect(nparent, &neutrino::physDel, this, &Integral_inversion::physDel);

    // the Plot tab
    cutPlot->addGraph(cutPlot->xAxis, cutPlot->yAxis);
    cutPlot->graph(0)->setName(tr("Input"));
    cutPlot->graph(0)->setPen(QPen(cutPlot->yAxis->labelColor()));
    cutPlot->addGraph(cutPlot->xAxis, cutPlot->yAxis2);
    cutPlot->graph(1)->setName(tr("Inverted"));
    cutPlot->graph(1)->setPen(QPen(cutPlot->yAxis2->labelColor()));
    cutPlot->yAxis->setLabel(tr("Input"));
    cutPlot->yAxis2->setLabel(tr("Inverted"));
    connect(cutPosition, &QSpinBox::valueChanged, this, &Integral_inversion::updateCut);
    connect(nparent->my_view, &nView::mouseposition, this, &Integral_inversion::mouseCut);

    invAlgo_cb->addItem("Abel", QVariant::fromValue(10));
    invAlgo_cb->addItem("Abel-HF", QVariant::fromValue(20));
//	invAlgo_cb->addItem("Abel-derived (experimental!)", QVariant::fromValue(30));
    
    refphase_checkbChanged(refphase_checkb->checkState());
    show();
}

void Integral_inversion::physDel(nPhysD* buf) {
    if (buf==invertedPhys) {
        invertedPhys=nullptr;
    }
}


void Integral_inversion::refphase_checkbChanged(int val) {
    refphase_cb->setEnabled(val==2);
}

void
Integral_inversion::sceneChanged()
{
    if (sender()==axis && autoUpdate->isChecked()) {
		doInversion();
	}
}

void Integral_inversion::doInversion() {
    if (running) { // once more at the end, with the last axis
        pending=true;
        return;
    }
    running=true;
    do {
        pending=false;
        invert();
    } while (pending && nThread.n_iter!=-1);
    pending=false;
    running=false;
}

void Integral_inversion::invert() {
	saveDefaults();
    nPhysD *my_phys=getPhysFromCombo(image);
    if (my_phys) {
		//axis->rearrange_monotone();
		bool isHorizontal = axis->getHMonotone();

		QPolygonF axis_poly;
		QPolygon axis_clean;
        std::vector<vec2i> inv_axis;

		int npoints=2.0*((axis->ref.last()->pos()-axis->ref.first()->pos()).manhattanLength());
		// line points are relative to the image origin: pixels of my_phys = points + its origin
		axis_poly = axis->poly(npoints).translated(my_phys->get_origin().x(),my_phys->get_origin().y());
		if (axis_poly.size()<2) {
			statusBar()->showMessage("Axis is too short");
			return;
		}
		
		//!fixme we should cut the line when it goes outside and not move the point
        // clamp as signed: points left of/above the image must go to 0, not wrap to the other side
        int xpos=std::max<int>(0,std::min<int>(axis_poly.first().x(),my_phys->getW()-1));
        int ypos=std::max<int>(0,std::min<int>(axis_poly.first().y(),my_phys->getH()-1));
		axis_clean << QPoint(xpos,ypos);

		for (int i=1; i<axis_poly.size(); i++) {
            int xpos=std::max<int>(0,std::min<int>(axis_poly.at(i).x(),my_phys->getW()-1));
            int ypos=std::max<int>(0,std::min<int>(axis_poly.at(i).y(),my_phys->getH()-1));
			if (isHorizontal) {
				if (xpos != axis_clean.last().x()) axis_clean << QPoint(xpos,ypos);
			} else {
				if (ypos != axis_clean.last().y()) axis_clean << QPoint(xpos,ypos);
			}
		}

		inv_axis.resize(axis_clean.size());
		for (int ii = 0; ii<axis_clean.size(); ii++) {
            inv_axis[ii] = vec2i(axis_clean.at(ii).x(),axis_clean.at(ii).y());
		}

		// launch inversion
        physD iimage(static_cast<physD*>(my_phys)->copy());
        // deep copy and perform operations
        if (refphase_checkb->isChecked()) {
            physD *ref=static_cast<physD*>(getPhysFromCombo(refphase_cb));
            if (ref && iimage.getW() == ref->getW() && iimage.getH() == ref->getH()) {
                iimage = iimage - (*ref);
            } else {
                statusBar()->showMessage("Problem in removing reference");
            }
        }
        // iimage.setFromName(iimage.getName()); (the long name is not a file: the copy keeps the file of the source)
        // iimage.setName("inverted"); (the history of the result is set at the end)

        if (blurRadius_sb->value()>0) {	// blur (0: off)
            physMath::phys_fast_gaussian_blur(iimage, blurRadius_sb->value());
        }

        if (multiplyFactor->value()!=1) {	// multiply
            physMath::phys_multiply(iimage, multiplyFactor->value());
        }


		enum phys_direction inv_axis_dir = (isHorizontal) ? PHYS_X : PHYS_Y;
		
		//inv_image = phys_invert_abel(*iimage, inv_axis, inv_axis_dir, ABEL, ABEL_NONE);
		// launching thread

		my_abel_params.iaxis = inv_axis;
		my_abel_params.idir = inv_axis_dir;
		//my_abel_params.ialgo = ABEL;


		// questo sara' da risolvere ma se bestemmio ancora un po' poi non eleggono piu' il papa
		// (workaround)

        int cb_idx = invAlgo_cb->currentIndex();
        my_abel_params.ialgo = (enum physWave::inversion_algo) invAlgo_cb->itemData(cb_idx).value<int>();

        my_abel_params.iphysics = physWave::ABEL_NONE;
        my_abel_params.symmetric = symmetric_checkb->isChecked();

		DEBUG(10,"algo value is: "<<my_abel_params.ialgo);

        my_abel_params.iimage= &iimage;
        my_abel_params.oimage.reset(); // never show the result of a previous run

        runThread(&my_abel_params, phys_invert_abel_transl, "Abel inversion..." , inv_axis.size());

		

		DEBUG(5,"about to launch thread");

			// apply physics

        if (nThread.n_iter==-1) {
            statusBar()->showMessage("Inversion stopped");
        } else if (my_abel_params.oimage) {
            nPhysD inv_image(my_abel_params.oimage->copy());
        cutInput=iimage; // what was inverted, for the Plot tab
        cutAxis=inv_axis;
        cutHorizontal=isHorizontal;

            if (phaseFringes_checkb->isChecked() && (physTabs->currentIndex()==1 || physTabs->currentIndex()==2)) {
                physMath::phys_multiply(inv_image, 2*M_PI); // fringes -> radians
            }

            switch (physTabs->currentIndex()) {
            case 0:
                DEBUG("Inversions: no physics applied");
                break;
            case 1:
                physWave::phys_apply_inversion_gas(inv_image, probeLambda_sb->value()*1e-9, imgRes_sb->value()*1e-6, locale().toDouble(molarRefr_le->text()));
                break;
            case 2:
                DEBUG("Inversions: applying plasma physics");
                physWave::phys_apply_inversion_plasma(inv_image, probeLambda_sb->value()*1e-9, imgRes_sb->value()*1e-6);
                break;
            case 3: {
                DEBUG("Inversions: applying proton  physics");
                physWave::phys_apply_inversion_protons(inv_image, energy->value()*1e6, imgRes_sb->value()*1e-6, distance->value()*1e-2, magnificaton->value());
                break;
            }
            default:
                break;
            }

            bool ok1,ok2;
            double mini=locale().toDouble(minCut->text(),&ok1);
            double maxi=locale().toDouble(maxCut->text(),&ok2);
            if (ok1 || ok2) {
                physMath::cutoff(inv_image,
                            ok1?mini:inv_image.get_min(),
                            ok2?maxi:inv_image.get_max());
            }
            
            // how it was made (after the physics and the cutoff: the operations write their own history)
            std::vector<phys_history_input> inputs={*my_phys};
            nPhysD *refPhase=refphase_checkb->isChecked() ? getPhysFromCombo(refphase_cb) : nullptr;
            if (refPhase) inputs.emplace_back(*refPhase);
            inv_image.setFinalHistory("inversion", inputs,
                {{"algorithm",invAlgo_cb->currentText().toStdString()}, {"physics",physTabs->tabText(physTabs->currentIndex()).toStdString()},
                 {"symmetric",symmetric_checkb->isChecked() ? "true" : "false"}, {"blur",blurRadius_sb->value()},
                 {"multiply",multiplyFactor->value()}, {"horizontal",isHorizontal ? "true" : "false"},
                 {"min",minCut->text().toStdString()}, {"max",maxCut->text().toStdString()}});
            inv_image.setShortName(invAlgo_cb->currentText().toUtf8().constData());
            cutOutput=inv_image;
            updateCut();
            nPhysD *invert = new nPhysD(inv_image);
            // never replace one of the inputs (the previous result chosen as image or reference)
            if (invertedPhys==my_phys || (refphase_checkb->isChecked() && invertedPhys==getPhysFromCombo(refphase_cb))) invertedPhys=nullptr;
            if (erasePrevious->isChecked()) {
                invertedPhys=replacePhys(invert,invertedPhys);
			} else {
                invertedPhys=invert;
                addPhys(invert);
			}
        } else {
            statusBar()->showMessage("Problem in inversion");
        }
		
	}
}

void phys_invert_abel_transl(void *params, phys_progress& iter) {
    ((physWave::abel_params *)params)->iter_ptr = &iter;
    phys_invert_abel(*((physWave::abel_params *)params));
}



// ------------------------------------------------------------ Plot tab

// the cut follows the mouse on the image (its coordinate along the axis); the marker of the plot shows the mouse
void Integral_inversion::mouseCut(QPointF p) {
    if (cutAxis.empty() || !followMouse->isChecked()) return;
    const int along=int(std::floor(cutHorizontal ? p.x() : p.y()));
    const int first=cutHorizontal ? cutAxis.front().x() : cutAxis.front().y();
    const int last=cutHorizontal ? cutAxis.back().x() : cutAxis.back().y();
    if (along<std::min(first,last) || along>std::max(first,last)) return; // outside the axis: the cut stays
    cutPosition->setValue(along); // updateCut if it changed
    // the mouse on the plot: its distance from the axis, as on the x axis of the plot
    size_t k=0;
    for (size_t i=1; i<cutAxis.size(); i++) {
        const int a=cutHorizontal ? cutAxis[i].x() : cutAxis[i].y();
        const int b=cutHorizontal ? cutAxis[k].x() : cutAxis[k].y();
        if (std::abs(a-along)<std::abs(b-along)) k=i;
    }
    const double r=cutHorizontal ? (std::floor(p.y())-cutAxis[k].y())*cutInput.get_scale().y()
                                 : (std::floor(p.x())-cutAxis[k].x())*cutInput.get_scale().x();
    cutPlot->setMousePosition(r);
}

void Integral_inversion::updateCut() {
    if (cutAxis.empty() || cutInput.getSurf()==0 || cutOutput.getW()!=cutInput.getW() || cutOutput.getH()!=cutInput.getH()) {
        cutPlot->graph(0)->data()->clear();
        cutPlot->graph(1)->data()->clear();
        cutPlot->replot();
        return;
    }
    // the axis point nearest to the cut (the points of the axis are one per pixel along it)
    const int along=cutPosition->value();
    size_t k=0;
    for (size_t i=1; i<cutAxis.size(); i++) {
        const int a=cutHorizontal ? cutAxis[i].x() : cutAxis[i].y();
        const int b=cutHorizontal ? cutAxis[k].x() : cutAxis[k].y();
        if (std::abs(a-along)<std::abs(b-along)) k=i;
    }
    const vec2i centre=cutAxis[k];
    // horizontal axis: the column through the axis point, r along y (and the other way for a vertical axis)
    const int n=cutHorizontal ? cutInput.getH() : cutInput.getW();
    const double scale=cutHorizontal ? cutInput.get_scale().y() : cutInput.get_scale().x();
    QVector<double> r(n), in(n), out(n);
    for (int i=0; i<n; i++) {
        const int x=cutHorizontal ? centre.x() : i;
        const int y=cutHorizontal ? i : centre.y();
        r[i]=(i-(cutHorizontal ? centre.y() : centre.x()))*scale;
        in[i]=cutInput.point(x,y);
        out[i]=cutOutput.point(x,y);
    }
    cutPlot->graph(0)->setData(r, in, true);
    cutPlot->graph(1)->setData(r, out, true);
    const std::string units=cutOutput.prop.have("unitsCB") ? cutOutput.prop["unitsCB"].get_str() : std::string();
    cutPlot->yAxis2->setLabel(physTabs->tabText(physTabs->currentIndex())+(units.empty() ? QString() : " ["+QString::fromStdString(units)+"]"));
    cutPlot->xAxis->setLabel(tr("distance from the axis")+QString(" (")+(cutHorizontal ? "x = " : "y = ")+QString::number(cutHorizontal ? centre.x() : centre.y())+")");
    cutPlot->rescaleAxes();
    cutPlot->replot();
}
