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
    // the uncertainty: the band result ± σ (graphs 2 and 3, filled between them), its parts and the asymmetry
    QColor bandColor=cutPlot->yAxis2->labelColor();
    bandColor.setAlpha(50);
    for (int k=0; k<2; k++) {
        cutPlot->addGraph(cutPlot->xAxis, cutPlot->yAxis2);
        cutPlot->graph(2+k)->setPen(QPen(bandColor));
        cutPlot->graph(2+k)->setName(k==0 ? tr("Inverted + σ") : tr("Inverted - σ"));
    }
    cutPlot->graph(2)->setBrush(QBrush(bandColor));
    cutPlot->graph(2)->setChannelFillGraph(cutPlot->graph(3));
    const std::array<std::pair<QString,Qt::PenStyle>,3> parts={{{tr("σ noise"),Qt::DashLine}, {tr("σ axis ±1 px"),Qt::DashDotLine}, {tr("|left - right|/2"),Qt::DotLine}}};
    for (size_t k=0; k<parts.size(); k++) {
        cutPlot->addGraph(cutPlot->xAxis, cutPlot->yAxis2);
        QPen pen(k==2 ? QColor(Qt::darkGreen) : cutPlot->yAxis2->labelColor());
        pen.setStyle(parts[k].second);
        cutPlot->graph(4+k)->setPen(pen);
        cutPlot->graph(4+k)->setName(parts[k].first);
    }
    cutPlot->yAxis->setLabel(tr("Input"));
    cutPlot->yAxis2->setLabel(tr("Inverted"));
    connect(cutPosition, &QSpinBox::valueChanged, this, &Integral_inversion::updateCut);
    connect(nparent->my_view, &nView::mouseposition, this, &Integral_inversion::mouseCut);

    invAlgo_cb->addItem("Abel", QVariant::fromValue(10));
    invAlgo_cb->addItem("Abel-HF", QVariant::fromValue(20));
//	invAlgo_cb->addItem("Abel-derived (experimental!)", QVariant::fromValue(30));
    
    refphase_checkbChanged(refphase_checkb->checkState());

    // the images follow the scale (after show(): the saved values, then opening the tool changes nothing)
    connect(calibrateImage, &QCheckBox::toggled, this, &Integral_inversion::calibrateImages);
    connect(imgRes_sb, &QDoubleSpinBox::valueChanged, this, &Integral_inversion::calibrateImages);
    connect(image, &QComboBox::currentIndexChanged, this, &Integral_inversion::calibrateImages);
    connect(refphase_cb, &QComboBox::currentIndexChanged, this, &Integral_inversion::calibrateImages);
    connect(refphase_checkb, &QCheckBox::toggled, this, &Integral_inversion::calibrateImages);
    show();
    calibrationReady=true;
}

void Integral_inversion::calibrateImages() {
    if (!calibrationReady || !calibrateImage->isChecked()) return;
    const double s=imgRes_sb->value();
    if (s<=0) return;
    QSet<nPhysD*> imgs{getPhysFromCombo(image)};
    if (refphase_checkb->isChecked()) imgs << getPhysFromCombo(refphase_cb);
    QStringList done;
    for (nPhysD *img : imgs) {
        if (!img) continue;
        const bool same = img->get_scale().x()==s && img->get_scale().y()==s && !img->has_scale_poly(PHYS_X) && !img->has_scale_poly(PHYS_Y)
                && img->prop["unitsX"].get_str()=="µm" && img->prop["unitsY"].get_str()=="µm";
        if (same) continue; // nothing to tell the others
        img->set_scale_poly(PHYS_X, {});
        img->set_scale_poly(PHYS_Y, {});
        img->set_scale(s, s);
        img->prop["unitsX"]="µm";
        img->prop["unitsY"]="µm";
        nparent->emitPhysChanged(img);
        done << QString::fromStdString(img->getShortName());
    }
    if (done.size()) {
        nparent->emitBufferChanged(nparent->getCurrentBuffer()); // the rulers
        statusBar()->showMessage(tr("Scale %1 µm/px set on %2").arg(QLocale().toString(s)).arg(done.join(", ")), 5000);
    }
}

void Integral_inversion::physDel(nPhysD* buf) {
    if (buf==invertedPhys) {
        invertedPhys=nullptr;
    }
    if (buf==sigmaPhys) {
        sigmaPhys=nullptr;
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

        // the noise of the input (after the reference, before the blur), for the uncertainty
        const bool uncertainty=uncertaintyBox->isChecked();
        double sigmaIn=sigmaInput->value();
        if (uncertainty && sigmaSource->currentIndex()==1) {
            sigmaIn=physWave::phys_abel_border_noise(iimage, inv_axis, isHorizontal ? PHYS_X : PHYS_Y);
        }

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
        my_abel_params.uncertainty=uncertainty;
        my_abel_params.noise_sigma=sigmaIn*std::abs(multiplyFactor->value()); // the multiplication is linear
        my_abel_params.noise_blur=blurRadius_sb->value();

        runThread(&my_abel_params, phys_invert_abel_transl, "Abel inversion..." , inv_axis.size());

        // the error of the axis position: the inversions with the axis moved by ±1 px across it
        std::unique_ptr<physD> sigmaRaw=std::move(my_abel_params.sigma_image), asymRaw=std::move(my_abel_params.asym_image);
        std::unique_ptr<physD> mainResult=std::move(my_abel_params.oimage);
        std::vector<std::unique_ptr<physD>> shifted;
        if (uncertainty && axisShift->isChecked() && mainResult && nThread.n_iter!=-1) {
            my_abel_params.uncertainty=false;
            for (int shift : {1, -1}) {
                std::vector<vec2i> moved=inv_axis;
                for (auto &p : moved) {
                    if (isHorizontal) p=vec2i(p.x(), std::clamp<int>(p.y()+shift, 0, my_phys->getH()-1));
                    else p=vec2i(std::clamp<int>(p.x()+shift, 0, my_phys->getW()-1), p.y());
                }
                my_abel_params.iaxis=moved;
                runThread(&my_abel_params, phys_invert_abel_transl, tr("Axis %1 px...").arg(shift>0 ? "+1" : "-1"), inv_axis.size());
                if (nThread.n_iter==-1 || !my_abel_params.oimage) break;
                shifted.push_back(std::move(my_abel_params.oimage));
            }
            my_abel_params.iaxis=inv_axis;
        }
        my_abel_params.oimage=std::move(mainResult);

		

		DEBUG(5,"about to launch thread");

			// apply physics

        if (nThread.n_iter==-1) {
            statusBar()->showMessage("Inversion stopped");
        } else if (my_abel_params.oimage) {
            nPhysD inv_image(my_abel_params.oimage->copy());
            // the units of the axes of the input (the inversion keeps its scale; the physics may set them, e.g. protons)
            for (const char *key : {"unitsX","unitsY"}) if (my_phys->prop.have(key)) inv_image.prop[key]=my_phys->prop[key];
            cutInput=iimage; // what was inverted, for the Plot tab
            cutAxis=inv_axis;
            cutHorizontal=isHorizontal;

            // fringes -> radians and the physics (gas is not linear: the uncertainties go through it as f±σ)
            auto convert=[&](physD &img) {
                if (phaseFringes_checkb->isChecked() && (physTabs->currentIndex()==1 || physTabs->currentIndex()==2)) {
                    physMath::phys_multiply(img, 2*M_PI); // fringes -> radians
                }
                switch (physTabs->currentIndex()) {
                case 1:
                    physWave::phys_apply_inversion_gas(img, probeLambda_sb->value()*1e-9, imgRes_sb->value()*1e-6, locale().toDouble(molarRefr_le->text()));
                    break;
                case 2:
                    physWave::phys_apply_inversion_plasma(img, probeLambda_sb->value()*1e-9, imgRes_sb->value()*1e-6);
                    break;
                case 3:
                    physWave::phys_apply_inversion_protons(img, energy->value()*1e6, imgRes_sb->value()*1e-6, distance->value()*1e-2, magnificaton->value());
                    break;
                default:
                    break;
                }
            };
            // |convert(f + d) - convert(f - d)| / 2: the uncertainty d of f in the units of the result
            auto convertDelta=[&](const physD &f, const physD &d) {
                physD plus(f), minus(f);
                for (size_t k=0; k<f.getSurf(); k++) { plus.set(k, f.point(k)+d.point(k)); minus.set(k, f.point(k)-d.point(k)); }
                convert(plus);
                convert(minus);
                physD out(f.getW(), f.getH(), 0.0, "sigma");
                for (size_t k=0; k<f.getSurf(); k++) out.set(k, 0.5*std::abs(plus.point(k)-minus.point(k)));
                out.set_origin(plus.get_origin());
                out.set_scale(plus.get_scale());
                out.prop=plus.prop;
                return out;
            };

            cutSigmaNoise=physD(); cutSigmaAxis=physD(); cutAsym=physD();
            physD sigmaTotal;
            if (sigmaRaw) {
                cutSigmaNoise=convertDelta(inv_image, *sigmaRaw);
                sigmaTotal=cutSigmaNoise;
                if (asymRaw) cutAsym=convertDelta(inv_image, *asymRaw);
                if (shifted.size()==2) {
                    physD plus(*shifted[0]), minus(*shifted[1]);
                    convert(plus);
                    convert(minus);
                    cutSigmaAxis=cutSigmaNoise;
                    for (size_t k=0; k<plus.getSurf(); k++) {
                        const double sa=0.5*std::abs(plus.point(k)-minus.point(k));
                        cutSigmaAxis.set(k, sa);
                        sigmaTotal.set(k, std::hypot(cutSigmaNoise.point(k), sa));
                    }
                }
            }

            convert(inv_image);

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
            cutSigma=sigmaTotal;
            nPhysD *invert = new nPhysD(inv_image);
            // never replace one of the inputs (the previous result chosen as image or reference)
            if (invertedPhys==my_phys || (refphase_checkb->isChecked() && invertedPhys==getPhysFromCombo(refphase_cb))) invertedPhys=nullptr;
            if (sigmaPhys==my_phys || (refphase_checkb->isChecked() && sigmaPhys==getPhysFromCombo(refphase_cb))) sigmaPhys=nullptr;
            if (erasePrevious->isChecked()) {
                invertedPhys=replacePhys(invert,invertedPhys);
			} else {
                invertedPhys=invert;
                addShowPhys(invert); // the new result is shown (it was only added to the list)
			}
            // the uncertainty as an image next to the result
            if (sigmaTotal.getSurf()) {
                sigmaTotal.setFinalHistory("inversion_sigma", {*invertedPhys},
                    {{"sigma_input",sigmaIn}, {"source",sigmaSource->currentText().toStdString()}, {"axis_1px",axisShift->isChecked() ? "true" : "false"}});
                sigmaTotal.setShortName(std::string("σ ")+invAlgo_cb->currentText().toStdString());
                nPhysD *sig=new nPhysD(sigmaTotal);
                // added without being shown: the image shown is the inversion
                if (erasePrevious->isChecked() && sigmaPhys) {
                    sigmaPhys=replacePhys(sig,sigmaPhys,false);
                } else {
                    sigmaPhys=sig;
                    addPhys(sig);
                }
                if (nparent->currentBuffer==sigmaPhys && invertedPhys) nparent->showPhys(invertedPhys);
                statusBar()->showMessage(tr("σ of the input: ")+QLocale().toString(sigmaIn)+(shifted.size()==2 ? tr(", axis ±1 px") : QString()));
            }
            updateCut();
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
        for (int g=0; g<cutPlot->graphCount(); g++) cutPlot->graph(g)->data()->clear();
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
    // the uncertainty (if computed with this result)
    auto column=[&](const physD &img, QVector<double> &v) {
        if (img.getW()!=cutInput.getW() || img.getH()!=cutInput.getH()) return false;
        v.resize(n);
        for (int i=0; i<n; i++) v[i]=img.point(cutHorizontal ? centre.x() : i, cutHorizontal ? i : centre.y());
        return true;
    };
    QVector<double> sig, part;
    if (column(cutSigma, sig)) {
        QVector<double> up(n), down(n);
        for (int i=0; i<n; i++) { up[i]=out[i]+sig[i]; down[i]=out[i]-sig[i]; }
        cutPlot->graph(2)->setData(r, up, true);
        cutPlot->graph(3)->setData(r, down, true);
    } else {
        cutPlot->graph(2)->data()->clear();
        cutPlot->graph(3)->data()->clear();
    }
    const std::array<const physD*,3> parts={&cutSigmaNoise, &cutSigmaAxis, &cutAsym};
    for (size_t k=0; k<parts.size(); k++) {
        if (column(*parts[k], part)) cutPlot->graph(4+k)->setData(r, part, true);
        else cutPlot->graph(4+k)->data()->clear();
    }
    const std::string units=cutOutput.prop.have("unitsCB") ? cutOutput.prop["unitsCB"].get_str() : std::string();
    cutPlot->yAxis2->setLabel(physTabs->tabText(physTabs->currentIndex())+(units.empty() ? QString() : " ["+QString::fromStdString(units)+"]"));
    cutPlot->xAxis->setLabel(tr("distance from the axis")+QString(" (")+(cutHorizontal ? "x = " : "y = ")+QString::number(cutHorizontal ? centre.x() : centre.y())+")");
    cutPlot->rescaleAxes();
    cutPlot->replot();
}
