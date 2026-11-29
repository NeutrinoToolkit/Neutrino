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
#include "Interferometry.h"
#include "neutrino.h"
#include "nPhysMaths.h"
#include <map>
#include <queue>
#include <numeric>
#include <algorithm>
#include <set>

// physWavelets

Interferometry::Interferometry(neutrino *nparent) : nGenericPan(nparent) {
    setupUi(this);

    region =  new nRect(this,1);
    region->setRect(QRectF(100,100,100,100));

    maskRegion =  new nLine(this,1);
    maskRegion->changeToolTip("MaskLine");
    QPolygonF poly;
    poly << QPointF(50,50) << QPointF(50,150) << QPointF(150,150) << QPointF(150,50);
    maskRegion->setPoints(poly);
    maskRegion->toggleClosedLine(true);

    unwrapBarrier =  new nLine(this,1);
    unwrapBarrier->changeToolTip("BarrierLine");
    poly.clear();
    poly << QPointF(0,0) << QPointF(100,100);
    unwrapBarrier->setPoints(poly);

    for (unsigned int k=0;k<my_image.size();k++){
        images->setCurrentIndex(k);
        my_image[k].setupUi(images->widget(k));
        foreach (QWidget *my_obj,  images->widget(k)->findChildren<QWidget *>()) {
            if (!my_obj->objectName().isEmpty()) {
                my_obj->setObjectName(my_obj->objectName()+panName()+QLocale().toString(k));
                my_obj->setProperty("id",k);
            }
        }
        connect(my_image[k].doit, &QToolButton::released, this, qOverload<>(&Interferometry::doWavelet));
        // the 180 deg scan has no min and max
        auto *ui=&my_image[k];
        connect(ui->angle180, &QCheckBox::toggled, this, [ui](bool on) {
            ui->minAngle->setEnabled(!on);
            ui->maxAngle->setEnabled(!on);
        });
    }

    show();

    connect(images, &QTabWidget::currentChanged, this, &Interferometry::imagesTabBarClicked);

    connect(actionDoWavelet, &QAction::triggered, this, qOverload<>(&Interferometry::doWavelet));

    connect(actionRect, &QAction::triggered, region, &nRect::togglePadella);
    connect(lineBarrier, &QToolButton::released, unwrapBarrier, &nLine::togglePadella);
    connect(maskRegionTB, &QToolButton::released, maskRegion, &nLine::togglePadella);

    connect(doCarrier, &QToolButton::released, this, &Interferometry::guessCarrier);
    connect(doUnwrapB, &QToolButton::released, this, &Interferometry::doUnwrap);
    connect(doSubtractB, &QToolButton::released, this, &Interferometry::doSubtract);
    connect(doMaskCutoffB, &QToolButton::released, this, &Interferometry::doMaskCutoff);
    connect(doInterpolate, &QToolButton::released, this, &Interferometry::doShape);
    connect(doCutoffB, &QToolButton::released, this, &Interferometry::doCutoff);

    connect(weightCarrier, &QDoubleSpinBox::valueChanged, this, &Interferometry::guessCarrier);

    connect(useBarrier, &QCheckBox::toggled, this, &Interferometry::useBarrierToggled);
    // the simple methods follow rows and columns: they cannot use a barrier
    connect(method, &QComboBox::currentTextChanged, this, [this](const QString &text) {
        useBarrier->setEnabled(!text.startsWith("Simple"));
        lineBarrier->setEnabled(!text.startsWith("Simple"));
    });
    useBarrier->setEnabled(!method->currentText().startsWith("Simple"));
    lineBarrier->setEnabled(!method->currentText().startsWith("Simple"));
    connect(useMask, &QCheckBox::toggled, this, &Interferometry::maskRegionToggled);
    connect(useInterpolate, &QCheckBox::toggled, this, &Interferometry::interpolateToggled);

    useBarrierToggled(useBarrier->isChecked());
    maskRegionToggled(useMask->isChecked());
    interpolateToggled(useInterpolate->isChecked());

    cropRegion =  new nRect(this,1);
    cropRegion->changeToolTip("CropRegion");
    cropRegion->setRect(QRectF(150,150,100,100));
    connect(useCropRegion, &QCheckBox::toggled, this, &Interferometry::useCropRegionToggled);
    useCropRegionToggled(useCropRegion->isChecked());
    connect(cropRegionTB, &QToolButton::released, cropRegion, &nRect::togglePadella);


    connect(nparent, &neutrino::physDel, this, &Interferometry::physDel);

    connect(rotAngle, &QDoubleSpinBox::valueChanged, this, &Interferometry::doSubtract);

    connect(posZeroButton, &QToolButton::toggled, this, &Interferometry::getPosZero);
    // the spin boxes have keyboardTracking off: valueChanged comes at the end of the editing, and only for a new value
    connect(posZeroX, &QSpinBox::valueChanged, this, &Interferometry::doSubtract);
    connect(posZeroY, &QSpinBox::valueChanged, this, &Interferometry::doSubtract);

    connect(cutoffValue, &QDoubleSpinBox::valueChanged, this, &Interferometry::doMaskCutoff);
    connect(blurPhase, &QDoubleSpinBox::valueChanged, this, &Interferometry::doMaskCutoff);

    connect(addShapeB, &QToolButton::released, this, qOverload<>(&Interferometry::addShape));
    connect(cutoffMin, &QLineEdit::editingFinished, this, &Interferometry::doCutoff);
    connect(cutoffMax, &QLineEdit::editingFinished, this, &Interferometry::doCutoff);

}

// a result of the pan, nullptr if there is none or it was closed (localPhys["name"] inserted null entries at each read)
nPhysD *Interferometry::getLocal(const std::string &name) {
    auto it=localPhys.find(name);
    return (it!=localPhys.end() && it->second && nPhysExists(it->second)) ? it->second : nullptr;
}

void Interferometry::imagesTabBarClicked(int num) {
    nparent->showPhys(getPhysFromCombo(my_image[num].image));
}

void Interferometry::on_actionDuplicate_triggered() {
    localPhys.clear();
}

void Interferometry::on_actionDelete_triggered() {
    std::map<std::string, nPhysD *> oldPhys=localPhys;
    localPhys.clear();
    nPhysD *c_buf=currentBuffer;
    for(std::map<std::string, nPhysD *>::const_iterator itr = oldPhys.begin(); itr != oldPhys.end(); ++itr) {
        if (itr->second != c_buf)
            nparent->removePhys(itr->second);
    }
    DEBUG(localPhys.size());
}

void Interferometry::physDel(nPhysD* buf) {
    for (auto it = localPhys.cbegin(); it != localPhys.cend(); ) // no "++"!
    {
        if (it->second == buf) {
            localPhys.erase(it++);
        } else {
            ++it;
        }
    }
}

void Interferometry::getPosZero(bool check) {
    if (check) {
        nparent->showPhys(getPhysFromCombo(my_image[1].image));
        connect(nparent->my_view, &nView::mouseDoubleClickEvent_sig, this, &Interferometry::setPosZero);
    } else {
        disconnect(nparent->my_view, &nView::mouseDoubleClickEvent_sig, this, &Interferometry::setPosZero);
    }
}

void Interferometry::setPosZero(QPointF point) {
    if(currentBuffer) {
        // one doSubtract for the new point, not one per coordinate
        const QSignalBlocker bx(posZeroX), by(posZeroY);
        posZeroX->setValue(point.x());
        posZeroY->setValue(point.y());
        doSubtract();
    }
}

void Interferometry::useBarrierToggled(bool val) {
    unwrapBarrier->setVisible(val);
}

void Interferometry::useCropRegionToggled(bool val) {
    // qDebug() << "HERE" << val;
    cropRegion->setVisible(val);
}

void Interferometry::maskRegionToggled(bool val) {
    maskRegion->setVisible(val);
}

void Interferometry::interpolateToggled(bool val) {
    for (std::map<QToolButton*,nLine*>::iterator it = my_shapes.begin(); it != my_shapes.end(); it++) {
        it->second->setVisible(val);
    }
}

void Interferometry::bufferChanged(nPhysD* buf) {
    nGenericPan::bufferChanged(buf);
    if (buf) {
        if (buf==getPhysFromCombo(my_image[0].image) || buf==getPhysFromCombo(my_image[1].image)) {
            region->show();
        } else {
            region->hide();
        }
        if (buf==getLocal("phase_2pi") ||
                buf==getLocal("phaseMask") ||
                buf==getPhysFromCombo(my_image[0].image) ||
                buf==getPhysFromCombo(my_image[1].image)) {
            maskRegion->setVisible(useMask->isChecked());
        } else {
            maskRegion->hide();
        }
    }
}

void Interferometry::guessCarrier() {
    // triggered while the interpolation loop (doShape) or a wavelet (runThread) handles events: e.g. a spin box
    // being edited commits its value when runThread disables the pan (the chain after the wavelet uses it)
    if (inLoop || inRunThread) return;
    nPhysD *image=getPhysFromCombo(my_image[0].image);
    if (image) {
        QRect geom2=region->getRect(image);
        if (geom2.isEmpty()) {
            statusbar->showMessage(tr("The region is outside the image"));
            return;
        }
        nPhysD datamatrix;
        datamatrix = image->sub(geom2);

        std::vector<vec2f> vecCarr=physWave::phys_guess_carrier(datamatrix, weightCarrier->value());

        if (vecCarr.size()==0) {
            statusbar->showMessage(tr("ERROR: Problem finding the carrier"));
        } else {
            statusbar->showMessage(tr("Carrier: ")+QLocale().toString(vecCarr[0].first())+"px "+QLocale().toString(vecCarr[0].second())+"deg");
            widthCarrier->setValue(vecCarr[0].first());
            angleCarrier->setValue(vecCarr[0].second());
        }
    }
}

void Interferometry::doWavelet () {
    // triggered while the interpolation loop (doShape) or a wavelet (runThread) handles events: e.g. a spin box
    // being edited commits its value when runThread disables the pan (the chain after the wavelet uses it)
    if (inLoop || inRunThread) return;
    QElapsedTimer timer;
    timer.start();
    nThread.n_iter=0; // runThread sets it to -1 only if a wavelet below is stopped
    if (sender() && sender()->property("id").isValid()) {
        doWavelet(sender()->property("id").toInt());
    } else {
        if (getPhysFromCombo(my_image[0].image) != getPhysFromCombo(my_image[1].image)) {
            doWavelet(0);
        }
        if (nThread.n_iter!=-1) doWavelet(1);
    }
    if (nThread.n_iter==-1) { // stopped (or region outside the image): don't chain on the previous results
        if (statusbar->currentMessage().isEmpty()) statusbar->showMessage(tr("Wavelet stopped"));
        return;
    }
    statusbar->showMessage(QLocale().toString(timer.elapsed())+" msec");
    if (!chained->isChecked()) doUnwrap();
}

void Interferometry::doWavelet (int iimage) {
    std::string suffix=iimage==0?"_ref":"_shot";
    nPhysD *image=getPhysFromCombo(my_image[iimage].image);
    physWave::wavelet_params my_params;
    if (image) {
        saveDefaults();
        if (my_image[iimage].numAngle->value()==0) {
            my_params.init_angle=angleCarrier->value();
            my_params.end_angle=angleCarrier->value();
            my_params.n_angles=1;
        } else if (my_image[iimage].angle180->isChecked()) {
            // n angles over 180 deg from -90 (step 180/n): -90 and 90 are the same orientation, computed only once
            my_params.n_angles=my_image[iimage].numAngle->value();
            my_params.init_angle=angleCarrier->value() + (my_params.n_angles>1 ? -90.0 : 0.0);
            my_params.end_angle=my_params.init_angle + 180.0*(my_params.n_angles-1)/my_params.n_angles;
        } else {
            my_params.init_angle=my_image[iimage].minAngle->value()+angleCarrier->value();
            my_params.end_angle=my_image[iimage].maxAngle->value()+angleCarrier->value();
            my_params.n_angles=my_image[iimage].numAngle->value();
        }
        if (my_image[iimage].numStretch->value()==0) {
            my_params.init_lambda=widthCarrier->value();
            my_params.end_lambda=widthCarrier->value();
            my_params.n_lambdas=1;
        } else {
            my_params.init_lambda=my_image[iimage].minStretch->value()*widthCarrier->value();
            my_params.end_lambda=my_image[iimage].maxStretch->value()*widthCarrier->value();
            my_params.n_lambdas=my_image[iimage].numStretch->value();
        }

        my_params.thick=widthCarrier->value()*thickness->value();

        // double thick = widthCarrier->value();
        my_params.damp=correlation->value();

        QRect geom2=region->getRect(image);
        // outside the image: the wavelet of an empty matrix ended in the "Thread problems" box (modal: a script waited)
        if (geom2.isEmpty()) {
            statusbar->showMessage(tr("The region is outside the image ")+QString::fromStdString(image->getShortName()));
            nThread.n_iter=-1; // like a stop: no unwrap of the previous results
            return;
        }

        // nPhysD datamatrix = image->sub(geom2,padding->isChecked()?thick:0);
        // Pad: the image around the region is used for the computation, 2 windows on each side as the padding of
        // the wavelet (it was 1 interfringe, less than the window, and filled with 0 beyond the image border:
        // a step). Clipped to the image: only real pixels, the rest is padded by the wavelet itself
        QRect geomPad=geom2;
        if (padding->isChecked()) {
            double window=std::max(my_params.damp*std::max(my_params.init_lambda,my_params.end_lambda),
                                   my_params.thick);
            int margin=(int)std::ceil(2.0*window);
            geomPad=geom2.adjusted(-margin,-margin,margin,margin).intersected(QRect(0,0,image->getW(),image->getH()));
        }
        nPhysD datamatrix = image->sub(geomPad);

        std::ostringstream my_name;

        my_params.data=&datamatrix;

        int niter=my_params.n_angles*my_params.n_lambdas+1;

        // my_params.log_lambda=logLambda->isChecked();
        my_params.log_lambda=my_image[iimage].logLambda->isChecked(); // (per image)
        runThread(&my_params, physWave::phys_wavelet_trasl_cpu, "Wavelet"+QString(suffix.c_str()), niter);
        if (nThread.n_iter==-1) {
            my_params.data=nullptr;
            return;
        }

        std::map<std::string,nPhysD *> retList;
        for (auto& it : my_params.olist) {
            nPhysD my_phys;
            if (padding->isChecked()) {
                // my_phys = it.second->sub(thick,thick,geom2.width(),geom2.height());
                // back to the region (the margin can differ on each side where it was clipped)
                my_phys = it.second->sub(geom2.x()-geomPad.x(),geom2.y()-geomPad.y(),geom2.width(),geom2.height());
            } else {
                my_phys = *it.second;
            }
            DEBUG(my_phys);
            retList[it.first] = new nPhysD(my_phys);
        }

        if (retList["phase_2pi"] && retList["contrast"]) {
            // retList["synthetic"] = new nPhysD(physWave::phys_synthetic_interferogram(retList["phase_2pi"], retList["contrast"]));
            retList["synthetic"] = new nPhysD(physWave::phys_synthetic_interferogram(retList["phase_2pi"], retList["contrast"], retList["intensity"]));
        }
        // qDebug() << retList.size();
        for(auto & itr : retList) {
            if (itr.second) {
                itr.second->setShortName(itr.second->getShortName()+suffix);
                localPhys[itr.first+suffix]=replacePhys(itr.second,getLocal(itr.first+suffix),false);
            }
        }
        my_params.data=nullptr;
    }
    // qDebug() << "exit here";
}

void Interferometry::doUnwrap () {
    // triggered while the interpolation loop (doShape) or a wavelet (runThread) handles events: e.g. a spin box
    // being edited commits its value when runThread disables the pan (the chain after the wavelet uses it)
    if (inLoop || inRunThread) return;
    statusbar->showMessage("Unwrapping");
    if (getLocal("phase_2pi_shot")) {
        nPhysD diff=getLocal("phase_2pi_shot")->copy();
        if ( !getLocal("phase_2pi_ref") || getPhysFromCombo(my_image[0].image) == getPhysFromCombo(my_image[1].image)) {
            physWave::phys_subtract_carrier(diff, angleCarrier->value(), widthCarrier->value());
        } else if (getLocal("phase_2pi_ref")) {
            nPhysD ref_phase=getLocal("phase_2pi_ref")->copy();
            // different sizes (region clipped differently by the borders of the two images): phys_point_subtract
            // did nothing and the shot phase was used without the reference, silently
            if (ref_phase.getW()!=diff.getW() || ref_phase.getH()!=diff.getH()) {
                statusbar->showMessage(tr("Reference and shot wavelets have different sizes (")+
                                       QLocale().toString(ref_phase.getW())+"x"+QLocale().toString(ref_phase.getH())+" "+
                                       QLocale().toString(diff.getW())+"x"+QLocale().toString(diff.getH())+
                                       tr("): the region must be inside both images"));
                return;
            }
            physMath::phys_point_subtract(diff,ref_phase);
        }
        physMath::phys_remainder(diff,1.0);
        diff.setShortName("phase_2pi_wrap"); // before replacePhys: pans and Image_list read it there
        localPhys["phase_2pi_wrap"]=replacePhys(new nPhysD(diff),getLocal("phase_2pi_wrap"));
    }
    // qDebug() << "here";

    if (getLocal("contrast_shot")) {
        nPhysD quality_loc= getLocal("contrast_shot")->copy();
        if (getLocal("contrast_ref") && (getPhysFromCombo(my_image[0].image) != getPhysFromCombo(my_image[1].image))
                && getLocal("contrast_ref")->getW()==quality_loc.getW() && getLocal("contrast_ref")->getH()==quality_loc.getH()) { // (else silently not multiplied)
            physMath::phys_point_multiply(quality_loc,*getLocal("contrast_ref"));
            physMath::phys_sqrt(quality_loc);
        }
        quality_loc.setShortName("phase_quality");
        localPhys["phase_quality"]=replacePhys(new nPhysD(quality_loc),getLocal("phase_quality"));
    }

    if (nPhysExists(getLocal("phase_2pi_wrap")) && nPhysExists(getLocal("phase_quality"))) {

        physD *phase = static_cast<physD*>(getLocal("phase_2pi_wrap"));
        physD *qual = static_cast<physD*>(getLocal("phase_quality"));

        // qDebug() << "here";
        if (qual && phase) {
            physD loc_qual(*qual);
            // the quality cutoff is a mask of the result (Blur, mask & quality cutoff, doMaskCutoff): applied here too
            // it made the unwrap work on a quality with holes (Goldstein: cuts; Miguel+Quality and Quality: the pixels
            // set to 0 joined in an arbitrary order) and the unwrap depend on the cutoff
//            double mini=loc_qual.get_min();
//            double maxi=loc_qual.get_max();
//            double valDouble=mini+cutoffValue->value()*(maxi-mini)/100.0;
//#pragma omp parallel for
//            for (size_t k=0; k<loc_qual.getSurf(); k++)
//                if (loc_qual.Timg_buffer[k] < valDouble)
//                    loc_qual.Timg_buffer[k]=0.0;
            // qDebug() << "here";
            physD unwrap;

            physD barrierPhys = physD(phase->getW(),phase->getH(),1.0,"barrier");
            if (useBarrier->isChecked()) {
                QPolygon my_poly=unwrapBarrier->poly(phase->getW()+phase->getH()).translated(phase->get_origin().x(),phase->get_origin().y()).toPolygon();
                std::vector<vec2u> vec_poly;
                for(auto &p : my_poly) {
                    vec_poly.push_back(vec2u(p.x(),p.y()));
                }
                for(auto &p: vec_poly) {
                    barrierPhys.set(p.x()-1,p.y()-1,0);
                    barrierPhys.set(p.x()-1,p.y()  ,0);
                    barrierPhys.set(p.x()-1,p.y()+1,0);
                    barrierPhys.set(p.x()  ,p.y()-1,0);
                    barrierPhys.set(p.x()  ,p.y()  ,0);
                    barrierPhys.set(p.x()  ,p.y()+1,0);
                    barrierPhys.set(p.x()+1,p.y()-1,0);
                    barrierPhys.set(p.x()+1,p.y()  ,0);
                    barrierPhys.set(p.x()+1,p.y()+1,0);
                }
            }

            QString methodName=method->currentText();

            // map given to the unwrap: barrier (0 on the line) times the quality for the quality guided methods
            // (computed once: it was multiplied twice when also unwrapping the angles)
            physD unwrapQual=barrierPhys;
            if (methodName=="Goldstein" || methodName=="Miguel+Quality" || methodName=="Quality") {
                physMath::phys_point_multiply(unwrapQual,loc_qual);
            }
            auto doPhaseUnwrap = [&](physD &wrapped, physD &unwrapped) {
                if (methodName=="Simple H+V") {
                    physWave::phys_phase_unwrap(wrapped, unwrapQual, physWave::SIMPLE_HV, unwrapped);
                } else if (methodName=="Simple V+H") {
                    physWave::phys_phase_unwrap(wrapped, unwrapQual, physWave::SIMPLE_VH, unwrapped);
                } else if (methodName=="Goldstein") {
                    physWave::phys_phase_unwrap(wrapped, unwrapQual, physWave::GOLDSTEIN, unwrapped);
                } else if (methodName=="Miguel" || methodName=="Miguel+Quality") {
                    physWave::phys_phase_unwrap(wrapped, unwrapQual, physWave::MIGUEL_QUALITY, unwrapped);
                } else if (methodName=="Quality") {
                    physWave::phys_phase_unwrap(wrapped, unwrapQual, physWave::QUALITY, unwrapped);
                }
            };

            physD phase2=phase->copy();
            bool haveAngles = nPhysExists(getLocal("angle_shot")) && nPhysExists(getLocal("phase_2pi_shot"));
            if (unwrapAngles->isChecked() && !haveAngles) {
                statusbar->showMessage(tr("Unwrap angles needs the wavelet of the shot"));
            }
            if (unwrapAngles->isChecked() && haveAngles) {
                // where the best filter points opposite to the (unwrapped) fringe direction, the phase of the SHOT changes sign:
                // flip the shot phase there, then subtract the reference (flipping the difference is wrong by 2*phase_ref)
                // the flips of the phase of one wavelet (flipped in place) from its angle map; returns the flip map (0/1)
                // and in angleUnwrap the unwrapped angle map in degrees, consistent with the flips
                auto flipByAngles=[&](const physD &angleImg, physD &flipped, physD &angleUnwrap) {
                    physD angle = angleImg.copy();
                    physMath::phys_divide(angle,180); // the fringe direction has a period of 180 deg
                    physD unwrapAngle = physD(angle.getW(),angle.getH(),0);
                    // doPhaseUnwrap(angle, unwrapAngle);
                    // the angle map unwrapped always by its own reliability (Miguel, with the barrier): with the method and
                    // the quality of the phase the flips changed with the method, the quality and the K regularization
                    // (the contrast measures the phase, the smoothness of the angle map its own reliability)
                    physWave::phys_phase_unwrap(angle, barrierPhys, physWave::MIGUEL_QUALITY, unwrapAngle);
                    // the unwrapped angle in degrees (corrected below with the flips changed by the region step)
                    angleUnwrap = unwrapAngle.copy();
                    physMath::phys_multiply(angleUnwrap,180.0);

                    for (size_t k=0; k<unwrapAngle.getSurf(); k++) {
                        const double dAngle=unwrapAngle.Timg_buffer[k]-angle.Timg_buffer[k];
                        // round: unwrapped values are not exact integers away; NaN: no flip (lround(NaN) is undefined)
                        long swaps=std::isfinite(dAngle) ? std::lround(dAngle) : 0;
                        if (std::abs(swaps) % 2 == 1) {
                            flipped.Timg_buffer[k] = -flipped.Timg_buffer[k];
                            unwrapAngle.Timg_buffer[k]=1;
                        } else {
                            unwrapAngle.Timg_buffer[k]=0;
                        }
                    }

                    // the angle map has no true residues (around the extrema of a smooth phase the direction turns by 360 deg)
                    // but its noise does: a cut of its unwrap through a clean region flips a whole region by mistake, and
                    // there flipped shot - ref is -(shot+ref), the carrier at double frequency. With the right flips the
                    // flipped shot is continuous across the borders of the regions of the flip map, with the wrong one it
                    // jumps by 2 phase: starting from the largest region, each region keeps the sign of its shot that gives
                    // the smaller sum of the jumps across its borders with the regions already decided.
                    // (not the smoothness inside the region: where the fringe direction is truly reversed |grad phase|
                    // is larger than the carrier and the wrong sign gives the smoother shot-ref)
                    {
                        const size_t dx=flipped.getW(), dy=flipped.getH();
                        auto wrapped=[](double v) { return v-std::round(v); };
                        // regions: 4-connected, same flip
                        std::vector<int> label(dx*dy,-1);
                        std::vector<size_t> regionSize, stack;
                        for (size_t k0=0; k0<dx*dy; k0++) {
                            if (label[k0]>=0) continue;
                            const int lab=regionSize.size();
                            const double val=unwrapAngle.Timg_buffer[k0];
                            size_t size=0;
                            stack.assign(1,k0);
                            label[k0]=lab;
                            while (!stack.empty()) {
                                const size_t k=stack.back(); stack.pop_back();
                                size++;
                                const size_t i=k%dx, j=k/dx;
                                for (size_t n : {i>0 ? k-1 : k, i+1<dx ? k+1 : k, j>0 ? k-dx : k, j+1<dy ? k+dx : k}) {
                                    if (n!=k && label[n]<0 && unwrapAngle.Timg_buffer[n]==val) {
                                        label[n]=lab;
                                        stack.push_back(n);
                                    }
                                }
                            }
                            regionSize.push_back(size);
                        }
                        const size_t nRegions=regionSize.size();
                        // borders: for each pair of regions the sums of the jumps with the same and the opposite sign
                        // (and the sum of the jumps of the unwrapped angle, from this region to the other one)
                        struct Border { double same=0, opposite=0, angleJump=0; size_t angleCount=0; };
                        std::vector<std::map<int,Border>> borders(nRegions);
                        auto addBorder=[&](size_t k, size_t n) {
                            if (label[k]==label[n]) return;
                            const double ak=angleUnwrap.Timg_buffer[k], an=angleUnwrap.Timg_buffer[n];
                            if (std::isfinite(ak) && std::isfinite(an)) {
                                Border &bk=borders[label[k]][label[n]], &bn=borders[label[n]][label[k]];
                                bk.angleJump+=an-ak; bk.angleCount++;
                                bn.angleJump+=ak-an; bn.angleCount++;
                            }
                            const double a=flipped.Timg_buffer[k], b=flipped.Timg_buffer[n];
                            if (!std::isfinite(a) || !std::isfinite(b)) return;
                            const double same=std::abs(wrapped(a-b)), opposite=std::abs(wrapped(a+b));
                            Border &bk=borders[label[k]][label[n]], &bn=borders[label[n]][label[k]];
                            bk.same+=same; bk.opposite+=opposite;
                            bn.same+=same; bn.opposite+=opposite;
                        };
                        for (size_t j=0; j<dy; j++) {
                            for (size_t i=0; i<dx; i++) {
                                const size_t k=i+j*dx;
                                if (i+1<dx) addBorder(k,k+1);
                                if (j+1<dy) addBorder(k,k+dx);
                            }
                        }
                        // grow from the largest region: next the undecided region with the longest evidence (sum of the
                        // jumps of both signs) towards the decided ones; toggle[r]: the sign of the region changes
                        std::vector<int> toggle(nRegions,-1); // -1 undecided
                        std::vector<double> costKeep(nRegions,0), costToggle(nRegions,0);
                        std::priority_queue<std::pair<double,int>> queue;
                        std::vector<int> order; // of the decisions
                        auto decide=[&](int r, bool t) {
                            toggle[r]=t;
                            order.push_back(r);
                            for (auto &[n,b] : borders[r]) {
                                if (toggle[n]>=0) continue;
                                // n keeps its sign: the jump is "same" if r kept it, "opposite" if r was toggled
                                costKeep[n]   += t ? b.opposite : b.same;
                                costToggle[n] += t ? b.same : b.opposite;
                                queue.push({costKeep[n]+costToggle[n],n});
                            }
                        };
                        int nToggled=0;
                        std::vector<int> bySize(nRegions);
                        std::iota(bySize.begin(),bySize.end(),0);
                        std::sort(bySize.begin(),bySize.end(),[&](int a, int b) { return regionSize[a]>regionSize[b]; });
                        for (int seed : bySize) { // (one seed per group of regions with no border between them)
                            if (toggle[seed]>=0) continue;
                            decide(seed,false);
                            while (!queue.empty()) {
                                const int r=queue.top().second; queue.pop();
                                if (toggle[r]>=0) continue;
                                const bool t=costToggle[r]<costKeep[r];
                                nToggled+=t;
                                decide(r,t);
                            }
                        }
                        // the unwrapped angle of a toggled region is wrong by an odd multiple of 180 deg: +-180, the
                        // sign towards its neighbours already shifted (in the order of the decisions)
                        std::vector<double> angleShift(nRegions,0);
                        std::vector<char> shifted(nRegions,0);
                        for (int r : order) {
                            if (toggle[r]==1) {
                                double jump=0; // sum of the jumps towards the neighbours, after their shifts
                                for (auto &[n,b] : borders[r]) {
                                    if (shifted[n]) jump+=b.angleJump+b.angleCount*angleShift[n];
                                }
                                angleShift[r] = jump>=0 ? 180.0 : -180.0;
                            }
                            shifted[r]=1;
                        }
                        for (size_t k=0; k<dx*dy; k++) {
                            if (toggle[label[k]]==1) {
                                flipped.Timg_buffer[k]=-flipped.Timg_buffer[k];
                                unwrapAngle.Timg_buffer[k]=1-unwrapAngle.Timg_buffer[k];
                                angleUnwrap.Timg_buffer[k]+=angleShift[label[k]];
                            }
                        }
                        DEBUG("unwrap angles: " << nToggled << " of " << nRegions << " regions toggled");
                            (void)nToggled; // (DEBUG is empty in release)
                    }
                    return unwrapAngle;
                };

                // shot and reference flipped separately, then subtracted (a reference with an angle scan can flip
                // too: with only the shot flipped the difference was shot+ref there)
                physD shotFlipped = (static_cast<physD*>(getLocal("phase_2pi_shot")))->copy();
                physD angleUnwrapShot, angleUnwrapRef;
                physD unwrapAngle = flipByAngles(*static_cast<physD*>(getLocal("angle_shot")), shotFlipped, angleUnwrapShot);

                // reference phase: the reference wavelet or the carrier
                physD refPhase;
                bool refIsImage=false;
                if ( !getLocal("phase_2pi_ref") || getPhysFromCombo(my_image[0].image) == getPhysFromCombo(my_image[1].image)) {
                    refPhase = physD(shotFlipped.getW(),shotFlipped.getH(),0.0);
                    physWave::phys_subtract_carrier(refPhase, angleCarrier->value(), widthCarrier->value());
                    physMath::phys_multiply(refPhase,-1.0);
                } else {
                    refPhase = static_cast<physD*>(getLocal("phase_2pi_ref"))->copy();
                    refIsImage = true;
                }

                physD unwrapAngleRef;
                const bool refAngles = refIsImage && my_image[0].numAngle->value()>0 && nPhysExists(getLocal("angle_ref"))
                        && getLocal("angle_ref")->getW()==refPhase.getW() && getLocal("angle_ref")->getH()==refPhase.getH();
                if (refAngles) {
                    unwrapAngleRef = flipByAngles(*static_cast<physD*>(getLocal("angle_ref")), refPhase, angleUnwrapRef);
                }

                // the orientation of the whole unwrapped angle map is arbitrary: try shot-ref and shot+ref
                // and keep the one with the smaller range (max-min of the unwrapped phase)
                physD phaseMinus=shotFlipped.copy(), phasePlus=shotFlipped.copy();
                physMath::phys_point_subtract(phaseMinus,refPhase);
                physMath::phys_point_add(phasePlus,refPhase);
                physMath::phys_remainder(phaseMinus,1.0);
                physMath::phys_remainder(phasePlus,1.0);
                physD unwrapMinus, unwrapPlus;
                doPhaseUnwrap(phaseMinus, unwrapMinus);
                doPhaseUnwrap(phasePlus, unwrapPlus);
                // (the ranges of the finite pixels: phys_phase_unwrap ends with TscanBrightness)
                bool minus=unwrapMinus.get_max()-unwrapMinus.get_min() <= unwrapPlus.get_max()-unwrapPlus.get_min();
                phase2 = minus ? phaseMinus : phasePlus;
                unwrap = minus ? unwrapMinus : unwrapPlus;
                phase2.set_origin(phase->get_origin());
                phase2.set_scale(phase->get_scale());
                unwrap.set_origin(phase->get_origin());
                unwrap.set_scale(phase->get_scale());

                // the unwrapped angle maps: the multiple of 180 deg of the whole map is arbitrary. With shot+ref the
                // flipped shot has the opposite sign of the reference: its direction is the opposite one (+180). Then
                // moved by turns of 360 (the flips stay the same) to have its median near the carrier
                auto showAngleUnwrap=[&](physD &a, double offset, const std::string &name) {
                    std::vector<double> values;
                    for (size_t k=0; k<a.getSurf(); k++) if (std::isfinite(a.Timg_buffer[k])) values.push_back(a.Timg_buffer[k]+offset);
                    if (values.size()) {
                        auto med=values.begin()+values.size()/2;
                        std::nth_element(values.begin(), med, values.end());
                        offset+=360.0*std::round((angleCarrier->value()-*med)/360.0);
                    }
                    physMath::phys_add(a,offset);
                    a.TscanBrightness();
                    a.setShortName(name);
                    localPhys[name]=replacePhys(new nPhysD(a),getLocal(name));
                };
                showAngleUnwrap(angleUnwrapShot, minus ? 0.0 : 180.0, "angle_shot_unwrap");
                if (refAngles) showAngleUnwrap(angleUnwrapRef, 0.0, "angle_ref_unwrap");

                phase2.TscanBrightness();
                unwrapAngle.TscanBrightness();
                unwrapAngle.setShortName("unwrap angles");
                localPhys["unwrap_angles"]=replacePhys(new nPhysD(unwrapAngle),getLocal("unwrap_angles"));
                phase2.setShortName(minus ? "phase2 (shot-ref)" : "phase2 (shot+ref)");
                localPhys["phase2"]=replacePhys(new nPhysD(phase2),getLocal("phase2"));
                // the phases of the wavelets with the sign flipped (phase_2pi_shot and phase_2pi_ref are not changed)
                shotFlipped.TscanBrightness();
                shotFlipped.setShortName("phase_2pi_shot_flipped");
                localPhys["phase_2pi_shot_flipped"]=replacePhys(new nPhysD(shotFlipped),getLocal("phase_2pi_shot_flipped"));
                if (refAngles) {
                    refPhase.TscanBrightness();
                    refPhase.setShortName("phase_2pi_ref_flipped");
                    localPhys["phase_2pi_ref_flipped"]=replacePhys(new nPhysD(refPhase),getLocal("phase_2pi_ref_flipped"));
                    unwrapAngleRef.TscanBrightness();
                    unwrapAngleRef.setShortName("unwrap angles_ref");
                    localPhys["unwrap_angles_ref"]=replacePhys(new nPhysD(unwrapAngleRef),getLocal("unwrap_angles_ref"));
                }
            } else {
                doPhaseUnwrap(phase2, unwrap);
            }

            // old implementation: angle of shot-ref, flipped the difference (1-phase) with int() truncation
//            physD phase2=phase->copy();
//            bool haveAngles = nPhysExists(localPhys["angle_shot"]) && nPhysExists(localPhys["angle_ref"]);
//            if (unwrapAngles->isChecked() && !haveAngles) {
//                statusbar->showMessage(tr("Unwrap angles needs the wavelet of both reference and shot"));
//            }
//            if (unwrapAngles->isChecked() && haveAngles) {
//                physD angle = (static_cast<physD*>(localPhys["angle_shot"]))->copy();
//                physMath::phys_point_subtract(angle,*static_cast<physD*>(localPhys["angle_ref"]));
//                physMath::phys_divide(angle,180);
//                physD orig_angle=angle.copy();
//                physD unwrapAngle = physD(angle.getW(),angle.getH(),0);
//                doPhaseUnwrap(angle, unwrapAngle);
//                physMath::phys_point_subtract(unwrapAngle,orig_angle);
//                physMath::phys_add(unwrapAngle,100);
//                for (size_t k=0; k<unwrapAngle.getSurf(); k++)
//                    if (int(unwrapAngle.Timg_buffer[k]) % 2 == 1) {
//                        phase2.Timg_buffer[k] = 1.0-phase2.Timg_buffer[k];
//                        unwrapAngle.Timg_buffer[k]=1;
//                    } else {
//                        unwrapAngle.Timg_buffer[k]=0;
//                    }
//                phase2.TscanBrightness();
//                unwrapAngle.TscanBrightness();
//                unwrapAngle.setShortName("unwrap angles");
//                localPhys["unwrap_angles"]=replacePhys(new nPhysD(unwrapAngle),localPhys["unwrap_angles"]);
//                phase2.setShortName("phase2");
//                localPhys["phase2"]=replacePhys(new nPhysD(phase2),localPhys["phase2"]);
//            }

//            doPhaseUnwrap(phase2, unwrap);
#ifdef __phys_debug
            if (useBarrier->isChecked()) {
                localPhys["barrier"]=replacePhys(new nPhysD(barrierPhys),getLocal("barrier"));
            }
#endif

            // unwrap.setName(unwrap.getShortName()+"(\""+methodName.toStdString()+"\") "+QFileInfo(QString::fromUtf8(phase->getFromName().c_str())).fileName().toStdString());
            // unwrap.setFromName(phase->getFromName()); (setHistory: the file of the first input)
            unwrap.setFinalHistory("unwrap", {*phase, *qual}, {{"method",methodName.toStdString()}});
            unwrap.setShortName("phase_2pi_unwrap");

            nPhysD *unwrapcopy= new nPhysD(unwrap);
            localPhys["phase_2pi_unwrap"]=replacePhys(unwrapcopy,getLocal("phase_2pi_unwrap"));

        }
    }
    statusbar->clearMessage();
    if (!chained->isChecked()) doSubtract();
}

void Interferometry::doSubtract () {
    // triggered while the interpolation loop (doShape) or a wavelet (runThread) handles events: e.g. a spin box
    // being edited commits its value when runThread disables the pan (the chain after the wavelet uses it)
    if (inLoop || inRunThread) return;
    statusbar->showMessage("Subtract and rotate");

    if (getLocal("intensity_ref") && getLocal("intensity_shot")) {
        nPhysD contrast_loc= *getLocal("intensity_shot") / *getLocal("intensity_ref");
        contrast_loc.TscanBrightness();
        nPhysD *contrast_rot=new nPhysD(contrast_loc.fast_rotated(rotAngle->value()));
        contrast_rot->setShortName("contrast");
        localPhys["contrast"]=replacePhys(contrast_rot,getLocal("contrast"));
    }

    if (getLocal("angle_ref") && getLocal("angle_shot")) {
        nPhysD angle_loc= *getLocal("angle_shot") - *getLocal("angle_ref");
        angle_loc.TscanBrightness();
        nPhysD *angle_rot=new nPhysD(angle_loc.fast_rotated(rotAngle->value()));
        angle_rot->setShortName("angle");
        localPhys["angle"]=replacePhys(angle_rot,getLocal("angle"));
    }

    if (getLocal("lambda_ref") && getLocal("lambda_shot")) {
        nPhysD lambda_loc= *getLocal("lambda_shot") / *getLocal("lambda_ref");
        lambda_loc.TscanBrightness();
        nPhysD *lambda_rot=new nPhysD(lambda_loc.fast_rotated(rotAngle->value()));
        lambda_rot->setShortName("lambda");
        localPhys["lambda"]=replacePhys(lambda_rot,getLocal("lambda"));
    }

    if (getLocal("phase_quality")) {
        nPhysD *quality_rot=new nPhysD(getLocal("phase_quality")->fast_rotated(rotAngle->value()));
        quality_rot->setShortName("quality");
        localPhys["quality"]=replacePhys(quality_rot,getLocal("quality"));
    }

    if (getLocal("phase_2pi_unwrap")) {

        nPhysD phase=getLocal("phase_2pi_unwrap")->copy();

        if (opposite->isChecked()) {
            physMath::phys_multiply(phase,-1.0);
        }

        // the zero is a pixel of the shot image (double click on it): convert to the phase image through the origins
        vec2f zero(posZeroX->value(),posZeroY->value());
        nPhysD *shot=getPhysFromCombo(my_image[1].image);
        if (shot) zero = zero - shot->get_origin() + phase.get_origin();
        double offset=phase.point(vec2i(std::lround(zero.x()),std::lround(zero.y())));
        // double offset=phase.point(posZeroX->value(),posZeroY->value());
        if (std::isfinite(offset)) {
            physMath::phys_subtract(phase,offset);
        } else {
            statusbar->showMessage("Can't subtract point " + QLocale().toString(posZeroX->value()) + " , " + QLocale().toString(posZeroY->value()) + " is not finite");
        }

        nPhysD *phase_rot=new nPhysD(phase.fast_rotated(rotAngle->value()));
        phase_rot->setShortName("phase_2pi");
        localPhys["phase_2pi"]=replacePhys(phase_rot,getLocal("phase_2pi"));

    }
    statusbar->clearMessage();

    if (!chained->isChecked()) doMaskCutoff();
}


void Interferometry::doMaskCutoff() {
    // triggered while the interpolation loop (doShape) or a wavelet (runThread) handles events: e.g. a spin box
    // being edited commits its value when runThread disables the pan (the chain after the wavelet uses it)
    if (inLoop || inRunThread) return;
    statusbar->showMessage("Mask");
    nPhysD *phase=getLocal("phase_2pi");
    nPhysD *phaseMask=nullptr;
    // blur (blurPhase px, 0 = off) before the mask: the zeros outside the region and the cut pixels are not smeared
    // into the phase (FFT blur: NaN pixels stay NaN, the borders of the image are periodic)
    nPhysD blurred;
    if (nPhysExists(phase) && blurPhase->value()>0) {
        statusbar->showMessage(tr("Blurring"));
        blurred=phase->copy();
        physMath::phys_fast_gaussian_blur(blurred, blurPhase->value());
        phase=&blurred;
    }
    if (phase==&blurred || nPhysExists(phase)) {
        if (useMask->isChecked()) {
            maskRegion->show();
            phaseMask =new nPhysD(phase->getW(),phase->getH(),0.0,"Mask");
            phaseMask->prop=phase->prop;
            phaseMask->setShortName("Mask"); // (prop has the names too: the mask was called phase_2pi)
            // line points are relative to the image origin: pixels of the phase = points + its origin
            QPolygonF regionPoly=maskRegion->poly(1).translated(phase->get_origin().x(),phase->get_origin().y());
            QRect imageRect=QRect(0,0,phase->getW(),phase->getH());
            QRect rectRegion=regionPoly.boundingRect().toRect().intersected(imageRect);
            // (no progress dialog: its processEvents at each column let the spin boxes run doSubtract/doMaskCutoff
            // again, which replaced and deleted phase while it was read)
            for (int i=rectRegion.left(); i<=rectRegion.right(); i++) {
                for (int j=rectRegion.top(); j<=rectRegion.bottom(); j++) {
                    if (regionPoly.containsPoint(QPointF(i,j),Qt::OddEvenFill)) {
                        phaseMask->set(i,j,phase->point(i,j));
                    }
                }
            }
        } else {
            maskRegion->hide();
        }

        if (phaseMask==nullptr) {
            phaseMask=new nPhysD(*phase);
            phaseMask->setShortName("Mask");
        }
        nPhysD *quality=getLocal("quality");
        // same size only (a quality of an older region wrote outside the mask)
        if (nPhysExists(quality) && quality->getW()==phaseMask->getW() && quality->getH()==phaseMask->getH()) {
            nPhysD loc_qual(*quality);
            double mini=loc_qual.get_min();
            double maxi=loc_qual.get_max();
            double valDouble=mini+cutoffValue->value()*(maxi-mini)/100.0;
            for (size_t k=0; k<loc_qual.getSurf(); k++)
                if (loc_qual.Timg_buffer[k] < valDouble)
                    phaseMask->Timg_buffer[k]=0.0;
        }
        phaseMask->TscanBrightness();
        // its own colour range: the display_range of the phase came with the copy of prop
        phaseMask->prop.erase("display_range");
        localPhys["phaseMask"]=replacePhys(phaseMask,getLocal("phaseMask"));
    }
    statusbar->clearMessage();

    if (!chained->isChecked()) doShape();
}

void Interferometry::doShape(){
    // triggered while the interpolation loop (doShape) or a wavelet (runThread) handles events: e.g. a spin box
    // being edited commits its value when runThread disables the pan (the chain after the wavelet uses it)
    if (inLoop || inRunThread) return;
    statusbar->showMessage("Interpolating");

    nPhysD *image=getLocal("phaseMask");

    if (nPhysExists(image)) {
        // the interpolation of the regions, on a copy of the mask (the blur is before the mask: doMaskCutoff)
        if (useInterpolate->isChecked()) {
            if (getLocal("interpPhase_2piMask")==image) {
                localPhys["interpPhase_2piMask"]=nullptr; // old sessions aliased it to the mask: don't overwrite the mask
            }
            nPhysD *regionPath = new nPhysD(*image);
            regionPath->setShortName("phaseInterp");
            if (useInterpolate->isChecked()) {
                // the loop handles events (the Stop button): image can be closed meanwhile, only the copy is used,
                // and the steps of the pan triggered meanwhile (spin boxes, buttons) do nothing (inLoop)
                const vec2f origin=regionPath->get_origin();
                inLoop=true;
                QProgressDialog progress("Interpolate", "Stop", 0, my_shapes.size(), this);
                progress.setWindowModality(Qt::WindowModal);
                progress.show();
                int prog=0;
                // a copy: a shape removed while the events run erases itself from my_shapes (removeShape)
                std::vector<QPointer<nLine>> shapesCopy;
                for (auto &it : my_shapes) shapesCopy.push_back(it.second);
                for (auto it = shapesCopy.begin(); it != shapesCopy.end(); it++, prog++) {
                    progress.setValue(prog);
                    if (progress.wasCanceled()) break;
                    QApplication::processEvents();
                    if (!*it) continue; // removed meanwhile

                    nLine* shape = *it; // (it was called region, like the rectangle of the pan)

                    shape->toggleClosedLine(true); // ensure no mess

                    QPolygonF regionPoly=shape->poly(1).translated(origin.x(),origin.y());

                    // convert QPolygonF to vector<vec2f>
                    std::vector<vec2f> vecPoints(regionPoly.size());
                    for(int k=0;k<regionPoly.size();k++) {
                        QPointF pp=regionPoly[k];
                        vecPoints[k]=vec2f(pp.x(),pp.y());
                    }

                    // harmonic (laplace) filling: the pixels around the shape are the boundary conditions
                    QRect rectRegion=regionPoly.boundingRect().toRect().adjusted(-1,-1,+1,+1).intersected(QRect(0,0,regionPath->getW(),regionPath->getH()));
                    std::vector<vec2i> pixels;
                    for (int i=rectRegion.left(); i<=rectRegion.right(); i++) {
                        for (int j=rectRegion.top(); j<=rectRegion.bottom(); j++) {
                            vec2f pp(i,j);
                            if (point_inside_poly(pp,vecPoints)) {
                                pixels.push_back(vec2i(i,j));
                            }
                        }
                    }
                    physMath::laplace_fill(*regionPath, pixels);

                    // old implementation: inverse distance (1/r^2) mean of 20 samples per segment of the shape
    //                // these are the points on wich we will calculate the weighted mean
    //                const unsigned int npoints=20;
    //                std::vector<std::pair<vec2f, double> > vals;
    //                for(unsigned int k=0;k+1<vecPoints.size();k++) {
    //                    vec2f p1=vecPoints[k];
    //                    vec2f p2=vecPoints[k+1];
    //                    for(unsigned int kk=0;kk<npoints;kk++) {
    //                        vec2f pp=p1+kk*(p2-p1)/npoints;
    //                        double val=regionPath->point(pp);
    //                        if (std::isfinite(val)) {
    //                            vals.push_back(std::make_pair(pp, val));
    //                        }
    //                    }
    //                }

    //                if (vals.size()==0) continue;

    //                QRect rectRegion=regionPoly.boundingRect().toRect().adjusted(-1,-1,+1,+1);

    //                for (int i=rectRegion.left(); i<=rectRegion.right(); i++) {
    //                    for (int j=rectRegion.top(); j<=rectRegion.bottom(); j++) {
    //                        vec2f pp(i,j);
    //                        if (point_inside_poly(pp,vecPoints)) {
    //                            double mean=0;
    //                            double weight=0;
    //                            bool onSample=false;
    //                            for(std::vector<std::pair<vec2f,double> >::iterator it=vals.begin();it!=vals.end();++it){
    //                                vec2f p=it->first;
    //                                double pval=it->second;
    //                                double d2=(pp-p).mod2();
    //                                if (d2==0) { // on a sample point: 1/0 weight would give inf/inf
    //                                    mean=pval;
    //                                    onSample=true;
    //                                    break;
    //                                }
    //                                double wi=1.0/d2;
    //                                mean+=wi*pval;
    //                                weight+=wi;
    //                            }
    //                            double ppval=onSample ? mean : mean/weight;
    //                            regionPath->set(pp,ppval);
    //                        }
    //                    }
    //                }
                }
                inLoop=false;
            }
            // the copy of the mask carried its min/max, cached display and histogram (stopped or no shapes too)
            regionPath->TscanBrightness();
            localPhys["interpPhase_2piMask"]=replacePhys(regionPath,getLocal("interpPhase_2piMask"));
        }
        // without interpolation doCutoff uses phaseMask directly (no alias: replacePhys would overwrite the mask)
    }
    statusbar->clearMessage();

    if (!chained->isChecked()) doCutoff();
}

void Interferometry::addShape(){
    int num=0;
    while (1) {
        num++;
        QString tooltipStr="interpolateShape"+QLocale().toString(num);
        bool found =false;
        // the shapes are children of the pan, not of nparent: the old search never found them and every new shape was "interpolateShape1"
//        foreach (QObject* widget, nparent->children()) {
//            nLine *line=qobject_cast<nLine *>(widget);
//            if (line && line->parent()==this) {
//                qDebug() << line->toolTip();
//                if (line->toolTip()==tooltipStr) {
//                    found=true;
//                }
//            }
//        }
        for (auto &it : my_shapes) {
            if (it.second->toolTip()==tooltipStr) found=true;
        }
        if (!found) {
            addShape(tooltipStr);
            break;
        }
    }
}

QList<std::pair<QString,QString>> Interferometry::scriptObjects() {
    QStringList names;
    for (auto &it : my_shapes) names << it.second->toolTip();
    names.sort(); // (my_shapes is ordered by the pointer of the button)
    QList<std::pair<QString,QString>> ret;
    for (auto &name : names) ret.append({name, "addShape("+nRecorder::quoted(name)+")"});
    return ret;
}

void Interferometry::addShape(QString name){
    nLine *my_l=new nLine(this,0);
    QPolygonF poly;
    if (my_shapes.size()==0){
        poly << QPointF(50,50) << QPointF(50,150) << QPointF(150,150) << QPointF(150,50);
    } else {
        // getPoints is relative to the line, setPoints takes scene coordinates (the copy was moved by -origin)
        nLine *first=my_shapes.begin()->second;
        poly=first->mapToScene(first->getPoints());
    }
    my_l->setPoints(poly);
    my_l->changeToolTip(name);
    my_l->toggleClosedLine(true);
    QToolButton *my_b=new QToolButton(this);
    my_b->setIcon(QIcon(":icons/region"));
    my_b->setToolTip(name+my_b->toolTip());
    my_shapes[my_b]=my_l;
    shapes->layout()->addWidget(my_b);

    connect(my_l, &nLine::destroyed, this, &Interferometry::removeShape);
    connect(my_b, &QToolButton::released, my_l, &nLine::togglePadella);
}

void Interferometry::removeShape(QObject *obj){
    QToolButton *found=nullptr;
    for (std::map<QToolButton*,nLine*>::iterator it = my_shapes.begin(); it != my_shapes.end(); it++) {
        if ((*it).second==obj) {
            (*it).first->deleteLater();
            found=(*it).first;
        }
    }
    if (found) my_shapes.erase(my_shapes.find(found));
}

void Interferometry::doCutoff(){
    // triggered while the interpolation loop (doShape) or a wavelet (runThread) handles events: e.g. a spin box
    // being edited commits its value when runThread disables the pan (the chain after the wavelet uses it)
    if (inLoop || inRunThread) return;
    statusbar->showMessage("Cutoff");
    // the result of doShape when it did something (interpolation)
    nPhysD *image=useInterpolate->isChecked() ? getLocal("interpPhase_2piMask") : getLocal("phaseMask");
    if (nPhysExists(image)) {
        nPhysD *intNe= nullptr;
        if (useCropRegion->isChecked()) {
                QRect geom2=cropRegion->getRect(image);
                nPhysD datamatrix = image->sub(geom2);
                intNe=new nPhysD(datamatrix);
        } else {
            intNe = new nPhysD(*image);
        }
        intNe->reset_display();
        if (display99->isChecked()) {
            physMath::cutoff(*intNe,physMath::getColorPrecentPixels(*intNe,99));
        }
        bool ok1,ok2;
        double mini=locale().toDouble(cutoffMin->text(),&ok1);
        double maxi=locale().toDouble(cutoffMax->text(),&ok2);
        if (!ok1) mini=intNe->get_min();
        if (!ok2) maxi=intNe->get_max();
        if (ok1||ok2) {
            physMath::cutoff(*intNe,mini,maxi);
            intNe->reset_display();

            // (no effect: replacePhys moves the prop of intNe, with its display_range, over the old image)
            // if (nPhysExists(getLocal("interpPhase_2piMaskCutoff"))) {
            //     getLocal("interpPhase_2piMaskCutoff")->prop["display_range"]=intNe->get_min_max();
            //     getLocal("interpPhase_2piMaskCutoff")->reset_display();
            // }
        }
        intNe->TscanBrightness();
        // its own colour range (the one of the phase came with the copies: the colour bar did not match the data)
        intNe->prop.erase("display_range");
        // after physMath::cutoff, which renames it "IntensityCutoff" (the pan finds its results by name)
        intNe->setShortName("interpPhase_2piMaskCutoff");
        localPhys["interpPhase_2piMaskCutoff"]=replacePhys(intNe,getLocal("interpPhase_2piMaskCutoff"),true);
    }
    statusbar->clearMessage();
}

//////////////////////////////////////////////////////////

void Interferometry::loadSettings(QSettings &settings){

    // delete the current shapes: their destroyed() signal calls removeShape, which erases them from my_shapes
    std::vector<nLine*> oldShapes;
    for (auto &it : my_shapes) {
        oldShapes.push_back(it.second);
    }
    for (auto &line : oldShapes) {
        delete line;
    }

    QStringList names=settings.value("interpolateShape").toStringList();
    foreach (QString name, names) {
        bool found=false;
//        foreach (QObject* widget, nparent->children()) {
//            nLine *line=qobject_cast<nLine *>(widget);
//            if (line && line->parent()==this) {
//                if (line->toolTip()==name) found=true;
//            }
//        }
        for (auto &it : my_shapes) {
            if (it.second->toolTip()==name) found=true; // sessions saved with duplicated names: one shape per name
        }
        if (!found) addShape(name);
    }

    settings.beginGroup("localPhys");
    std::set<std::string> foundById; // (the names below must not replace them)
    foreach (const QString &childKey, settings.childKeys()) {
        QStringList qstr = settings.value(childKey).toStringList();
        // short name, long name, id: by id (unique); by the names (not unique) for the sessions saved before the ids
        nPhysD *byId = qstr.size()>2 ? nparent->getBufferById(qstr.at(2)) : nullptr;
        if (byId) {
            localPhys[childKey.toStdString()]=byId;
            foundById.insert(childKey.toStdString());
        } else if (qstr.size()>=2) {
            std::string str0=qstr.at(0).toStdString();
            std::string str1=qstr.at(1).toStdString();
            for(auto & img : nparent->getBufferList()) {
                if (img->getShortName() == str0 && img->getName() == str1) {
                    localPhys[childKey.toStdString()]=img;
                }
            }
        }
    }
    settings.endGroup();

    nGenericPan::loadSettings(settings);

    // log lambda was one for both images (sessions and preferences saved before it was per image)
    if (settings.contains("logLambda") && !settings.contains("logLambda"+panName()+"0")) {
        for (auto &ui : my_image) ui.logLambda->setChecked(settings.value("logLambda").toBool());
    }

    for (const auto& one : property("NeuSave-localPhysNames").toStringList()) {
        std::string onestring=one.toStdString();
        if (foundById.count(onestring)) continue;
        for (const auto& img: nparent->getBufferList()) {
            if (img->getShortName() == onestring) {
                localPhys[onestring]=img;
            }
        }
    }
}

void Interferometry::saveSettings(QSettings &settings){
    QStringList names;
    for (std::map<QToolButton*,nLine*>::iterator it = my_shapes.begin(); it != my_shapes.end(); it++) {
        names.append((*it).second->toolTip());
    }
    settings.setValue("interpolateShape", names);

    settings.beginGroup("localPhys");
    for(std::map<std::string, nPhysD *>::iterator itr = localPhys.begin(); itr != localPhys.end(); ++itr) {
        //        qDebug() << itr->first;
        if (itr->second && nPhysExists(itr->second)) {
            QStringList value;
            value << QString::fromStdString(itr->second->getShortName()) << QString::fromStdString(itr->second->getName())
                  << QString::fromStdString(itr->second->getId());
            settings.setValue(QString::fromStdString(itr->first), value);
            DEBUG(itr->first << " " <<  nparent->indexOf(itr->second));
        }
    }
    settings.endGroup();

    QStringList localPhysNames;
    for (const auto& one : localPhys) {
        if (one.second && nPhysExists(one.second)) localPhysNames.append(QString::fromStdString(one.first)); // (not the null entries)
    }
    setProperty("NeuSave-localPhysNames",localPhysNames);

    nGenericPan::saveSettings(settings);
}



