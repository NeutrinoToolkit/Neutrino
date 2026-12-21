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
 *    You should have received a co py of the GNU Lesser General Public License
 *    along with neutrino.  If not, see <http://www.gnu.org/licenses/>.
 *
 *    Contact Information:
 *	Alessandro Flacco <alessandro.flacco@polytechnique.edu>
 *	Tommaso Vinci <tommaso.vinci@polytechnique.edu>
 *
 */
#include "MUSE.h"
#include <QtGui>

#include "neutrino.h"
#include "nPhysFormats.h"
#include "fitsio.h"
#include <memory>

#define HDF5_MAX_NAME 2048

MUSE::MUSE(neutrino *nnparent) : nGenericPan(nnparent),
	my_offset(0,0),
	my_offset_val(0,0),
	my_scale(1,1),
	cubeSlice(nullptr),
	meanSlice(nullptr),
	wavelen(0,1)
{
	setupUi(this);

    my_point =  new nPoint(nparent);

	connect(horizontalScrollBar, &QScrollBar::valueChanged, this, &MUSE::horzScrollBarChanged);
	connect(plot->xAxis, qOverload<const QCPRange &>(&QCPAxis::rangeChanged), this, &MUSE::xAxisChanged);

	connect(radius, &QSpinBox::valueChanged, this, &MUSE::updateLastPoint);

	connect(slices, &QSpinBox::valueChanged, this, &MUSE::showImagePlane);
	connect(slicesSlider, &QSlider::valueChanged, this, &MUSE::showImagePlane);

	connect(plot, &nCustomPlotMouseX2Y::mouseDoubleClick, this, &MUSE::plotClick);

	connect(new QShortcut(QKeySequence(Qt::Key_S),this), &QShortcut::activated, this, &MUSE::on_actionExportTxt_triggered);

	setProperty("NeuSave-fileMUSE","myfile.fits");
	plot->addGraph(plot->xAxis, plot->yAxis2);
	plot->addGraph(plot->xAxis, plot->yAxis);

	toolBar->addWidget(percent);
	toolBar->addWidget(radius);
	toolBar->addWidget(restLambda);
	toolBar->addWidget(lambdaz);

	setProperty("NeuSave-MUSEprefix","spec_");
	setProperty("NeuSave-MUSEdir",QStandardPaths::writableLocation(QStandardPaths::DocumentsLocation));
	qDebug() << property("NeuSave-MUSEdir");
	setProperty("NeuSave-interval",100);
	connect(&my_timer, &QTimer::timeout, this, &MUSE::nextPlane);

    connect(nparent->my_view, &nView::keypressed, this, &MUSE::keyPressEvent);
    connect(nparent, &neutrino::physDel, this, &MUSE::forgetPhys);

	show();
	my_timer.setInterval(property("NeuSave-interval").toInt());
	on_actionMode_toggled();

    QShortcut *openFile = new QShortcut(QKeySequence(Qt::Key_O),this);
    connect(openFile, &QShortcut::activated, this, &MUSE::loadCube);

	// loadCube();
    // asks for a file, unless neutrino gives one (openFile is called just after the constructor)
    QTimer::singleShot(0, this, [this]() { if (!fileGiven) loadCube(); });
}

void MUSE::on_actionMovie_triggered() {
	DEBUG("here");
	if (actionMovie->isChecked()) {
		my_timer.start();
	} else {
		my_timer.stop();
	}
}

void MUSE::nextPlane(){
	DEBUG("here" << slices->value());

	slices->setValue((slices->value()+1)%(slices->maximum()+1));
}

// an image we created was closed by the user
void MUSE::forgetPhys(nPhysD *buf) {
    if (buf==cubeSlice) cubeSlice=nullptr;
    if (buf==meanSlice) meanSlice=nullptr;
}

void MUSE::on_percent_valueChanged(double val) {
    if (meanSlice) meanSlice->prop["display_range"] = physMath::getColorPrecentPixels(*meanSlice,val);
    if (cubeSlice) cubeSlice->prop["display_range"] = physMath::getColorPrecentPixels(*cubeSlice,val);
    nparent->showPhys();
}


void MUSE::horzScrollBarChanged(int value)
{
	if (qAbs(plot->xAxis->range().center()) > 0.01)
	{
		plot->xAxis->setRange(value, plot->xAxis->range().size(), Qt::AlignCenter);
		plot->replot();
	}
}

void MUSE::xAxisChanged(QCPRange range)
{
	// the scroll bar follows the axis without moving it again (with the default range 0..99 it re-centred the axis on 99)
	const QSignalBlocker block(horizontalScrollBar);
	horizontalScrollBar->setValue(qRound(range.center()));
	horizontalScrollBar->setPageStep(qRound(range.size()));
}


void MUSE::on_actionMean_triggered() {
	if (actionMean->isChecked()) {
		nparent->showPhys(meanSlice);
	} else {
		nparent->showPhys(cubeSlice);
	}
}

void MUSE::on_actionExportTxt_triggered() {
	qDebug() << sender();
	QString prefix=property("NeuSave-MUSEprefix").toString();
	QDir dirName(property("NeuSave-MUSEdir").toString());
	qDebug() << dirName;
	if (sender() && sender()->objectName()=="actionExportTxt") {
		bool ok;
		QString dirNamestr = QFileDialog::getExistingDirectory(this,tr("Spectra dir"),dirName.path());
		if (QFileInfo(dirNamestr).isDir()) {
			setProperty("NeuSave-MUSEdir",dirNamestr);
			dirName.setPath(dirNamestr);
		} else {
			statusbar->showMessage("Cannot change to dir "+ dirNamestr+ ". Using"+ dirName.path());
		}

		QString text = QInputDialog::getText(this, tr("Prefix"),tr("Spectrum File prefix:"), QLineEdit::Normal, prefix, &ok);
		if (ok) {
			setProperty("NeuSave-MUSEprefix",text);
			prefix=text;
		} else {
			return;
		}
	}

	int max_len=cubeSlice?log10(std::max(cubeSlice->getW(),cubeSlice->getH()))+1:5;
	QString fname(prefix+QString("%1_%2.txt").arg(lastpoint.x(), max_len, 10, QLatin1Char('0')).arg(lastpoint.y(), max_len, 10, QLatin1Char('0')));
	QFile t(dirName.filePath(fname));
	qDebug() << fname<<    t.fileName();
	if (t.open(QIODevice::WriteOnly| QIODevice::Text)) {
		QTextStream out(&t);
		QLocale loc("C");
        out << "# ( " << loc.toString(lastpoint.x()) << " , " << loc.toString(lastpoint.y()) << " ) " << Qt::endl;
        out << "# r = " << radius->value() << " px. Tot pixels: (2r+1)^2 = " << pow(radius->value()*2+1,2) << Qt::endl;
        out << "# " << plot->graph(1)->name() << Qt::endl;
		for (int xx=0; xx< xvals.size(); xx++) {
            out << loc.toString(xvals[xx],'g',6) << " "<< loc.toString(yvals[xx],'g',6) << " "<< loc.toString(ymean[xx],'g',6) << Qt::endl;
		}
		t.close();
	}
}

void MUSE::keyPressEvent (QKeyEvent *e) {
	int delta = (e->modifiers() & Qt::ShiftModifier) ? 10 : 1;
	switch (e->key()) {
		case Qt::Key_Left: {
			int n=slices->maximum()+1;
			slices->setValue(((slices->value()-delta)%n+n)%n);
			break;
		}
		case Qt::Key_Right: {
			int n=slices->maximum()+1;
			slices->setValue((slices->value()+delta)%n);
			break;
		}
		case Qt::Key_S:
			on_actionExportTxt_triggered();
			break;
		case Qt::Key_Space:
		case Qt::Key_P:
			actionMovie->trigger();
			break;
		case Qt::Key_Plus:
			if (my_timer.interval()>=50)
				my_timer.setInterval(my_timer.interval()-50);
			setProperty("NeuSave-interval",my_timer.interval());
			break;
		case Qt::Key_Minus:
			my_timer.setInterval(my_timer.interval()+50);
			setProperty("NeuSave-interval",my_timer.interval());
			break;
		default:
			break;
	}
}

void MUSE::plotClick(QMouseEvent* e) {
	QPointF my_pos(plot->xAxis->pixelToCoord(e->pos().x()),plot->yAxis->pixelToCoord(e->pos().y()));
	if (my_pos.x()>plot->xAxis->range().lower && my_pos.x()<plot->xAxis->range().upper  && my_pos.y()>plot->yAxis->range().lower && my_pos.y()<plot->yAxis->range().upper ) {
        int nslice=qRound((my_pos.x()-wavelen.first())/wavelen.second());
        qDebug() << my_pos << nslice;
        showImagePlane(nslice);
	}
}


// FITS pixel (1-based, pixel centres on integers) -> RA, Dec in degrees, gnomonic projection (TAN) as in
// Calabretta & Greisen 2002 (checked against astropy); linear when the header has no TAN celestial axes
QPointF MUSE::pixToWorld(QPointF p) const {
	const double dx=p.x()-my_offset.x(), dy=p.y()-my_offset.y();
	if (!my_tan) {
		return QPointF(dx*my_scale.x()+my_offset_val.x(), dy*my_scale.y()+my_offset_val.y());
	}
	const double deg=M_PI/180.0;
	// intermediate world coordinates (radians on the projection plane)
	const double X=(my_cd[0][0]*dx+my_cd[0][1]*dy)*deg;
	const double Y=(my_cd[1][0]*dx+my_cd[1][1]*dy)*deg;
	const double a0=my_offset_val.x()*deg, d0=my_offset_val.y()*deg;
	const double den=cos(d0)-Y*sin(d0);
	double ra=(a0+atan2(X,den))/deg;
	const double dec=atan2(sin(d0)+Y*cos(d0), std::hypot(X,den))/deg;
	ra=fmod(ra,360.0);
	if (ra<0) ra+=360.0;
	return QPointF(ra,dec);
}

void MUSE::updateLastPoint() {
	doSpectrum(lastpoint);
}

void MUSE::doSpectrum(QPointF point) {

	// QPoint pFloor(floor(point.x())+1.0,floor(point.y())+1.0);
	// FITS pixel (1-based); the images are shown flipped (FITS row 1 at the bottom, north up)
	const int Hfits = cubesize.size()==3 ? int(cubesize[1]) : 0;
	QPoint pFloor(floor(point.x())+1.0, Hfits>0 ? Hfits-floor(point.y()) : floor(point.y())+1.0);
    qDebug() << pFloor;
    my_point->setPoint(point);

	// double prealx=(pFloor.x()-my_offset.x())*my_scale.x()+my_offset_val.x();
	// double prealy=(pFloor.y()-my_offset.y())*my_scale.y()+my_offset_val.y();
	//
	// QPointF preal=QPointF(prealx,prealy);
	// (linear: RA wrong by the 1/cos(Dec) of the projection, 4" on a MUSE cutout at Dec -28)
	QPointF preal=pixToWorld(pFloor);

	//    qDebug() << toNum(pFloor) << toNum(my_offset) << toNum(my_scale) << toNum(my_offset_val) << toNum(preal);

	// if (cubesize.size()==3 && point.x()>0 && point.y()>0 &&  point.x()*point.y() < cubesize[0]*cubesize[1]) {
	if (cubesize.size()==3 && point.x()>=0 && point.y()>=0 && point.x()<cubesize[0] && point.y()<cubesize[1]) {
		lastpoint=pFloor;
		// vec2i p(point.x(),point.y());
		const int W=cubesize[0], H=cubesize[1], N=cubesize[2];
		vec2i p(point.x(),H-1-int(point.y())); // row of the cube (the image is flipped)
		const size_t surf=size_t(W)*H;
		const int r=radius->value();
		const int x0=std::max(0,p.x()-r), x1=std::min(W-1,p.x()+r);
		const int y0=std::max(0,p.y()-r), y1=std::min(H-1,p.y()+r);
#pragma omp parallel for
		for (int zz=0; zz<N; zz++) {
			double sum=0;
			for (int yy=y0; yy<=y1; yy++) {
				for (int xx=x0; xx<=x1; xx++) {
					sum+=cubevect[xx+size_t(yy)*W+zz*surf];
				}
			}
			yvals[zz]=sum;
		}
		plot->graph(1)->setData(xvals,yvals,true);
        QString spec_name("("+locale().toString(pFloor.x())+","+locale().toString(pFloor.y())+ ") Ra:" + locale().toString(preal.x(),'g',8)+" Dec:" +locale().toString(preal.y(),'g',8));
		plot->graph(1)->setName(spec_name);
		plot->setTitle(spec_name);
		plot->replot();
	}
}

void MUSE::showImagePlane(int z) {
	qDebug() << z;
	disconnect(slices, &QSpinBox::valueChanged, this, &MUSE::showImagePlane);
	disconnect(slicesSlider, &QSlider::valueChanged, this, &MUSE::showImagePlane);
	slices->setValue(z);
	slicesSlider->setValue(z);
	if (cubesize.size()==3 && z>=0 && z < (int)cubesize[2]) {
        nPhysD *my_phys=new nPhysD(cubesize[0],cubesize[1],0.0,locale().toString(z).toStdString());
		my_phys->prop=cube_prop;

		int offset=z*my_phys->getSurf();
// #pragma omp parallel for
// 		for (unsigned int k=0; k < my_phys->getSurf(); k++) {
// 			my_phys->Timg_buffer[k]+=cubevect[offset+k];
// 		}
		// flipped vertically: FITS row 1 is the bottom of the image (north up)
		const int W=cubesize[0], H=cubesize[1];
#pragma omp parallel for
		for (int yy=0; yy<H; yy++) {
			for (int xx=0; xx<W; xx++) {
				my_phys->Timg_buffer[size_t(yy)*W+xx]+=cubevect[offset+size_t(H-1-yy)*W+xx];
			}
		}
		my_phys->TscanBrightness();

        my_phys->prop["display_range"]=physMath::getColorPrecentPixels(*my_phys,percent->value());

		if (cubeSlice) {
			cubeSlice->prop["display_range"]=my_phys->prop["display_range"];
		} else {
			cube_prop["display_range"]=my_phys->prop["display_range"];
		}
		cubeSlice=replacePhys(my_phys,cubeSlice);
		plot->setMousePosition(xvals[z]);
		setstatusbar();
	}
	connect(slices, &QSpinBox::valueChanged, this, &MUSE::showImagePlane);
	connect(slicesSlider, &QSlider::valueChanged, this, &MUSE::showImagePlane);
}

void MUSE::on_restLambda_valueChanged(double) {
	setstatusbar();
}

void MUSE::setstatusbar() {
	if (xvals.size()>slices->value()) {
		double lambda=xvals[slices->value()];
		double redshift=lambda/restLambda->value()-1.0;
        lambdaz->setText(tr("\xce\xbb") + ":" + locale().toString(lambda) + " z=" + locale().toString(redshift));
	}
}

void MUSE::on_actionMode_toggled() {
	if (actionMode->isChecked()) {
        disconnect(nparent->my_view, &nView::mouseposition, this, &MUSE::doSpectrum);
        connect(nparent->my_view, &nView::mousePressEvent_sig, this, &MUSE::doSpectrum);
        my_point->show();
    } else {
        disconnect(nparent->my_view, &nView::mousePressEvent_sig, this, &MUSE::doSpectrum);
        connect(nparent->my_view, &nView::mouseposition, this, &MUSE::doSpectrum);
        my_point->hide();
	}
}

QVariant MUSE::extractData(QString key, QStringList values) {
	key=key.leftJustified(8,' ',true);
	QVariant retval;
	for(auto &my_str: values) {
		qDebug() << "\t " << my_str;
        QStringList wavelist1(QString(my_str).split("=",Qt::SkipEmptyParts));
		if (wavelist1.size()>1) {
			qDebug() << "here" << wavelist1.first();
			if(wavelist1.first()==key) {
                QStringList wavelist2(wavelist1.at(1).split(' ',Qt::SkipEmptyParts));
				qDebug() << wavelist2;
				if (wavelist2.size()>1) {
					bool ok;
					QVariant val=wavelist2.first().toDouble(&ok);
					if (ok) {
						retval=QVariant::fromValue(val);
					} else {
						retval=wavelist2.first();
					}
				} else {
					retval=wavelist1.at(1);
				}
			}
		}
	}
	return retval;
}

bool MUSE::canOpen(const QString &fname) {
    fitsfile *fptr=nullptr;
    int status=0;
    if (fits_open_file(&fptr, QFile::encodeName(fname).constData(), READONLY, &status)) {
        fits_clear_errmsg();
        return false;
    }
    bool found=false;
    while (!status && !found) {
        int hdutype=0, naxis=0;
        fits_get_hdu_type(fptr, &hdutype, &status);
        if (hdutype==IMAGE_HDU) fits_get_img_dim(fptr, &naxis, &status);
        found = !status && naxis==3;
        if (!found) fits_movrel_hdu(fptr, 1, nullptr, &status); // END_OF_FILE after the last one
    }
    status=0;
    fits_close_file(fptr, &status);
    fits_clear_errmsg();
    return found;
}

void MUSE::loadCube() {
    QString fname=QFileDialog::getOpenFileName(this,tr("Open MUSE file"),property("NeuSave-fileMUSE").toString(),tr("MUSE Cube")+QString(" (*.fits);;")+tr("Any file")+QString(" (*)"));
    if (!fname.isEmpty()) openFile(fname);
}

void MUSE::openFile(QString fname) {
    fileGiven=true;
    try {
        openCube(fname);
    } catch (std::exception &e) {
        nCore::self()->showException(e.what());
    }
}

// void MUSE::loadCube() {
void MUSE::openCube(QString fname) {
    if (!fname.isEmpty()) {
        setProperty("NeuSave-fileMUSE", fname);


		fitsfile *fptr;
		char card[FLEN_CARD];
		int status = 0, ii;

        fits_open_file(&fptr, QFile::encodeName(fname).constData(), READONLY, &status);
        if (physFormat::fits_check_error(status)) return;
        // closed on every way out of this block
        std::unique_ptr<fitsfile, void(*)(fitsfile*)> fileCloser(fptr, [](fitsfile *f) { int st=0; fits_close_file(f, &st); });
        cube_prop=phys_properties(); // headers of a previous file
		int bitpix;
		int anaxis;

		fits_is_compressed_image(fptr, &status);
        if (physFormat::fits_check_error(status)) return;

		int hdupos=0;
		fits_get_hdu_num(fptr, &hdupos);
        if (physFormat::fits_check_error(status)) return;
		DEBUG(hdupos);

		for (; !status; hdupos++)  {


			int hdutype;
			fits_get_hdu_type(fptr, &hdutype, &status);
            if (physFormat::fits_check_error(status)) return;

			// tables (e.g. the catalogues of MUSE source files) are not images: the image calls fail on them
			if (hdutype != IMAGE_HDU) {
				fits_movrel_hdu(fptr, 1, nullptr, &status);
				if (status == END_OF_FILE) {
					status=0;
					break;
				}
				if (physFormat::fits_check_error(status)) return;
				continue;
			}

			if (hdutype == IMAGE_HDU) {
                std::array<long,9> naxes={{1, 1, 1, 1, 1, 1, 1, 1, 1}};
				int naxis = 0;
				fits_get_img_param(fptr, 9, &bitpix, &naxis, &naxes[0], &status);
				DEBUG("IMAGE_HDU " << naxis);
				for (ii = 0; ii < 9; ii++) {
					DEBUG(ii << " " << naxes[ii]);
				}
			}

			fits_get_img_type(fptr,&bitpix,&status);

			fits_get_img_dim(fptr,&anaxis,&status);

			int nkeys;
            fits_get_hdrspace(fptr, &nkeys, nullptr, &status);

			QStringList desc;
			for (ii = 1; ii <= nkeys; ii++)  {
				fits_read_record(fptr, ii, card, &status);
                if (physFormat::fits_check_error(status)) return;
				desc << QString(card);

			}
			std::stringstream ss;
			ss << "fits-header" << std::setfill('0') << std::setw(2) << hdupos;
			cube_prop[ss.str()]=desc.join('\n').toStdString();
			DEBUG("Fits header:\n" << cube_prop[ss.str()]);

			bool ok1,ok2;
			double val_dbl1,val_dbl2;
			val_dbl1=extractData("CRVAL3",desc).toDouble(&ok1);
			val_dbl2=extractData("CD3_3",desc).toDouble(&ok2);
			if(ok1 && ok2) {
				wavelen.set_first(val_dbl1);
				wavelen.set_second(val_dbl2);
				DEBUG("wavelen " << wavelen);
			}

			my_tan=false; // the celestial coordinates of this HDU only
			QString val_str1=extractData("CTYPE1",desc).toString();
			QString val_str2=extractData("CTYPE2",desc).toString();
			qDebug() << val_str1 << val_str2;
			if (val_str1=="'RA---TAN'" && val_str2=="'DEC--TAN'") {
				DEBUG("here ");
				val_dbl1=extractData("CRPIX1",desc).toDouble(&ok1);
				val_dbl2=extractData("CRPIX2",desc).toDouble(&ok2);
				if(ok1 && ok2) {
					qDebug() << "CRPIX1" << val_dbl1 << val_dbl2;
					my_offset=QPointF(val_dbl1,val_dbl2);
				}
				// val_dbl1=extractData("CD1_2",desc).toDouble(&ok1);
				// val_dbl2=extractData("CD2_1",desc).toDouble(&ok2);
				// if(ok1 && ok2 && val_dbl1==0 && val_dbl2==0) {
				// 	val_dbl1=extractData("CD1_1",desc).toDouble(&ok1);
				// 	val_dbl2=extractData("CD2_2",desc).toDouble(&ok2);
				// 	if(ok1 && ok2) {
				// 		qDebug() << "CD1_1" << val_dbl1 << val_dbl2;
				// 		my_scale=QPointF(val_dbl1,val_dbl2);
				// 	}
				// }
				// full CD matrix (CD1_2 and CD2_1 are 0 when missing)
				val_dbl1=extractData("CD1_1",desc).toDouble(&ok1);
				val_dbl2=extractData("CD2_2",desc).toDouble(&ok2);
				if(ok1 && ok2) {
					my_scale=QPointF(val_dbl1,val_dbl2);
					my_cd[0][0]=val_dbl1;
					my_cd[1][1]=val_dbl2;
					bool ok;
					double val=extractData("CD1_2",desc).toDouble(&ok);
					my_cd[0][1]= ok ? val : 0.0;
					val=extractData("CD2_1",desc).toDouble(&ok);
					my_cd[1][0]= ok ? val : 0.0;
					my_tan=true;
				}
				val_dbl1=extractData("CRVAL1",desc).toDouble(&ok1);
				val_dbl2=extractData("CRVAL2",desc).toDouble(&ok2);
				if(ok1 && ok2) {
					qDebug() << "CRVAL1" << val_dbl1 << val_dbl2;
					my_offset_val=QPointF(val_dbl1,val_dbl2);
				}
			}



			std::vector<long> axissize(anaxis,0),fpixel(anaxis,1);

			fits_get_img_size(fptr,anaxis,&axissize[0],&status);
            if (physFormat::fits_check_error(status)) return;

			unsigned long totalsize=1;
			for(int i=0; i<anaxis; i++) {
				totalsize*=axissize[i];
			}
			DEBUG("totalsize " << totalsize);

			if (anaxis==3) {
                int ret = QMessageBox::information(
							this, tr("MUSE"),
                            tr("Found data cube") + QLocale().toString(hdupos) +" : "+QLocale().toString((long long int)(axissize[0]))+"x"+QLocale().toString((long long int)(axissize[1]))+"x"+QLocale().toString((long long int)(axissize[2]))+"\n"+tr("Open it?"),
						QMessageBox::Yes | QMessageBox::No, QMessageBox::Yes);
				if (ret==QMessageBox::Yes) {
					QProgressDialog progress("Reading Cube", "Cancel", 0, 3, this);
					progress.setCancelButton(0);
					progress.setWindowModality(Qt::WindowModal);
					progress.setValue(progress.value()+1);
					progress.show();
					QApplication::processEvents();

					cubevect.resize(totalsize);
					cubesize.resize(anaxis);
                    fits_read_pix(fptr, TDOUBLE, &fpixel[0], totalsize, nullptr, (void *)&cubevect[0], nullptr, &status);
                    if (physFormat::fits_check_error(status)) {
                        cubevect.clear();
                        cubesize.clear();
                        return;
                    }
					DEBUG("got a cube : " << totalsize << " = " << axissize[0] << " x " << axissize[1] << " x " << axissize[2]);
					for(int i=0; i<anaxis; i++) {
						cubesize[i]=axissize[i];
					}

					progress.setLabelText("Mean spectrum");
					progress.setValue(progress.value()+1);
					QApplication::processEvents();

					xvals.resize(cubesize[2]);
					yvals.resize(cubesize[2]);
					ymean.resize(cubesize[2]);
					for (int zz=0; zz< xvals.size(); zz++) {
						xvals[zz]=wavelen.first()+zz*wavelen.second();
						ymean[zz]=0;
					}
					const size_t surf=size_t(cubesize[0])*cubesize[1];
#pragma omp parallel for
					for (int zz=0; zz<(int)cubesize[2]; zz++) {
						double sum=0;
						size_t n=0;
						for (size_t k=0; k<surf; k++) {
							double val=cubevect[zz*surf+k];
							if (std::isfinite(val)) {
								sum+=val;
								n++;
							}
						}
						ymean[zz]=sum/n; // NaN for an empty plane
					}

					progress.setLabelText("Mean image");
					progress.setValue(progress.value()+1);
					QApplication::processEvents();
					if (meanSlice) nparent->removePhys(meanSlice);
					meanSlice=new nPhysD(cubesize[0],cubesize[1],0.0,"mean slice");
					nPhysImageF<int> my_num(cubesize[0],cubesize[1],0,"number");

					meanSlice->prop=cube_prop;

					const int W=cubesize[0], H=cubesize[1], N=cubesize[2];
#pragma omp parallel for
					for (int yy=0; yy<H; yy++) {
						for (int l=0; l<N; l++) {
							// const double *row=&cubevect[l*surf+size_t(yy)*W];
							const double *row=&cubevect[l*surf+size_t(H-1-yy)*W]; // flipped: north up
							for (int xx=0; xx<W; xx++) {
								if (std::isfinite(row[xx])) {
									meanSlice->Timg_buffer[size_t(yy)*W+xx]+=row[xx];
									my_num.Timg_buffer[size_t(yy)*W+xx]++;
								}
							}
						}
					}
#pragma omp parallel for
					for (int k=0; k < (int)surf; k++) {
						meanSlice->Timg_buffer[k]/=my_num.Timg_buffer[k];
					}

					meanSlice->TscanBrightness();
                    meanSlice->prop["display_range"]=physMath::getColorPrecentPixels(*meanSlice,percent->value());
					addShowPhys(meanSlice);

					plot->graph(0)->setName("Mean spectrum");
					plot->graph(0)->setData(xvals,ymean,true);

					// scroll bar over the wavelengths of the cube (it was left at 0..99)
					if (xvals.size()>0) {
						const QSignalBlocker block(horizontalScrollBar);
						horizontalScrollBar->setRange(qFloor(std::min(xvals.first(),xvals.last())), qCeil(std::max(xvals.first(),xvals.last())));
					}
					plot->rescaleAxes();
					plot->replot();

					slices->setMaximum(axissize[2]-1);
					slicesSlider->setMaximum(axissize[2]-1);

					showImagePlane(slices->value());
					break;
				}
			}

            fits_movrel_hdu(fptr, 1, nullptr, &status);  /* try to move to next HDU */

			if (status == END_OF_FILE) {
				status=0;
				break;
			}

            if (physFormat::fits_check_error(status)) {
				return;
			}
		}

        physFormat::fits_check_error(status);

		DEBUG("out of here");
	}
}

//void MUSE::on_actionFFT_triggered() {

//    QProgressDialog progress("Copy data", "Cancel", 0, 5, this);
//    progress.setCancelButton(0);
//    progress.setWindowModality(Qt::WindowModal);
//    progress.show();
//    progress.setValue(progress.value()+1);
//    QApplication::processEvents();


//    int nx=cubesize[0];
//    int ny=cubesize[1];
//    int nz=cubesize[2];

//    int surf=nx*ny;

//    if (cubesize.size()==3) {
//        std::vector<double> cube(cubevect.size(),0);
//#pragma omp parallel for
//        for (size_t i=0; i< cubevect.size(); i++) {
//            if (std::isfinite(cubevect[i])) {
//                cube[i]=cubevect[i];
//            } else {
//                int kk=i/surf;
//                if (std::isfinite(ymean[kk]))
//                    cube[i]=ymean[kk];
//            }

//        }
//        int surf=nz*ny;
//        int fftSize=surf*(nx/2+1);

//        fftw_complex *cubeFFT = fftw_alloc_complex(fftSize);

//        fftw_plan forw_blur = fftw_plan_dft_r2c_3d(nz, ny, nx, &cube[0], cubeFFT, FFTW_ESTIMATE);
//        fftw_plan back_blur = fftw_plan_dft_c2r_3d(nz, ny, nx, cubeFFT, &cube[0], FFTW_ESTIMATE);

//        progress.setLabelText("FFT Forward");
//        progress.setValue(progress.value()+1);
//        QApplication::processEvents();
//        fftw_execute(forw_blur);

//        progress.setLabelText("Blur");
//        progress.setValue(progress.value()+1);
//        QApplication::processEvents();
//        double gx=1.0/pow(nx/(radius->value()+1),2);
//        double gy=1.0/pow(ny/(radius->value()+1),2);
//        double radiusLambda=4
//        double gz=1.0/pow(nz/(radiusLambda),2);

//#pragma omp parallel for collapse(3)
//        for (int ix = 0 ; ix < nx/2+1; ix++) {
//            for (int iy = 0 ; iy < ny; iy++) {
//                for (int iz = 0 ; iz < nz ; iz++) {
//                    int kx = ix;
//                    int ky = (iy<ny/2+1) ? iy : iy-ny;
//                    int kz = (iz<nz/2+1) ? iz : iz-nz;

//                    double blur=exp(-(pow(kz,2)*gz+pow(ky,2)*gy+pow(kx,2)*gx));
//                    int kk = ix+(nx/2+1)*(iy+ny*iz);
//                    cubeFFT[kk][0]*=blur;
//                    cubeFFT[kk][1]*=blur;
//                }
//            }
//        }
//        progress.setLabelText("Backward");
//        progress.setValue(progress.value()+1);
//        QApplication::processEvents();
//        fftw_execute(back_blur);

//        progress.setLabelText("Copy back");
//        qDebug() << progress.value();
//        progress.setValue(progress.value()+1);
//        QApplication::processEvents();
//        qDebug() << progress.value();

//#pragma omp parallel for
//        for (size_t i=0; i< cubevect.size(); i++) {
//            if (std::isfinite(cubevect[i])) {
//                cubevect[i]=cube[i]/cubevect.size();
//            }
//        }

//        fftw_destroy_plan(forw_blur);
//        fftw_destroy_plan(back_blur);
//        fftw_free(cubeFFT);

//        showImagePlane(slices->value());

//        statusbar->showMessage(locale().toString(progress.value()));

//    }
//}
