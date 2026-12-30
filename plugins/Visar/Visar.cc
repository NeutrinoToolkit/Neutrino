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
#include "Visar.h"
#include "VisarShots.h"
#include "nPhysHdf5.h"
#include <QScopedValueRollback>
#include "nCustomPlots.h"
#include "nPhysD.h"
#include "neutrino.h"

#include "ui_VisarSettings.h"
#include "ui_VisarVelocity.h"
#include <cmath>

VisarPhasePlot::VisarPhasePlot(QWidget* parent):
    nCustomPlotMouseX3Y(parent) {

    xAxis->setLabel(tr("Pixel"));
    yAxis->setLabel(tr("Fringeshift"));
    yAxis2->setLabel(tr("Intensity"));
    yAxis3->setLabel(tr("Contrast"));

    QPen pen;
    for (unsigned int k=0; k<2; k++) {
        QString my_type(k==0?"reference":"shot");
        QCPGraph* graph;
        graph = addGraph(xAxis, yAxis3);
        graph->setName("Contrast "+my_type);
        pen.setColor(yAxis3->labelColor());
        graph->setPen(pen);

        graph = addGraph(xAxis, yAxis2);
        graph->setName("Intensity "+my_type);
        pen.setColor(yAxis2->labelColor());
        graph->setPen(pen);

        graph = addGraph(xAxis, yAxis);
        graph->setName("Fringeshift "+my_type);
        pen.setColor(yAxis->labelColor());
        graph->setPen(pen);
    }
}

VisarPlot::VisarPlot(QWidget* parent):
    nCustomPlotMouseX3Y(parent) {
    xAxis->setLabel(tr("Time"));
    yAxis->setLabel(tr("Velocity"));
    yAxis2->setLabel(tr("Reflectivity"));
    yAxis3->setLabel(tr("Quality"));
}


nSOPPlot::nSOPPlot(QWidget* parent):
    nCustomPlotMouseX2Y(parent) {
    QCPGraph* graph;
    graph = addGraph(xAxis, yAxis);
    graph->setName("SOP");
    graph->setPen(QPen(yAxis->labelColor()));

    graph = addGraph(xAxis, yAxis2);
    graph->setName("SOP 1");
    graph->setPen(QPen(yAxis2->labelColor()));

    graph = addGraph(xAxis, yAxis2);
    graph->setName("SOP 2");
    graph->setPen(QPen(yAxis2->labelColor(),0.3));

}

Visar::Visar(neutrino *parent) : nGenericPan(parent)
{
    setupUi(this);

    //!START SOP stuff
    sopRect =  new nRect(this,1);
    sopRect->changeToolTip("SOP region");
    sopRect->setRect(QRectF(0,0,100,100));
    connect(sopRegion, &QAbstractButton::released, sopRect, &nRect::togglePadella);
    sopPlot->xAxis->setLabel(tr("Time"));
    sopPlot->yAxis->setLabel(tr("Counts"));
    sopPlot->yAxis2->setLabel(tr("Temperature"));

    toolBar->insertWidget(actionNext,comboShot);

    show();


    setProperty("NeuSave-alphagraph",50);


    for (int l=2+visars.size(); l<whichRefl->count();l++) {
        whichRefl->removeItem(l);
    }

    unsigned int kMax=1;
    if (property("NeuSave-numVisars").isValid()) {
        kMax=property("NeuSave-numVisars").toUInt();
    }
    for (unsigned int k=0; k<kMax; k++) {
        addVisar();
    }

    connect(actionDoWavelets, &QAction::triggered, this, qOverload<>(&Visar::doWave));
    connect(actionAddVisar, &QAction::triggered, this, &Visar::addVisar);
    connect(actionDelVisar, &QAction::triggered, this, &Visar::delVisarAsk);

    connect(actionSaveTxt, &QAction::triggered, this, &Visar::export_txt);
    connect(actionSaveTxtMultiple, &QAction::triggered, this, &Visar::export_txt_multiple);
    connect(actionCopy, &QAction::triggered, this, &Visar::export_clipboard);
    connect(actionCopyImage, &QAction::triggered, this, &Visar::copy_image);

    connect(etalon_thickness, &QDoubleSpinBox::valueChanged, this, &Visar::calculate_etalon);
    connect(etalon_dn_over_dlambda, &QDoubleSpinBox::valueChanged, this, &Visar::calculate_etalon);
    connect(etalon_n0, &QDoubleSpinBox::valueChanged, this, &Visar::calculate_etalon);
    connect(etalon_lambda, &QDoubleSpinBox::valueChanged, this, &Visar::calculate_etalon);

    connect(nparent, &neutrino::bufferChanged, this, &Visar::setObjectVisibility);
    // shot or reference modified (or replaced in place) by another plugin
    connect(nparent, &neutrino::physChanged, this, &Visar::imageChanged);

    connect(tabs, &QTabWidget::currentChanged, this, &Visar::tabChanged);
    connect(tabPhase, &QTabWidget::currentChanged, this, &Visar::tabChanged);
    connect(tabVelocity, &QTabWidget::currentChanged, this, &Visar::tabChanged);

    connect(sopRect, &nRect::sceneChanged, this, &Visar::updatePlotSOP);
    connect(sopRef, &QComboBox::currentIndexChanged, this, &Visar::updatePlotSOP);
    connect(sopShot, &QComboBox::currentIndexChanged, this, &Visar::updatePlotSOP);
    connect(sopTimeOffset, &QDoubleSpinBox::valueChanged, this, &Visar::updatePlotSOP);
    connect(sopOffset, &QDoubleSpinBox::valueChanged, this, &Visar::updatePlotSOP);
    connect(sopOrigin, &QSpinBox::valueChanged, this, &Visar::updatePlotSOP);
    connect(sopDirection, &QComboBox::currentIndexChanged, this, &Visar::updatePlotSOP);
    connect(sopCalibT0, &QDoubleSpinBox::valueChanged, this, &Visar::updatePlotSOP);
    connect(sopCalibA, &QDoubleSpinBox::valueChanged, this, &Visar::updatePlotSOP);
    connect(whichRefl, &QComboBox::currentIndexChanged, this, &Visar::updatePlotSOP);
    connect(enableSOP, &QCheckBox::toggled, this, &Visar::updatePlotSOP);

    connect(actionRefreshComboShot, &QAction::triggered, this, &Visar::fillComboShot);

    connect(plotVelocity, &VisarPlot::mouseMove, this, &Visar::mouseAtPlot);
    connect(sopPlot, &nSOPPlot::mouseMove, this, &Visar::mouseAtPlot);
    connect(sopScale, &QLineEdit::editingFinished, this, &Visar::sweepChangedSOP);
    connect(sopScaleType, &QComboBox::currentIndexChanged, this, &Visar::sweepChangedSOP);
    // the images of the SOP follow its calibration
    connect(sopCalibrateImages, &QCheckBox::toggled, this, &Visar::sweepToImageSOP);
    connect(sopScale, &QLineEdit::editingFinished, this, &Visar::sweepToImageSOP);
    connect(sopScaleType, &QComboBox::currentIndexChanged, this, &Visar::sweepToImageSOP);
    connect(sopOrigin, &QSpinBox::valueChanged, this, &Visar::sweepToImageSOP);
    connect(sopTimeOffset, &QDoubleSpinBox::valueChanged, this, &Visar::sweepToImageSOP);
    connect(sopDirection, &QComboBox::currentIndexChanged, this, &Visar::sweepToImageSOP);
    connect(physOriginSpace, &QSpinBox::valueChanged, this, &Visar::sweepToImageSOP);
    connect(magnification, &QDoubleSpinBox::valueChanged, this, &Visar::sweepToImageSOP);
    connect(sopRef, &QComboBox::currentIndexChanged, this, &Visar::sweepToImageSOP);
    connect(sopShot, &QComboBox::currentIndexChanged, this, &Visar::sweepToImageSOP);

    connect(comboShot, &QComboBox::currentTextChanged, this, &Visar::changeShot);

    connect(globDirRef, &QLineEdit::textChanged, this, &Visar::fillComboShot);
    connect(globDirShot, &QLineEdit::textChanged, this, &Visar::fillComboShot);
    connect(globRef, &QLineEdit::textChanged, this, &Visar::fillComboShot);
    connect(globShot, &QLineEdit::textChanged, this, &Visar::fillComboShot);
    connect(globRefresh, &QAbstractButton::released, this, [this]() { refreshGlob(-1); });

    loadDefaults();
    sweepChanged();
    calculate_etalon();
    calibrationReady=true; // from now on the images follow the calibration (opening Visar changes nothing)
}

Visar::~Visar() {
    // deleting a channel deletes its tab pages, and QTabWidget then emits currentChanged:
    // block that (nothing to recompute while closing) and keep visars consistent at every step
    const QSignalBlocker blockTabs(tabs), blockPhase(tabPhase), blockVelocity(tabVelocity), blockRefl(whichRefl);
    while (!visars.empty()) {
        std::unique_ptr<VisarChannel> ch=std::move(visars.back());
        visars.pop_back();
    }
}

void Visar::on_actionNext_triggered() {
    if(comboShot->isVisible()) {
        QStringList itemsInComboBox;
        for (int index = 0; index < comboShot->count(); index++)
            itemsInComboBox << comboShot->itemText(index);
        int nextpos=(comboShot->currentIndex()+1)%comboShot->count();
        comboShot->setCurrentIndex(nextpos);
    }
}

void Visar::on_actionPrevious_triggered() {
    if(comboShot->isVisible()) {
        QStringList itemsInComboBox;
        for (int index = 0; index < comboShot->count(); index++)
            itemsInComboBox << comboShot->itemText(index);
        int nextpos=(comboShot->currentIndex()+comboShot->count()-1)%comboShot->count();
        comboShot->setCurrentIndex(nextpos);
    }
}

// the reference and shot files of a VISAR (k>=0) or of the SOP (k<0): base directories, patterns, combos
struct ShotSource {
    QLineEdit *dirRef, *dirShot, *globRef, *globShot;
    QComboBox *ref, *shot;
    bool enabled;
};

ShotSource Visar::shotSource(int k) {
    if (k<0) return {globDirRef, globDirShot, globRef, globShot, sopRef, sopShot, enableSOP->isChecked()};
    Ui::VisarSettings *ui=visars[k]->settingsUi.get();
    return {ui->globDirRef, ui->globDirShot, ui->globRef, ui->globShot, ui->refImage, ui->shotImage,
            visars[k]->velocityUi->enableVisar->isChecked()};
}

// the shots of the list: those with a reference and a shot (runs without a reference are skipped), one entry for
// each shot file if there are several
void Visar::changeShot(QString label) {
    // not inside another one (it removes the images the first one is opening)
    if (changingShot) return;
    qlonglong num; int index;
    if (!VisarShots::parseLabel(label, num, index)) return;
    QScopedValueRollback<bool> rollback(changingShot, true);
    std::vector<int> sources;
    for (int k=0; k<(int)visars.size(); k++) sources.push_back(k);
    sources.push_back(-1);
    // the names of the images inside their files (e.g. /VISAR_2w/image[1] of an HDF5): the new ones are chosen by them
    QMap<QComboBox*,QString> names;
    QSet<nPhysD*> old_phys;
    for (int k : sources) {
        ShotSource src=shotSource(k);
        for (QComboBox *c : {src.ref, src.shot}) {
            if (nPhysD *phys=getPhysFromCombo(c)) {
                names[c]=QString::fromStdString(phys->getName());
                if (src.enabled) old_phys << phys;
            }
        }
    }
    for (auto &phys : old_phys) {
        nparent->removePhys(phys);
    }

    QMap<QString,QList<nPhysD*>> opened; // a file holding both the reference and the shot is opened once
    QStringList files, errors;
    for (int k : sources) {
        ShotSource src=shotSource(k);
        if (!src.enabled) continue;
        const auto refs=VisarShots::find(src.dirRef->text(), src.globRef->text());
        const auto shots=VisarShots::find(src.dirShot->text(), src.globShot->text());
        if (!refs.contains(num) || !shots.contains(num)) continue;
        const QStringList &s=shots[num];
        // the file, the combo and the image in the file (after the pattern) of the reference and of the shot
        struct Todo { QString first; QComboBox *combo; QString item; };
        QString filePattern, refItem, shotItem;
        VisarShots::split(src.globRef->text(), filePattern, refItem);
        VisarShots::split(src.globShot->text(), filePattern, shotItem);
        const std::array<Todo,2> todo={{{refs[num].first(), src.ref, refItem}, {s[std::min<int>(index, s.size()-1)], src.shot, shotItem}}};
        for (int m=0; m<2; m++) {
            const QString &file=todo[m].first;
#ifdef HAVE_LIBHDF5
            // HDF5: the image written after the file pattern (e.g. ...\.h5:/VISAR_1w/image[0]), or else the one of the
            // same name as before; read directly (fileOpen would open the browser)
            if (nHdf5::isHdf5(QFile::encodeName(file).toStdString())) {
                const QString want = todo[m].item.size() ? todo[m].item : names.value(todo[m].combo);
                if (want.isEmpty()) {
                    errors << tr("%1: write the image after the pattern (e.g. :/VISAR_1w/image[0]), or press the refresh button with the images chosen").arg(QFileInfo(file).fileName());
                    continue;
                }
                std::string name=want.toStdString();
                const std::string fname=QFile::encodeName(file).toStdString();
                QString trainId;
                QString label; // asked for ([reference]): the frame is known to be this one, shown in the combos
                const QRegularExpressionMatch frame=QRegularExpression("^(.*)\\[([^\\]]+)\\]$").match(want);
                if (frame.hasMatch() && frame.captured(2)!="mean") {
                    const std::string path=frame.captured(1).toStdString();
                    bool isNumber;
                    size_t n=frame.captured(2).toULongLong(&isNumber);
                    if (!isNumber) { // a label of the dataset type of the group (e.g. reference, shot)
                        const auto labels=nHdf5::frameLabels(fname, path);
                        const auto it=std::find(labels.begin(), labels.end(), frame.captured(2).toStdString());
                        if (it==labels.end()) {
                            errors << tr("%1: no frame \"%2\" in %3").arg(QFileInfo(file).fileName(), frame.captured(2), frame.captured(1));
                            continue;
                        }
                        n=it-labels.begin();
                        name=path+"["+std::to_string(n)+"]";
                        label=frame.captured(2);
                    }
                    // the train id of the frame (the dataset trainId of the same group), for the status bar
                    std::vector<double> ids; size_t columns; std::string err;
                    if (nHdf5::readTable(fname, path.substr(0, path.rfind('/')+1)+"trainId", ids, columns, err) && n<ids.size())
                        trainId=QString::number((qulonglong)ids[n]);
                }
                physD image;
                std::string error;
                if (!nHdf5::readNamed(fname, name, image, error)) {
                    errors << QString::fromStdString(error);
                    continue;
                }
                if (label.size()) image.prop["frameLabel"]=label.toStdString();
                image.TscanBrightness();
                nPhysD *phys=new nPhysD(std::move(image));
                nparent->addPhys(phys);
                if (!files.contains(QFileInfo(file).fileName())) files << QFileInfo(file).fileName();
                if (trainId.size()) files << (m==0 ? tr("reference %1") : tr("shot %1")).arg(trainId);
                setComboToPhys(todo[m].combo, phys);
                continue;
            }
#endif
            if (!opened.contains(file)) {
                opened[file]=nparent->fileOpen(file);
                files << QFileInfo(file).fileName();
            }
            // the image of the same name as before, or the first (the second for the shot when both are in the file)
            const QList<nPhysD*> &imgs=opened[file];
            nPhysD *chosen=nullptr;
            for (nPhysD *phys : imgs) if (QString::fromStdString(phys->getName())==names.value(todo[m].combo)) chosen=phys;
            if (!chosen && imgs.size()) chosen = (m==1 && todo[0].first==file && imgs.size()>1) ? imgs[1] : imgs[0];
            setComboToPhys(todo[m].combo, chosen);
        }
    }
    doWave();
    if (enableSOP->isChecked()) updatePlotSOP();
    if (errors.size()) statusbar->showMessage(errors.join("; "));
    else if (files.size()) statusbar->showMessage(tr("Shot %1: %2").arg(label, files.join(", ")), 10000);

    tabChanged(0);
    // (no QApplication::processEvents(): Next/Previous clicked meanwhile ran a changeShot inside this one)
}

void Visar::fillComboShot() {
    disconnect(comboShot, &QComboBox::currentTextChanged, this, &Visar::changeShot);
    QString oldvalue=comboShot->currentText();

    std::map<std::pair<qlonglong,int>,QString> entries; // sorted by shot, then file
    QStringList errors;
    std::vector<int> sources;
    for (int k=0; k<(int)visars.size(); k++) sources.push_back(k);
    sources.push_back(-1);
    for (int k : sources) {
        ShotSource src=shotSource(k);
        if (!src.enabled || src.dirRef->text().isEmpty() || src.dirShot->text().isEmpty()) continue;
        const auto refs=VisarShots::find(src.dirRef->text(), src.globRef->text());
        const auto shots=VisarShots::find(src.dirShot->text(), src.globShot->text());
        const QString name = k<0 ? QString("SOP") : "VISAR "+QLocale().toString(k+1);
        if (refs.isEmpty() || shots.isEmpty()) {
            errors << tr("%1: %2 references and %3 shots").arg(name).arg(refs.size()).arg(shots.size());
        }
        for (auto it=shots.cbegin(); it!=shots.cend(); ++it) {
            if (!refs.contains(it.key())) continue; // no reference: skipped
            for (int i=0; i<it.value().size(); i++) entries[{it.key(), i}]=VisarShots::label(it.key(), i, it.value().size());
        }
    }
    comboShot->clear();
    for (auto &[key, text] : entries) {
        comboShot->addItem(text);
        if (text==oldvalue) {
            comboShot->setCurrentText(oldvalue);
        }
    }
    comboShot->setVisible(!entries.empty());
    comboShot->setEnabled(!entries.empty());
    statusbar->showMessage(errors.size() ? tr("Error: ")+errors.join("; ") : tr("Found %1 shots").arg(entries.size()));
    connect(comboShot, &QComboBox::currentTextChanged, this, &Visar::changeShot);
}

void Visar::setComboToPhys(QComboBox* combo, nPhysD *phys) {
    if (!phys) return;
    for (int i=0; i<combo->count(); i++) {
        if (combo->itemData(i).value<nPhysD*>() == phys) {
            combo->setCurrentIndex(i);
            nparent->showPhys(phys);
        }
    }
}

// k<0 : SOP. From the files of the reference and of the shot shown: the base directories and the patterns (the
// shot number is the number both have, e.g. run_0072; the other numbers, e.g. the train ids, can be anything)
void Visar::refreshGlob(int k) {
    if (k>=(int)visars.size()) return;
    ShotSource src=shotSource(k);
    nPhysD *ref=getPhysFromCombo(src.ref), *shot=getPhysFromCombo(src.shot);
    // the images in HDF5 files: their names (e.g. /VISAR_1w/image[0]) after the patterns
    auto item=[](nPhysD *phys) {
#ifdef HAVE_LIBHDF5
        if (phys && nHdf5::isHdf5(QFile::encodeName(QString::fromStdString(phys->getFromName())).toStdString()))
            return QString::fromStdString(phys->getName());
#endif
        (void)phys;
        return QString();
    };
    const auto globs=VisarShots::makeGlobs(ref ? QString::fromStdString(ref->getFromName()) : QString(),
                                           shot ? QString::fromStdString(shot->getFromName()) : QString(), item(ref), item(shot));
    const std::array<std::pair<QLineEdit*,QLineEdit*>,2> fields={{{src.dirRef, src.globRef}, {src.dirShot, src.globShot}}};
    bool any=false;
    for (int m=0; m<2; m++) {
        if (globs[m].base.isEmpty()) continue;
        fields[m].first->setText(globs[m].base);
        fields[m].second->setText(globs[m].pattern);
        any=true;
    }
    if (!any) statusbar->showMessage(tr("No shot number in the names of the files"), 5000);
    fillComboShot();
}

void Visar::calculate_etalon() {
    double lam=etalon_lambda->value();
    double e=etalon_thickness->value();
    double n0=etalon_n0->value();
    double dn_dl = etalon_dn_over_dlambda->value();
    double c=_phys_cspeed;

    double delta= -1e-3*lam*n0/(n0*n0-1)*dn_dl;
    double deplace= e*(1-1/n0);
    double tau=2*e/c*(n0-1.0/n0);

    double sens=lam*1e-9/(2*tau*(1+delta)); // km/s

    visar_sensitivity->setText(QString::number(sens));
    mirror_displacement->setText(QString::number(deplace));

}

VisarChannel::VisarChannel(unsigned int idx, QObject *parent) : QObject(parent),
    k(idx),
    settingsUi(new Ui::VisarSettings()),
    velocityUi(new Ui::VisarVelocity())
{
}

VisarChannel::~VisarChannel() {
    // the Ui structs point into the tab widgets: delete those now (not deleteLater) so that
    // nothing can reach this channel's widgets once the channel is gone
    delete tabSettings;
    delete tabVelocity;
    delete fringeLine;
    delete fringeRect;
    delete maskRegion;
}

void Visar::addVisar() {
    const unsigned int k=visars.size();

    auto ch=std::make_unique<VisarChannel>(k, nullptr);
    Ui::VisarSettings* ui_settings=ch->settingsUi.get();
    Ui::VisarVelocity* ui_velocity=ch->velocityUi.get();

    ch->tabSettings = new QWidget();
    QGridLayout *gridLayout1 = new QGridLayout(ch->tabSettings);
    gridLayout1->setContentsMargins(0, 0, 0, 0);
    QWidget*wVisarSettings = new QWidget(ch->tabSettings);
    wVisarSettings->setObjectName(QStringLiteral("wVisarVelocity"));
    gridLayout1->addWidget(wVisarSettings, 0, 0, 1, 1);

    tabPhase->addTab(ch->tabSettings, "Visar"+QLocale().toString(tabPhase->count()+1));

    ui_settings->setupUi(wVisarSettings);
    ui_settings->doWaveButton->setProperty("needWave",true);

    decorate(wVisarSettings);

    ch->tabVelocity = new QWidget();
    QGridLayout *gridLayout2 = new QGridLayout(ch->tabVelocity);
    gridLayout2->setContentsMargins(0, 0, 0, 0);
    QWidget*wVisarVelocity = new QWidget(ch->tabVelocity);
    wVisarVelocity->setObjectName(QStringLiteral("wvisarVelocity"));
    gridLayout2->addWidget(wVisarVelocity, 0, 0, 1, 1);

    tabVelocity->addTab(ch->tabVelocity, "Visar"+QLocale().toString(tabVelocity->count()+1));

    ui_velocity->setupUi(wVisarVelocity);

    //hack to save diffrent uis!!! (must stay between the two decorate calls: it fixes the saved names)
    foreach (QWidget *obj, wVisarSettings->findChildren<QWidget*>()+wVisarVelocity->findChildren<QWidget*>()) {
        const QString suffix="-VISAR"+QLocale().toString(k+1);
        // obj->setObjectName(obj->objectName()+"-VISAR"+QLocale().toString(k+1));
        // the settings tab is already decorated: its tooltips end with " [name]" without the suffix
        obj->setToolTip(obj->toolTip().replace(" ["+obj->objectName()+"]", " ["+obj->objectName()+suffix+"]"));
        obj->setObjectName(obj->objectName()+suffix);
    }

    decorate(wVisarVelocity);

    for (uint m=0;m<2;m++){
        ch->phaseUnwrap[m].setShortName("phase");
        ch->contrast[m].setShortName("contrast");
        ch->intensity[m].setShortName("intensity");
    }


    whichRefl->addItem(QString());

    ch->fringeLine=new nLine(this,3);

    ch->fringeRect=new nRect(this,1);
    ch->fringeRect->setRect(QRectF(0,0,100,100));

    ch->maskRegion=new nLine(this,1);
    QPolygonF poly;
    poly << QPointF(50,50) << QPointF(50,150) << QPointF(150,150) << QPointF(150,50);
    ch->maskRegion->setPoints(poly);
    ch->maskRegion->toggleClosedLine(true);

    QPen pen;
    QColor my_color;

    ch->graphQuality = plotVelocity->addGraph(plotVelocity->xAxis, plotVelocity->yAxis3);
    pen.setColor(plotVelocity->yAxis3->labelColor());
    ch->graphQuality->setPen(pen);

    ch->graphReflectivity = plotVelocity->addGraph(plotVelocity->xAxis, plotVelocity->yAxis2);
    pen.setColor(plotVelocity->yAxis2->labelColor());
    ch->graphReflectivity->setPen(pen);

    ch->errReflectivity = new QCPErrorBars(plotVelocity->xAxis, plotVelocity->yAxis2);
    ch->errReflectivity->setDataPlottable(ch->graphReflectivity);
    my_color=plotVelocity->yAxis2->labelColor();
    my_color.setAlpha(property("NeuSave-alphagraph").toInt());
    pen.setColor(my_color);
    ch->errReflectivity->setPen(pen);
    ch->errReflectivity->setWhiskerWidth(0);
    ch->errReflectivity->setSymbolGap(1);

    ch->graphVelocity = plotVelocity->addGraph(plotVelocity->xAxis, plotVelocity->yAxis);
    pen.setColor(plotVelocity->yAxis->labelColor());
    ch->graphVelocity->setPen(pen);

    ch->errVelocity = new QCPErrorBars(plotVelocity->xAxis, plotVelocity->yAxis);
    ch->errVelocity->setDataPlottable(ch->graphVelocity);
    my_color=plotVelocity->yAxis->labelColor();
    my_color.setAlpha(property("NeuSave-alphagraph").toInt());
    pen.setColor(my_color);
    ch->errVelocity->setPen(pen);
    ch->errVelocity->setWhiskerWidth(0);
    ch->errVelocity->setSymbolGap(1);

    nameVisar(*ch);

    // the channel is complete: publish it, then connect (no slot can see a half-built channel)
    VisarChannel *c=ch.get();
    visars.push_back(std::move(ch));
    setProperty("NeuSave-numVisars",(unsigned int)visars.size());

    auto phaseK = [this,c]() { getPhase(c->k); updatePlot(); };
    auto sweepK = [this,c]() { sweepChanged(c->k); };
    auto needWaveK = [this,c]() { needWave(c->k); };

    connect(ui_settings->sensitivity, &QDoubleSpinBox::valueChanged, this, &Visar::updatePlot);

    connect(ui_settings->guess, &QAbstractButton::released, c, [this,c]() { getCarrier(c->k); });
    connect(ui_settings->doWaveButton, &QAbstractButton::released, c, [this,c]() { doWave(c->k); refreshWaveIcon(); });

    connect(ui_settings->multRef, &QDoubleSpinBox::valueChanged, c, phaseK);
    connect(ui_settings->offRef, &QDoubleSpinBox::editingFinished, c, phaseK);
    connect(ui_settings->intensityShift, &QSpinBox::valueChanged, c, phaseK);
    connect(c->fringeRect, &nRect::sceneChanged, c, phaseK);

    connect(ui_settings->physScale, &QLineEdit::editingFinished, c, sweepK);
    connect(ui_settings->physScaleType, &QComboBox::currentIndexChanged, c, sweepK);
    // the images of this VISAR follow its calibration
    auto calibrateK = [this,c]() { sweepToImage(c->k); };
    connect(ui_settings->calibrateImages, &QCheckBox::toggled, c, calibrateK);
    connect(ui_settings->physScale, &QLineEdit::editingFinished, c, calibrateK);
    connect(ui_settings->physScaleType, &QComboBox::currentIndexChanged, c, calibrateK);
    connect(ui_settings->physOriginSpace, &QSpinBox::valueChanged, c, calibrateK);
    connect(ui_settings->magnification, &QDoubleSpinBox::valueChanged, c, calibrateK);
    connect(ui_settings->angle, &QDoubleSpinBox::valueChanged, c, calibrateK); // the direction of the time
    connect(ui_settings->refImage, &QComboBox::currentIndexChanged, c, calibrateK);
    connect(ui_settings->shotImage, &QComboBox::currentIndexChanged, c, calibrateK);

    connect(ui_settings->plotPhaseIntensity, &VisarPhasePlot::mouseMove, this, &Visar::mouseAtPlot);

    connect(ui_settings->interfringe, &QDoubleSpinBox::valueChanged, c, needWaveK);
    connect(ui_settings->angle, &QDoubleSpinBox::valueChanged, c, needWaveK);
    connect(ui_settings->resolution, &QDoubleSpinBox::valueChanged, c, needWaveK);
    connect(ui_settings->refImage, &QComboBox::currentIndexChanged, c, needWaveK);
    connect(ui_settings->shotImage, &QComboBox::currentIndexChanged, c, needWaveK);
    // connect(ui_settings->method, &QComboBox::currentIndexChanged, c, needWaveK);
    connect(ui_settings->border, &QSpinBox::valueChanged, c, needWaveK);
//    connect(ui_settings->DeghostCheck, &QCheckBox::checkStateChanged, c, needWaveK); // Qt >= 6.7
    connect(ui_settings->DeghostCheck, &QCheckBox::toggled, c, needWaveK);
    connect(c->maskRegion, &nLine::sceneChanged, c, needWaveK);

    connect(ui_settings->DeghostCheck, &QCheckBox::toggled, c, [c](bool checked) { c->maskRegion->setVisible(checked); });
    connect(ui_settings->Deghost, &QToolButton::released, c->maskRegion, &nLine::togglePadella);
    connect(ui_settings->fringeRegion, &QToolButton::released, c->fringeRect, &nRect::togglePadella);

    connect(ui_settings->globDirRef, &QLineEdit::textChanged, this, &Visar::fillComboShot);
    connect(ui_settings->globDirShot, &QLineEdit::textChanged, this, &Visar::fillComboShot);
    connect(ui_settings->globRef, &QLineEdit::textChanged, this, &Visar::fillComboShot);
    connect(ui_settings->globShot, &QLineEdit::textChanged, this, &Visar::fillComboShot);
    connect(ui_settings->globRefresh, &QAbstractButton::released, c, [this,c]() { refreshGlob(c->k); });

    connect(ui_velocity->offsetShift, &QDoubleSpinBox::valueChanged, this, &Visar::updatePlot);
    connect(ui_velocity->jumpst, &QLineEdit::editingFinished, this, &Visar::updatePlot);
    connect(ui_velocity->reflRef, &QDoubleSpinBox::valueChanged, this, &Visar::updatePlot);
    connect(ui_velocity->reflOffset, &QDoubleSpinBox::valueChanged, this, &Visar::updatePlot);
    connect(ui_velocity->jump, &QSpinBox::valueChanged, this, &Visar::updatePlot);
    connect(ui_velocity->physOrigin, &QDoubleSpinBox::valueChanged, this, &Visar::updatePlot);
    connect(ui_velocity->offsetTime, &QDoubleSpinBox::valueChanged, this, &Visar::updatePlot);
    connect(ui_velocity->physOrigin, &QDoubleSpinBox::valueChanged, c, calibrateK);
    connect(ui_velocity->offsetTime, &QDoubleSpinBox::valueChanged, c, calibrateK);
    connect(ui_velocity->enableVisar, &QAbstractButton::released, this, &Visar::updatePlot);
    connect(ui_velocity->enableVisar, &QAbstractButton::released, this, &Visar::fillComboShot);
    connect(ui_velocity->plotR, &QAbstractButton::released, this, &Visar::updatePlot);
    connect(ui_velocity->plotQ, &QAbstractButton::released, this, &Visar::updatePlot);
}

// sets every name that depends on the VISAR number. The tooltips of the image objects are
// also their QSettings group (nObject::saveSettings): keep these strings as they are.
void Visar::nameVisar(VisarChannel &c) {
    const QString n=QLocale().toString(c.k+1);
    tabPhase->setTabText(c.k, "Visar"+n);
    tabVelocity->setTabText(c.k, "Visar"+n);
    whichRefl->setItemText(c.k+2, "Visar"+n);
    if (c.fringeLine) c.fringeLine->changeToolTip("Fringeshift Visar "+n);
    if (c.fringeRect) c.fringeRect->changeToolTip("Visar region "+n);
    if (c.maskRegion) c.maskRegion->changeToolTip("Ghost Mask Visar"+n);
    if (c.graphQuality) c.graphQuality->setName("Quality Visar "+n);
    if (c.graphReflectivity) c.graphReflectivity->setName("Reflectivity Visar "+n);
    if (c.errReflectivity) c.errReflectivity->setName("Reflectivity error Visar "+n);
    if (c.graphVelocity) c.graphVelocity->setName("Velocity Visar "+n);
    if (c.errVelocity) c.errVelocity->setName("Velocity error Visar "+n);
    for (uint m=0;m<2;m++){
        std::string name=("Visar "+n+" "+QLocale().toString(m)).toStdString();
        c.phaseUnwrap[m].setName(name);
        c.contrast[m].setName(name);
        c.intensity[m].setName(name);
    }
}

// change the number of a VISAR: saved widget names ("-VISARn" suffix) and all the other names
void Visar::renumberVisar(VisarChannel &c, unsigned int newk) {
    const QString oldSuffix="-VISAR"+QLocale().toString(c.k+1);
    const QString newSuffix="-VISAR"+QLocale().toString(newk+1);
    for (QWidget *tab : {c.tabSettings.data(), c.tabVelocity.data()}) {
        if (!tab) continue;
        foreach (QWidget *obj, tab->findChildren<QWidget*>()) {
            QString name=obj->objectName();
            if (name.endsWith(oldSuffix)) {
                name.chop(oldSuffix.size());
                obj->setObjectName(name+newSuffix);
                // decorate() appended " [objectName]" to the tooltip
                obj->setToolTip(obj->toolTip().replace(oldSuffix+"]", newSuffix+"]"));
            }
        }
    }
    c.k=newk;
    nameVisar(c);
}

// toolbar action: remove the VISAR currently shown, after asking
void Visar::delVisarAsk() {
    if (visars.size()<=1) { // (it was ==0: the last one could be removed)
        statusbar->showMessage("Cannot remove last Visar");
        return;
    }
    int k=visars.size()-1;
    if (tabs->currentIndex()==0) {
        k=tabPhase->currentIndex();
    } else if (tabs->currentIndex()==1) {
        k=tabVelocity->currentIndex();
    }
    if (k<0 || k>=(int)visars.size()) return;
    if (QMessageBox::question(this, tr("Remove VISAR"), tr("Remove VISAR ")+QLocale().toString(k+1)+"?") == QMessageBox::Yes) {
        removeVisar(k);
    }
}

// remove the last VISAR (used when loading settings)
void Visar::delVisar() {
    if (visars.size()>0) {
        removeVisar(visars.size()-1);
    } else {
        statusbar->showMessage("Cannot remove last Visar");
    }
}

void Visar::removeVisar(unsigned int k) {
    if (k>=visars.size()) return;

    // take it out first: from here on no slot can find it through visars
    std::unique_ptr<VisarChannel> ch=std::move(visars[k]);
    visars.erase(visars.begin()+k);
    setProperty("NeuSave-numVisars",(unsigned int)visars.size());

    const int reflIndex=whichRefl->currentIndex();

    tabPhase->removeTab(k);
    tabVelocity->removeTab(k);
    whichRefl->removeItem(k+2);

    for (QCPAbstractPlottable *plot : {(QCPAbstractPlottable*)ch->errVelocity.data(), (QCPAbstractPlottable*)ch->errReflectivity.data(),
                                       (QCPAbstractPlottable*)ch->graphVelocity.data(), (QCPAbstractPlottable*)ch->graphReflectivity.data(),
                                       (QCPAbstractPlottable*)ch->graphQuality.data()}) {
        if (plot) plotVelocity->removePlottable(plot);
    }

    if (nPhysExists(ch->ghostPhys)) {
        nparent->removePhys(ch->ghostPhys);
    }
    ch.reset(); // widgets, action, lines and its connections go with it

    for (unsigned int j=k; j<visars.size(); j++) {
        renumberVisar(*visars[j], j);
    }

    // SOP reflectivity: follow the VISAR it was using, or fall back to the mean
    if (reflIndex==(int)k+2) {
        whichRefl->setCurrentIndex(1);
    } else if (reflIndex>(int)k+2) {
        whichRefl->setCurrentIndex(reflIndex-1);
    } else {
        whichRefl->setCurrentIndex(reflIndex);
    }
    setProperty("NeuSave-whichRefl",whichRefl->currentIndex());

    updatePlot();
}

void Visar::loadSettings(QString my_settings) {
    if (my_settings.isEmpty()) {
        QString fname = QFileDialog::getOpenFileName(this, tr("Open INI File"),property("NeuSave-fileIni").toString(), tr("INI Files (*.ini *.conf);; Any file (*.*)"));
        if (!fname.isNull()) {
            setProperty("NeuSave-fileIni",fname);
            loadSettings(fname);
        }
    } else {
        QSettings settings(my_settings,QSettings::IniFormat);
        settings.beginGroup("Properties");
        int kMax=settings.value("NeuSave-numVisars",1).toUInt(); // (default 1 as in the constructor, it was 2)
        unsigned int numVisars_save=visars.size();
        for (unsigned int k=0;k<numVisars_save;k++) {
            delVisar();
        }
        for (int k=0; k<kMax; k++) {
            addVisar();
        }
        int whichReflSaved=settings.value("NeuSave-whichRefl",0).toUInt();
        settings.endGroup();

        nGenericPan::loadSettings(my_settings);

        whichRefl->setCurrentIndex(whichReflSaved);

        // (no QApplication::processEvents() between the steps: the VISARs were being rebuilt)
        sweepChanged();
        doWave();
        calculate_etalon();
        sweepToImagesAll(); // the values were set one at a time: once more with all of them
        setObjectVisibility (currentBuffer);
    }
}

void Visar::mouseAtPlot(QMouseEvent* e) {
    if (sender()) {
        nCustomPlotMouseX3Y *plot=qobject_cast<nCustomPlotMouseX3Y *>(sender());
        if(plot) {
            QString msg;
            QTextStream(&msg) << plot->xAxis->pixelToCoord(e->pos().x()) << ","
                              << plot->yAxis->pixelToCoord(e->pos().y()) << " R="
                              << plot->yAxis2->pixelToCoord(e->pos().y()) << " Q="
                              << plot->yAxis3->pixelToCoord(e->pos().y());

            statusbar->showMessage(msg);
        } else {
            nSOPPlot *plot=qobject_cast<nSOPPlot *>(sender());
            if(plot) {
                QString msg;
                QTextStream(&msg) << plot->xAxis->pixelToCoord(e->pos().x()) << ","
                                  << plot->yAxis->pixelToCoord(e->pos().y()) << " "
                                  << plot->yAxis2->pixelToCoord(e->pos().y());

                statusbar->showMessage(msg);
            }
        }
    }
}

void Visar::sweepChanged() {
    for (unsigned int k=0; k< visars.size(); k++) {
        sweepChanged(k);
    }
    sweepChangedSOP();
}

void Visar::sweepChanged(unsigned int k) {
    if (k<visars.size()) {
        parseSweep(visars[k]->settingsUi->physScale, visars[k]->settingsUi->physScaleType->currentText() == "Normal", visars[k]->sweepCoeff);
        getPhase(k);
        updatePlot();
    }
}

void Visar::sweepChangedSOP() {
    parseSweep(sopScale, sopScaleType->currentText() == "Normal", sweepCoeffSOP);
    updatePlotSOP();
}

bool Visar::parseSweep(QLineEdit *line, bool normalPoly, std::vector<double> &vecsweep) {
    vecsweep.clear();
    line->setPalette(QApplication::palette());
    QRegularExpression separator("[(;| |\t)]");
    QStringList strSweep=line->text().split(separator, Qt::SkipEmptyParts);
    int index=0;
    foreach(QString str, strSweep) {
        bool ok;
        double coeff=locale().toDouble(str,&ok);
        if(ok) {
            index++;
            if (normalPoly) {
                vecsweep.push_back(coeff);
            } else {
                vecsweep.push_back(coeff/index);
            }
        } else {
            QPalette my_palette=line->palette();
            my_palette.setColor(QPalette::Base,Qt::red);
            line->setPalette(my_palette);
            statusbar->showMessage("Cannot understand sweep coefficient "+str);
            return false;
        }
    }
    return true;
}

void Visar::sweepToImage(unsigned int k) {
    if (!calibrationReady || k>=visars.size() || !visars[k]->settingsUi->calibrateImages->isChecked()) return;
    std::vector<double> sweep;
    if (!parseSweep(visars[k]->settingsUi->physScale, visars[k]->settingsUi->physScaleType->currentText() == "Normal", sweep)) return;
    sweepToImages(sweep, direction(k)==0, visars[k]->velocityUi->physOrigin->value(),
                  visars[k]->velocityUi->offsetTime->value(),
                  visars[k]->settingsUi->physOriginSpace->value(), visars[k]->settingsUi->magnification->value(),
                  {getPhysFromCombo(visars[k]->settingsUi->refImage), getPhysFromCombo(visars[k]->settingsUi->shotImage)}, true);
}

void Visar::sweepToImageSOP() {
    if (!calibrationReady || !sopCalibrateImages->isChecked()) return;
    std::vector<double> sweep;
    if (!parseSweep(sopScale, sopScaleType->currentText() == "Normal", sweep)) return;
    sweepToImages(sweep, sopDirection->currentIndex()==0, sopOrigin->value(), sopTimeOffset->value(),
                  physOriginSpace->value(), magnification->value(),
                  {getPhysFromCombo(sopRef), getPhysFromCombo(sopShot)}, true);
}

void Visar::sweepToImagesAll() {
    for (unsigned int k=0; k<visars.size(); k++) sweepToImage(k);
    sweepToImageSOP();
}

// the time of Visar, T(p) - T(zero) + offset with T(p) = A1 p + A2 p^2 + ... (sweep: the normal coefficients), is the
// non-linear axis P(p) - P(o) + c0 with P = c0 + T, the origin o at the time zero and c0 = offset: the same for any
// history of the image (the origin it had before doesn't matter). A linear sweep is a linear scale, and the origin
// moves on to zero - offset/A1, where the time is 0 (set_scale_poly): the objects of Visar are relative to the
// origin of the image, they are moved back to keep their pixels.
// The space, (p - center)*magnification, is the other axis: linear, origin center and scale magnification
void Visar::sweepToImages(const std::vector<double> &sweep, bool timeAlongY, double zero, double offset,
                          double spaceCenter, double magnification, std::vector<nPhysD*> imgs, bool quiet) {
    if (sweep.empty()) {
        if (!quiet) statusbar->showMessage(tr("No sweep time"),5000);
        return;
    }
    if (magnification==0) {
        if (!quiet) statusbar->showMessage(tr("The magnification is 0"),5000);
        return;
    }
    // only the axes change: our imageChanged must not ask for a new wave
    QScopedValueRollback<bool> rollback(calibrating, true);
    const phys_direction d = timeAlongY ? PHYS_Y : PHYS_X;
    std::map<nPhysD*,QPointF> moved; // the images whose origin moved, by how much
    bool changed=false;
    QStringList done, refused;
    for (nPhysD *img : imgs) {
        if (!img || moved.count(img)) continue;
        const vec2f o0=img->get_origin();
        // the calibration before, to tell the others only if it changed
        const vec2f s0=img->get_scale();
        const std::vector<double> px0=img->get_scale_poly(PHYS_X), py0=img->get_scale_poly(PHYS_Y);
        // the space first, then the time
        const phys_direction ds = timeAlongY ? PHYS_X : PHYS_Y;
        img->set_scale_poly(ds, {});
        if (timeAlongY) {
            img->set_origin(spaceCenter, o0.y());
            img->set_scale(magnification, img->get_scale().y());
        } else {
            img->set_origin(o0.x(), spaceCenter);
            img->set_scale(img->get_scale().x(), magnification);
        }
        // the time: the origin at the time zero, where the time is the offset
        const vec2f os=img->get_origin();
        if (timeAlongY) img->set_origin(os.x(), zero);
        else img->set_origin(zero, os.y());
        std::vector<double> c(sweep);
        c.insert(c.begin(), offset);
        if (img->set_scale_poly(d, c)) {
            done << QString::fromStdString(img->getShortName());
        } else {
            img->set_origin(os); // refused (not monotonic): the time axis as it was
            refused << QString::fromStdString(img->getShortName());
        }
        const vec2f o1=img->get_origin();
        moved[img]=QPointF(o1.x()-o0.x(), o1.y()-o0.y());
        auto differ=[](const vec2f &a, const vec2f &b) { return a.x()!=b.x() || a.y()!=b.y(); };
        if (differ(o1,o0) || differ(img->get_scale(),s0) || img->get_scale_poly(PHYS_X)!=px0 || img->get_scale_poly(PHYS_Y)!=py0) {
            nparent->emitPhysChanged(img);
            changed=true;
        }
    }
    // the objects keep their pixels: their points are relative to the origin of the image they are used on
    // (getPoints: relative to the origin; setPoints, setRect and getRectF: in the scene)
    auto shiftLine = [](nLine *l, QPointF dp) { if (l) l->setPoints(l->mapToScene(l->getPoints().translated(-dp))); };
    // auto shiftRect = [](nRect *r, QPointF dp) { if (r) r->setRect(r->getRectF().translated(-r->pos()-dp)); };
    // (wrong by the old origin: setRect is in the scene too)
    auto shiftRect = [](nRect *r, QPointF dp) { if (r) r->setRect(r->getRectF().translated(-dp)); };
    for (auto &v : visars) {
        auto it=moved.find(getPhysFromCombo(v->settingsUi->shotImage));
        if (it==moved.end() || it->second.isNull()) continue;
        shiftLine(v->fringeLine, it->second);
        shiftLine(v->maskRegion, it->second);
        shiftRect(v->fringeRect, it->second);
    }
    auto it=moved.find(getPhysFromCombo(sopShot));
    if (it!=moved.end() && !it->second.isNull()) shiftRect(sopRect, it->second);
    // the objects at the new origin (they follow it at a change of the image shown)
    if (moved.size()) nparent->emitBufferChanged(nparent->getCurrentBuffer());
    if (refused.size())
        statusbar->showMessage(tr("The sweep is not monotonic over %1: only the space set").arg(refused.join(", ")),5000);
    else if (done.size() && changed)
        statusbar->showMessage(tr("Time and space axes set on %1").arg(done.join(", ")),5000);
}

double Visar::getTime(std::vector<double> &vecsweep, double p) {
    double time=0;
    for (unsigned int i=0;i<vecsweep.size();i++) {
        time+=vecsweep.at(i)*pow(p,i+1);
    }
    return time;
}

QPointF Visar::getTimeSpaceFromPixel(QPointF p) {
    int k=0;
    double posTime=0.0;
    double posSpace=0.0;
    if (tabs->currentIndex()==0) {
        k=tabPhase->currentIndex();
        if (k >= 0 && k<(int)visars.size()) {
            posTime=(direction(k)==0 ? p.y() : p.x());
            posSpace=(direction(k)==0 ? p.x() : p.y())-visars[k]->settingsUi->physOriginSpace->value();
            visars[k]->settingsUi->plotPhaseIntensity->setMousePosition(posTime);
        }
    } else if (tabs->currentIndex()==1) {
        k=tabVelocity->currentIndex();
        if (k >= 0 && k<(int)visars.size()) {
            double pos=direction(k)==0 ? p.y() : p.x();
            posTime=getTime(visars[k]->sweepCoeff,pos) - getTime(visars[k]->sweepCoeff,visars[k]->velocityUi->physOrigin->value()) + visars[k]->velocityUi->offsetTime->value();
            posSpace=((direction(k)==0 ? p.x() : p.y())-visars[k]->settingsUi->physOriginSpace->value())*visars[k]->settingsUi->magnification->value();
            plotVelocity->setMousePosition(posTime);
        }
    } else {
        double pos=sopDirection->currentIndex()==0 ? p.y() : p.x();
        posTime=getTime(sweepCoeffSOP,pos) - getTime(sweepCoeffSOP,sopOrigin->value()) + sopTimeOffset->value();
        // the direction of the SOP (it was the one of VISAR 1: direction(0), and visars[0] without VISARs)
        posSpace=((sopDirection->currentIndex()==0 ? p.x() : p.y())-physOriginSpace->value())*magnification->value();
        sopPlot->setMousePosition(posTime);
    }
    return QPointF(posTime,posSpace);
}

void Visar::imageMousePress(QPointF p) {
    setProperty("timeClick",getTimeSpaceFromPixel(p));
}

void Visar::imageMouseRelease(QPointF p) {
    QPointF timeSpace=getTimeSpaceFromPixel(p);
    QPointF refTimeSpace=property("timeClick").toPointF();
    double deltatime=timeSpace.x()-refTimeSpace.x();
    double deltaspace=timeSpace.y()-refTimeSpace.y();
    statusbar->showMessage("Delta : "+QString::number(deltatime)+" "+QString::number(deltaspace));
    setProperty("timeClick",QVariant());
}

void Visar::mouseAtMatrix(QPointF p) {
    QPointF timeSpace=getTimeSpaceFromPixel(p);
    QPointF refTimeSpace=property("timeClick").toPointF();

    double deltatime=timeSpace.x();
    double deltaspace=timeSpace.y();
    QString prefix=tr("Time: ")+QString::number(deltatime);
    if (property("timeClick").isValid()) {
        prefix += tr(" Delay: ")+QString::number(deltatime-refTimeSpace.x());
    }
    prefix += " Position: "+QString::number(deltaspace);
    if (property("timeClick").isValid()) {
        prefix += tr(" Distance: ")+QString::number(deltaspace-refTimeSpace.y());
    }
    statusbar->showMessage(prefix);
}

int Visar::direction(int k) {
    int dir=((int) ((visars[k]->settingsUi->angle->value()+360+45)/90.0) )%2;
    return dir;
}

void Visar::setObjectVisibility(nPhysD*phys) {
    if (nPhysExists(phys)) {
        for (unsigned int k=0;k<visars.size();k++){
            bool ismyimg = (phys == getPhysFromCombo(visars[k]->settingsUi->shotImage) || phys == getPhysFromCombo(visars[k]->settingsUi->refImage));
            visars[k]->fringeLine->setVisible(ismyimg);
            visars[k]->fringeRect->setVisible(ismyimg);
            visars[k]->maskRegion->setVisible(visars[k]->settingsUi->DeghostCheck->isChecked() && (ismyimg || phys == visars[k]->ghostPhys));
        }
        sopRect->setVisible(enableSOP->isChecked() && (phys == getPhysFromCombo(sopRef) || phys == getPhysFromCombo(sopShot)));
    }
}

void Visar::tabChanged(int k) {
    QTabWidget *tabWidget=nullptr;

    if (sender()) tabWidget=qobject_cast<QTabWidget *>(sender());
    if (!tabWidget) {
        if (tabs->currentIndex()==0) {
            tabWidget=tabPhase;
            k=tabPhase->currentIndex();
        } else if (tabs->currentIndex()==1) {
            tabWidget=tabVelocity;
            k=tabVelocity->currentIndex();
        } else {
            tabWidget=tabs;
        }
    }

    if (tabWidget) {

        if (tabWidget==tabs) {
            if (k==0) {
                tabWidget=tabPhase;
            } else if (k==1) {
                tabWidget=tabVelocity;
            }
        } else if (tabWidget == tabVelocity) {
            updatePlot();
        } else if (tabWidget == tabPhase) {
            getPhase(k);
        }
        if (tabWidget==tabs && tabs->currentIndex()==2 && enableSOP->isChecked()) {
            nparent->showPhys(getPhysFromCombo(sopShot));
        } else {
            k=tabWidget->currentIndex();
            if (k>=0 && k<(int)visars.size()) {
                if (visars[k]->velocityUi->enableVisar->isChecked()) {
                    nparent->showPhys(getPhysFromCombo(visars[k]->settingsUi->shotImage));
                }
            }
        }
    }
}

void Visar::updatePlotSOP() {
    if (!enableSOP->isChecked()) return;
    nPhysD *shot=getPhysFromCombo(sopShot);
    nPhysD *ref=getPhysFromCombo(sopRef);


    int dir=sopDirection->currentIndex();
    if (shot) {
        QRect geom2=sopRect->getRect(shot);
        if (ref) {
            geom2=geom2.intersected(QRect(0,0,ref->getW(),ref->getH()));
        }
        if (geom2.isEmpty()) {
            statusbar->showMessage(tr("Attention: the region is outside the image!"));
            return;
        }
        int dx=geom2.width();
        int dy=geom2.height();
        // mean over the finite pixels (NaN counted as 0 but still in the divisor before); none: NaN
        QVector<double> sopData(dir==0?dy:dx), sopCount(dir==0?dy:dx);
        for (int j=0;j<dy;j++){
            for (int i=0;i<dx; i++) {
                double val=shot->point(i+geom2.x(),j+geom2.y());
                if (ref && ref!=shot) val-=ref->point(i+geom2.x(),j+geom2.y());
                if (std::isfinite(val)) {
                    sopData[dir==0?j:i]+=val;
                    sopCount[dir==0?j:i]++;
                }
            }
        }
        for (int l=0;l<sopData.size();l++) {
            sopData[l]= sopCount[l]>0 ? sopData[l]/sopCount[l] : std::numeric_limits<double>::quiet_NaN();
        }
        time_sop.resize(sopData.size());
        sopCurve[0].resize(sopData.size());

        switch (dir) {
            case 0:
                for (int j=0;j<dy;j++) {
                    time_sop[j]=getTime(sweepCoeffSOP,geom2.y()+j)-getTime(sweepCoeffSOP,sopOrigin->value()) + sopTimeOffset->value();
                    sopCurve[0][j]=sopData[j]-sopOffset->value(); // (already the mean)
                }
                break;
            case 1:
                for (int i=0;i<dx;i++) {
                    time_sop[i]=getTime(sweepCoeffSOP,geom2.x()+i)-getTime(sweepCoeffSOP,sopOrigin->value()) + sopTimeOffset->value();
                    sopCurve[0][i]=sopData[i]-sopOffset->value();
                }
                break;
            default:
                break;
        }
        sopPlot->graph(0)->setData(time_sop,sopCurve[0]);

        // TEMPERATURE FROM REFLECTIVITY
        QVector<int> reflList;
        setProperty("NeuSave-whichRefl",whichRefl->currentIndex());
        switch (whichRefl->currentIndex()) {
            case 0: // Zero
                break;
            case 1: // mean
                for (unsigned int i=0; i<visars.size(); i++) {
                    reflList << i;
                }
                break;
            default: // single refl
                reflList << whichRefl->currentIndex()-2;
                break;
        }

        sopCurve[1].resize(time_sop.size());
        sopCurve[2].resize(time_sop.size());

        double my_T0=sopCalibT0->value();
        double my_A=sopCalibA->value();

        for (int i=0; i<time_sop.size(); i++) {
            double my_reflectivity=0;

            int numrefl=0;
            for (int numk=0;numk<reflList.size();numk++) {
                int k=reflList[numk];

                if ( k>=0 && k<(int)visars.size() ) {
                    const int nt=std::min(visars[k]->time_vel.size(), visars[k]->reflectivity.size());
                    for (int j=1;j<nt;j++) {
                        double t_j1=visars[k]->time_vel[j-1];
                        double t_j=visars[k]->time_vel[j];

                        // either order: with a negative sweep the time decreases with the pixel, and
                        // t_j1 < t <= t_j never matched (the temperature was computed with R=0, silently)
                        if (t_j!=t_j1 && time_sop[i]>std::min(t_j1,t_j) && time_sop[i]<=std::max(t_j1,t_j)) {
                            double valRj_1=visars[k]->reflectivity[j-1];
                            double valRj=visars[k]->reflectivity[j];

                            my_reflectivity+=valRj_1+(time_sop[i]-t_j1)*(valRj-valRj_1)/(t_j-t_j1);

                            numrefl++;
                            break; // one value per VISAR (a time axis going back and forth matched more segments)
                        }
                    }
                }
            }
            if (numrefl) {
                my_reflectivity/=numrefl;
            }

            my_reflectivity=std::min(std::max(my_reflectivity,0.0),1.0);
            // no temperature for counts <= 0 (log of <= 1 or of a negative: negative or meaningless values)
            double my_temp= sopCurve[0][i]>0 ? my_T0/log(1.0+(1.0-my_reflectivity)*my_A/sopCurve[0][i])
                                             : std::numeric_limits<double>::quiet_NaN();

            if (numrefl) {
                sopCurve[1][i]=my_temp;
                sopCurve[2][i]=0.0;
            } else {
                sopCurve[1][i]=0.0;
                sopCurve[2][i]=my_temp;
            }
        }

        sopPlot->graph(1)->setData(time_sop,sopCurve[1]);

        sopPlot->graph(2)->setData(time_sop,sopCurve[2]);

        sopPlot->rescaleAxes();
        sopPlot->replot();
    }
}

void Visar::updatePlot() {
    bool needReflectivityAxe=false;
    bool needQualityAxe=false;
    for (unsigned int k=0;k<visars.size();k++){
        if (visars[k]->velocityUi->enableVisar->isChecked()) {
            if (visars[k]->velocityUi->plotR->isChecked()) needReflectivityAxe=true;
            if (visars[k]->velocityUi->plotQ->isChecked()) needQualityAxe=true;
        }
    }
    plotVelocity->yAxis2->setVisible(needReflectivityAxe);
    plotVelocity->yAxis3->setVisible(needQualityAxe);

    plotVelocity->clearItems();

    for (int g=plotVelocity->plottableCount()-1; g>=0; g--) {
        if (plotVelocity->plottable(g)->property("JumpGraph").isValid()) {
            plotVelocity->removePlottable(plotVelocity->plottable(g));
        }
    }

    std::vector<double> minmax;
    for (unsigned int k=0;k<visars.size();k++){
        if (visars[k]->cPhase[1].size()==visars[k]->time_phase.size()){

            Qt::PenStyle pstyle=((int)k==tabVelocity->currentIndex()?Qt::SolidLine : Qt::DashLine);

            double sensitivity=visars[k]->settingsUi->sensitivity->value();
            double deltat=visars[k]->velocityUi->offsetTime->value()-getTime(visars[k]->sweepCoeff,visars[k]->velocityUi->physOrigin->value());

            QVector<double> tjump,njump,rjump;
            QStringList jumpt=visars[k]->velocityUi->jumpst->text().split(";", Qt::SkipEmptyParts);
            visars[k]->velocityUi->jumpst->setPalette(QApplication::palette());
            QPalette my_palette=visars[k]->velocityUi->jumpst->palette();
            my_palette.setColor(QPalette::Base,Qt::red);

            foreach (QString piece, jumpt) {
                QString err_msg=" "+piece+QString("' VISAR ")+QLocale().toString(k+1)+tr(" Decimal separator is: ")+locale().decimalPoint();
                QStringList my_jumps=piece.split(QRegularExpression("\\s+"), Qt::SkipEmptyParts);
                if (my_jumps.size()>1 && my_jumps.size()<=3) {
                    if (my_jumps.size()>1 && my_jumps.size()<=3) {
                        bool ok1, ok2, ok3=true;
                        double valdt=locale().toDouble(my_jumps.at(0),&ok1);
                        double valdn=locale().toDouble(my_jumps.at(1),&ok2);
                        double valdrefr_index=1.0;
                        if (my_jumps.size()==3) {
                            valdrefr_index=locale().toDouble(my_jumps.at(2),&ok3);
                            if (!ok3) {
                                visars[k]->velocityUi->jumpst->setPalette(my_palette);
                                statusbar->showMessage(tr("Skipped unreadable refraction index '")+err_msg);
                            }
                        }
                        if (sensitivity<0) valdn*=-1.0;
                        // the refraction index together with its jump (it was pushed also for a skipped jump:
                        // the following jumps used the index of the previous one)
                        if (ok1 && ok2) {
                            tjump << valdt;
                            njump << valdn;
                            rjump << (ok3 ? valdrefr_index : 1.0);
                        } else {
                            visars[k]->velocityUi->jumpst->setPalette(my_palette);
                            statusbar->showMessage(tr("Skipped unreadable jump '")+err_msg);
                        }
                    }
                } else {
                    visars[k]->velocityUi->jumpst->setPalette(my_palette);
                    statusbar->showMessage(tr("Skipped unreadable jump '")+err_msg);
                }
            }
            foreach (double a, tjump) {
                QCPItemStraightLine* my_jumpLine=new QCPItemStraightLine(plotVelocity);
                QPen pen(Qt::gray);
                pen.setStyle(pstyle);
                my_jumpLine->setPen(pen);
                my_jumpLine->point1->setTypeY(QCPItemPosition::ptAbsolute);
                my_jumpLine->point2->setTypeY(QCPItemPosition::ptAbsolute);
                my_jumpLine->point1->setCoords(a,0);
                my_jumpLine->point2->setCoords(a,1);
            }

            double offset=visars[k]->velocityUi->offsetShift->value();

            QVector<QVector< double > > velJump_array(abs(visars[k]->velocityUi->jump->value()));

            for (int i=0;i<abs(visars[k]->velocityUi->jump->value());i++) {
                velJump_array[i].resize(visars[k]->time_phase.size());
            }

            visars[k]->time_vel.resize(visars[k]->time_phase.size());
            visars[k]->velocity.resize(visars[k]->time_phase.size());
            visars[k]->velError.resize(visars[k]->time_phase.size());
            visars[k]->reflectivity.resize(visars[k]->time_phase.size());
            visars[k]->reflError.resize(visars[k]->time_phase.size());
            visars[k]->quality.resize(visars[k]->time_phase.size());

            for (int j=0;j<visars[k]->time_phase.size();j++) {
                visars[k]->time_vel[j] = getTime(visars[k]->sweepCoeff,visars[k]->time_phase[j])+deltat;

                double fShot=visars[k]->cPhase[1][j];
                double iRef=visars[k]->cIntensity[0][j];
                double iShot=visars[k]->cIntensity[1][j];
                if (getPhysFromCombo(visars[k]->settingsUi->shotImage)==getPhysFromCombo(visars[k]->settingsUi->refImage)) {
                    iRef=1.0;
                }

                double njumps=0;
                double refr_index=1.0;
                for (int i=0;i<tjump.size();i++) {
                    if (visars[k]->time_vel[j]>tjump.at(i)) {
                        njumps+=njump.at(i);
                        refr_index=rjump.at(i);
                    }
                }

                double speed=(offset+fShot+njumps)*sensitivity/refr_index;
                double Rg=visars[k]->velocityUi->reflOffset->value();
                double Rmat=visars[k]->velocityUi->reflRef->value();
                double beta=-Rg/pow(1.0-Rg,2);
                double refle=iShot/iRef * (Rmat-beta) + beta;

                visars[k]->velocity[j] = speed;
                visars[k]->reflectivity[j] = refle;
                visars[k]->quality[j] = visars[k]->cContrast[1][j]/visars[k]->cContrast[0][j];
                visars[k]->velError[j] = abs(visars[k]->cPhaseErr[j]*sensitivity/refr_index);
                // beta is an offset of the reflectivity, not of its error
                visars[k]->reflError[j] = std::abs(visars[k]->cReflErr[j]*(Rmat-beta));

                for (int i=0;i<abs(visars[k]->velocityUi->jump->value());i++) {
                    int jloc=i+1;
                    if (sensitivity<0) jloc*=-1;
                    if (visars[k]->velocityUi->jump->value()<0) jloc*=-1;
                    velJump_array[i][j] = (offset+fShot+jloc)*sensitivity/refr_index;
                }
            }

            QPen pen;
            pen.setStyle(pstyle);

            VisarChannel &ch=*visars[k];
            const bool enabled=ch.velocityUi->enableVisar->isChecked();
            const bool hasFringes=ch.settingsUi->interfringe->value() != 0.0;
            auto setGraph=[&](QCPGraph *my_graph, const QVector<double> &values, bool show) {
                if (!my_graph) return;
                pen=my_graph->pen();
                pen.setStyle(pstyle);
                my_graph->setPen(pen);
                if (show) {
                    my_graph->setData(ch.time_vel,values);
                } else {
                    my_graph->data()->clear();
                }
                my_graph->setVisible(enabled);
            };
            setGraph(ch.graphVelocity, ch.velocity, hasFringes);
            setGraph(ch.graphReflectivity, ch.reflectivity, ch.velocityUi->plotR->isChecked());
            setGraph(ch.graphQuality, ch.quality, hasFringes && ch.velocityUi->plotQ->isChecked());

            auto setErr=[&](QCPErrorBars *my_err, const QVector<double> &values) {
                if (!my_err) return;
                pen=my_err->pen();
                pen.setStyle(pstyle);
                my_err->setPen(pen);
                my_err->setData(values);
                my_err->setVisible(enabled);
            };
            setErr(ch.errVelocity, ch.velError);
            setErr(ch.errReflectivity, ch.reflError);

            if (visars[k]->velocityUi->jump->value()!=0) {
                for (int i=0;i<abs(visars[k]->velocityUi->jump->value());i++) {
                    QCPGraph* graph = plotVelocity->addGraph(plotVelocity->xAxis, plotVelocity->yAxis);
                    graph->setProperty("JumpGraph",k);
                    graph->setName("VelJump Visar"+QLocale().toString(k+1) + " #" +QLocale().toString(i));
                    QColor color(plotVelocity->yAxis->labelColor());
                    color.setAlpha(property("NeuSave-alphagraph").toInt()*3);
                    pen.setColor(color);
                    graph->setPen(pen);
                    graph->setData(visars[k]->time_vel,velJump_array[i]);
                    graph->setVisible(visars[k]->velocityUi->enableVisar->isChecked());
                }

            }
            if (visars[k]->velocityUi->enableVisar->isChecked() && visars[k]->time_vel.size()) {
                const auto [mmin, mmax] = std::minmax_element(std::begin(visars[k]->time_vel), std::end(visars[k]->time_vel));
                minmax.push_back(*mmin);
                minmax.push_back(*mmax);
            }
        }
    }

    plotVelocity->rescaleAxes(true);
    if (minmax.size()) {
        const auto [mmin, mmax] = std::minmax_element(std::begin(minmax), std::end(minmax));
        plotVelocity->xAxis->setRange(*mmin,*mmax);
    }

    plotVelocity->replot();
    updatePlotSOP();
}

void Visar::getCarrier(unsigned int k) {
    if (k>=visars.size()) return;
    QComboBox *combo=visars[k]->settingsUi->refImage;

    nPhysD *phys=getPhysFromCombo(combo);
    if (phys && visars[k]->fringeRect) {
        QRect geom2=visars[k]->fringeRect->getRect(phys);
        if (geom2.isEmpty()) {
            statusbar->showMessage(tr("The region of VISAR ")+QLocale().toString(k+1)+tr(" is outside the image"));
            return;
        }
        nPhysD datamatrix = phys->sub(geom2);

        std::vector<vec2f> vecCarr=physWave::phys_guess_carrier(datamatrix, visars[k]->settingsUi->guessWeight->value());

        if (vecCarr.size()==0) {
            statusbar->showMessage("ERROR: Problem finding the carrier try to change the weight");
        } else {
            visars[k]->settingsUi->interfringe->setValue(vecCarr[0].first());
            visars[k]->settingsUi->angle->setValue(vecCarr[0].second());
            std::stringstream ss;
            for (auto &v: vecCarr) {
                ss << v << " ";
            }
            qInfo() << QString::fromStdString(ss.str());
            if (tabPhase->currentIndex() == static_cast<int>(k)) {
                statusbar->showMessage(tr("Carrier :")+QLocale().toString(vecCarr[0].first())+tr("px, ")+QLocale().toString(vecCarr[0].second())+tr("deg"));
            }
        }
    }
}

void Visar::doWave() {
    for (unsigned int k=0;k<visars.size();k++){
        if (visars[k]->settingsUi->doWaveButton->property("needWave").toBool()) {
            doWave(k);
        }
    }
    refreshWaveIcon();
}

void Visar::refreshWaveIcon() {
    for (auto &ch : visars) {
        if (ch->settingsUi->doWaveButton->property("needWave").toBool()) {
            return;
        }
    }
    actionDoWavelets->setIcon(QIcon(":icons/refresh.png"));
}

void Visar::needWave(unsigned int k) {
    if (k< visars.size()) {
        QIcon my_icon=QApplication::style()->standardIcon(QStyle::SP_MessageBoxWarning);
        tabVelocity->setTabIcon(k,my_icon);
        tabPhase->setTabIcon(k,my_icon);
        visars[k]->settingsUi->doWaveButton->setIcon(my_icon);
        visars[k]->settingsUi->doWaveButton->setProperty("needWave",true);
        actionDoWavelets->setIcon(my_icon);
    }
}

void Visar::imageChanged(nPhysD *phys) {
    if (computingWave || calibrating || !phys) return;
    for (unsigned int k=0;k<visars.size();k++){
        if (phys==getPhysFromCombo(visars[k]->settingsUi->refImage) || phys==getPhysFromCombo(visars[k]->settingsUi->shotImage)) {
            needWave(k);
        }
    }
    if (phys==getPhysFromCombo(sopRef) || phys==getPhysFromCombo(sopShot)) {
        updatePlotSOP();
    }
}

void Visar::doWave(unsigned int k) {
    QScopedValueRollback<bool> rollback(computingWave, true);
    if (k< visars.size()) {

        std::array<nPhysD*,2> imgs={{getPhysFromCombo(visars[k]->settingsUi->refImage),getPhysFromCombo(visars[k]->settingsUi->shotImage)}};

        if (imgs[0] && imgs[1]  && imgs[0]->getSize() == imgs[1]->getSize()) {

            QProgressDialog progress("Filter visar "+QLocale().toString(k+1), "Cancel", 0, 23, this);
            progress.setCancelButton(nullptr);
            progress.setWindowModality(Qt::WindowModal);
            progress.setValue(0);
            progress.show();
            qApp->processEvents(QEventLoop::ExcludeUserInputEvents);

            size_t dx=imgs[1]->getW();
            size_t dy=imgs[1]->getH();

            std::vector<int> xx(dx), yy(dy);

            for (size_t i=0;i<dx;i++)
                xx[i]=(i+(dx+1)/2)%dx-(dx+1)/2; // swap and center
            for (size_t i=0;i<dy;i++)
                yy[i]=(i+(dy+1)/2)%dy-(dy+1)/2;

            double cr = cos((visars[k]->settingsUi->angle->value()) * _phys_deg);
            double sr = sin((visars[k]->settingsUi->angle->value()) * _phys_deg);

            nPhysD* physDeghost=nullptr;

            if (visars[k]->settingsUi->DeghostCheck->checkState()>0) {

                physC imageFFT = imgs[1]->ft2(PHYS_FORWARD);

                progress.setValue(progress.value()+1);
                // double lambda=sqrt(pow(cr*dx,2)+pow(sr*dy,2))/(M_PI*visars[k]->settingsUi->interfringe->value());
                // double thick_norm= M_PI* visars[k]->settingsUi->resolution->value()/sqrt(pow(sr*dx,2)+pow(cr*dy,2));
                // double lambda_norm=M_PI*visars[k]->settingsUi->interfringe->value()/sqrt(pow(cr*dx,2)+pow(sr*dy,2));
                // the filter is built on true spatial frequencies (cycles/px) before rotating:
                // rotating the FFT indices directly misplaces the notch on non-square images (unless angle is 0 or 90)
                // across the carrier: same form as Ghost_fringes (the old exp(-pow(yr/thick_norm,2)) was a sub-bin wide notch)
                double thick_norm=M_PI*visars[k]->settingsUi->resolution->value();
                double interfringe=visars[k]->settingsUi->interfringe->value();

                for (size_t x=0;x<dx;x++) {
                    for (size_t y=0;y<dy;y++) {
                        double fx = xx[x]/(double)dx;
                        double fy = yy[y]/(double)dy;
                        double u = fx*cr - fy*sr; // along the carrier
                        double v = fx*sr + fy*cr; // across the carrier
                        // double e_tot = 1.0-exp(-pow(yr/M_PI,2))/(1.0+exp(lambda-std::abs(xr)));
                        double e_tot = 1.0-exp(-pow(v*thick_norm,2))*exp(-pow(M_PI*(std::abs(u)*interfringe-1.0), 2));
                        imageFFT.set(x,y,imageFFT.point(x,y) * e_tot);
                    }
                }

                progress.setValue(progress.value()+1);

                imageFFT = imageFFT.ft2(PHYS_BACKWARD);

                progress.setValue(progress.value()+1);

                physDeghost=new nPhysD(*imgs[1],"deghost VISAR "+std::to_string(k+1)); // (it was the current tab)


                // line points are relative to the image origin: pixels of the shot image = points + its origin
                // (the bounding box must be shifted too, not only the polygon)
                QPolygonF regionPoly=visars[k]->maskRegion->poly(1).translated(imgs[1]->get_origin().x(),imgs[1]->get_origin().y());
                QRect geom=regionPoly.boundingRect().toRect().intersected(QRect(0,0,dx,dy));
                std::vector<vec2f> vecPoints(regionPoly.size());
                for(int k=0;k<regionPoly.size();k++) {
                    vecPoints[k]=vec2f(regionPoly[k].x(),regionPoly[k].y());
                }

                for(int i=geom.left();i<=geom.right(); i++) {
                    for(int j=geom.top();j<=geom.bottom(); j++) {
                        vec2f pp(i,j);
                        if (point_inside_poly(pp,vecPoints)==true) {
                            // the filter is symmetric: the result is real (the modulus would flip negative ringing)
                            physDeghost->set(i,j, imageFFT.point(i,j).real()/(dx*dy));
//doesntwork                            physDeghost->set(i,j, imageFFT.point(i,j).real()/(dx*dy));
                        }
                    }
                }
                progress.setValue(progress.value()+1);
                physDeghost->TscanBrightness();
                imgs[1]=physDeghost;
            }

            parseSweep(visars[k]->settingsUi->physScale, visars[k]->settingsUi->physScaleType->currentText() == "Normal", visars[k]->sweepCoeff);

            std::array<physC,2> physfft={{imgs[0]->ft2(PHYS_FORWARD),imgs[1]->ft2(PHYS_FORWARD)}};
            progress.setValue(progress.value()+1);
            qApp->processEvents(QEventLoop::ExcludeUserInputEvents);

            std::array<physC,2> zz_morlet;
            progress.setValue(progress.value()+1);
            qApp->processEvents(QEventLoop::ExcludeUserInputEvents);

            std::array<physD,2> phase({{nPhysD(),nPhysD()}});

            for (int m=0;m<2;m++) {
                phase[m].resize(dx, dy);
                visars[k]->contrast[m].resize(dx, dy);
                visars[k]->intensity[m]= imgs[m]->copy();
                progress.setValue(progress.value()+1);
                qApp->processEvents(QEventLoop::ExcludeUserInputEvents);
                physMath::phys_fast_gaussian_blur(visars[k]->intensity[m], visars[k]->settingsUi->resolution->value()/2);
                progress.setValue(progress.value()+1);
                qApp->processEvents(QEventLoop::ExcludeUserInputEvents);
                zz_morlet[m].resize(dx,dy);
                progress.setValue(progress.value()+1);
                qApp->processEvents(QEventLoop::ExcludeUserInputEvents);
            }

            progress.setValue(progress.value()+1);
            qApp->processEvents(QEventLoop::ExcludeUserInputEvents);
            // double thick_norm=visars[k]->settingsUi->resolution->value()*M_PI/sqrt(pow(sr*dx,2)+pow(cr*dy,2));
            // double lambda_norm=visars[k]->settingsUi->interfringe->value()/sqrt(pow(cr*dx,2)+pow(sr*dy,2));
            // the filter is built on true spatial frequencies (cycles/px) before rotating:
            // rotating the FFT indices directly misses the carrier on non-square images (unless angle is 0 or 90)
            double thick_norm=visars[k]->settingsUi->resolution->value()*M_PI;
            double interfringe=visars[k]->settingsUi->interfringe->value();
            for (unsigned int m=0;m<2;m++) {
#pragma omp parallel for collapse(2)
                for (size_t x=0;x<(size_t)dx;x++) {
                    for (size_t y=0;y<(size_t)dy;y++) {
                        double fx = xx[x]/(double)dx;
                        double fy = yy[y]/(double)dy;
                        double u = fx*cr - fy*sr; //rotate: along the carrier
                        double v = fx*sr + fy*cr; // across the carrier

                        double e_x = -pow(M_PI*(u*interfringe-1.0), 2);
                        double e_y = -pow(v*thick_norm, 2);

                        double gauss = exp(e_x)*exp(e_y);

                        zz_morlet[m].Timg_matrix[y][x]=physfft[m].Timg_matrix[y][x]*gauss;
                    }
                }
                progress.setValue(progress.value()+1);
            }

            qApp->processEvents(QEventLoop::ExcludeUserInputEvents);

            for (unsigned int m=0;m<2;m++) {
                physfft[m] = zz_morlet[m].ft2(PHYS_BACKWARD);
                progress.setValue(progress.value()+1);
            }
            progress.setValue(progress.value()+1);
            qApp->processEvents(QEventLoop::ExcludeUserInputEvents);

            for (unsigned int m=0;m<2;m++) {
                #pragma omp parallel for
                for (size_t kk=0; kk<(size_t)(dx*dy); kk++) {
                    phase[m].Timg_buffer[kk] = -physfft[m].Timg_buffer[kk].arg()/(2*M_PI);
                    visars[k]->contrast[m].Timg_buffer[kk] = 2.0*physfft[m].Timg_buffer[kk].mod()/(dx*dy);
                    visars[k]->intensity[m].Timg_buffer[kk] -= visars[k]->contrast[m].point(kk)*cos(2*M_PI*phase[m].point(kk));
                }
                // removing left and right border
                int border=std::min(visars[k]->settingsUi->border->value(),(int)dx/2);
                if ( border > 0) {
                    for (size_t y=0;y<(size_t)dy;y++) {
                        double b=0;
                        for (int x=0;x<border;x++) {
                            b+=visars[k]->intensity[m].point(x,y);
                            b+=visars[k]->intensity[m].point(dx-1-x,y);
                        }
                        b=b/(2*border);
                        for (size_t x=0;x<(size_t)dx;x++) {
                            visars[k]->intensity[m].set(x,y,visars[k]->intensity[m].point(x,y)-b);
                        }
                    }
                }
            }

            if (direction(k)!=0) {
                for (unsigned int m=0;m<2;m++) {
                    physMath::phys_transpose(phase[m]);
                    physMath::phys_transpose(visars[k]->contrast[m]);
                    physMath::phys_transpose(visars[k]->intensity[m]);
                }
            }
            progress.setValue(progress.value()+1);
            qApp->processEvents(QEventLoop::ExcludeUserInputEvents);
    //unwrap

            physD diff = phase[1]-phase[0];
            physD qual = visars[k]->contrast[1]*visars[k]->contrast[0];

            // QString methodName=visars[k]->settingsUi->method->currentText();
            physWave::unwrap_strategy strategy=physWave::QUALITY;
            // if (methodName=="H+V") {
            //     strategy=physWave::SIMPLE_HV;
            // } else if (methodName=="V+H") {
            //     strategy=physWave::SIMPLE_VH;
            // } else if (methodName=="Miguel") {
            //     strategy=physWave::MIGUEL;
            // } else if (methodName=="Mig+Qual") {
            //     strategy=physWave::MIGUEL_QUALITY;
            // } else if (methodName=="Quality") {
            //     strategy=physWave::QUALITY;
            // }

            physWave::phys_phase_unwrap(phase[0], qual, strategy, visars[k]->phaseUnwrap[0]);
            physWave::phys_phase_unwrap(diff,     qual, strategy, visars[k]->phaseUnwrap[1]);

            progress.setValue(progress.value()+1);
            qApp->processEvents(QEventLoop::ExcludeUserInputEvents);

            getPhase(k);

            progress.setValue(progress.value()+1);
            qApp->processEvents(QEventLoop::ExcludeUserInputEvents);

            updatePlot();
            progress.setValue(progress.value()+1);
            qApp->processEvents(QEventLoop::ExcludeUserInputEvents);

            visars[k]->settingsUi->doWaveButton->setIcon(QIcon(":icons/refresh.png"));
            visars[k]->settingsUi->doWaveButton->setProperty("needWave",false);

            tabVelocity->setTabIcon(k,QIcon());
            tabPhase->setTabIcon(k,QIcon());



            if (physDeghost){
                if (visars[k]->settingsUi->DeghostCheck->checkState()==1) {
                    visars[k]->ghostPhys=replacePhys(physDeghost,visars[k]->ghostPhys,false);
                } else if (visars[k]->settingsUi->DeghostCheck->checkState()==2) {
                    delete physDeghost;
                    if (nPhysExists(visars[k]->ghostPhys)) {
                        nparent->removePhys(visars[k]->ghostPhys);
                    }
                    visars[k]->ghostPhys=nullptr;
                }
            }

        } else {
            if (imgs[0] && imgs[1]) {
                DEBUG(imgs[0]->getH() << "," << imgs[0]->getW() << " " << imgs[1]->getH() << "," << imgs[1]->getW());
            } else {
                DEBUG("BIG ERROR! BIG ERROR! BIG ERROR! BIG ERROR! BIG ERROR! BIG ERROR! BIG ERROR! BIG ERROR! ");
            }
            statusBar()->showMessage("Size mismatch");
        }
    }
}

void Visar::getPhase() {
    for (unsigned int k=0;k<visars.size();k++){
        getPhase(k);
    }
    updatePlot();
}

void Visar::getPhase(unsigned int k) {
    if (k < visars.size() && visars[k]->fringeRect && visars[k]->fringeLine) {
        visars[k]->settingsUi->plotPhaseIntensity->clearGraphs();
        std::array<nPhysD*,2> imgs={{getPhysFromCombo(visars[k]->settingsUi->refImage),getPhysFromCombo(visars[k]->settingsUi->shotImage)}};

        if (imgs[0] && imgs[1] && imgs[0]->getSize() == imgs[1]->getSize()) {


            QRect geom2=visars[k]->fringeRect->getRect(imgs[0]);
            if (direction(k)!=0) {
                geom2=QRect(QPoint(geom2.top(),geom2.left()),QSize(geom2.height(),geom2.width()));
            }
            for (unsigned int m=0;m<2;m++) {
                visars[k]->cPhase[m].clear();
                visars[k]->cIntensity[m].clear();
                visars[k]->cContrast[m].clear();
            }
            visars[k]->time_phase.clear();
            visars[k]->cPhaseErr.clear();
            visars[k]->cReflErr.clear();

            int refIntShift= visars[k]->settingsUi->intensityShift->value();

            for (int j=geom2.top(); j<geom2.bottom(); j++) {
                visars[k]->time_phase  << j;
                visars[k]->cPhase[0]  << visars[k]->phaseUnwrap[0].point(geom2.center().x(),j,0)-visars[k]->phaseUnwrap[0].point(geom2.center().x(),geom2.top(),0);

                // i<geom2.right() summed width-1 pixels divided by width: the spread had a spurious term ~ |mean|/sqrt(width)
                // (the phase error grew with the fringe shift) and the means were biased by (width-1)/width;
                // QRect::right() is the last column. sqrt(<x^2>-<x>^2) replaced by two passes (no cancellation, no NaN)
                double meanIntRef=0.0;
                double meanIntShot=0.0;
                double contrastTmpRef=0.0;
                double contrastTmpShot=0.0;
                QVector<double> rowPhase, rowRefle;
                const double centerPhase=visars[k]->phaseUnwrap[1].point(geom2.center().x(),j,0);
                for (int i=geom2.left(); i<=geom2.right();i++) {
                    double intRef=(visars[k]->intensity[0].point(i,j-refIntShift,0)-visars[k]->settingsUi->offRef->value())*visars[k]->settingsUi->multRef->value();
                    double intShot=visars[k]->intensity[1].point(i,j,0)-visars[k]->settingsUi->offRef->value();

                    meanIntRef+=intRef;
                    meanIntShot+=intShot;

                    rowRefle << intShot/intRef;

                    contrastTmpRef+=visars[k]->contrast[0].point(i,j-refIntShift,0);
                    contrastTmpShot+=visars[k]->contrast[1].point(i,j,0);
                    // the 2D unwrap can leave some columns a whole fringe off (fringe jumps): each pixel is brought
                    // within half a fringe of the central column, which keeps its unwrapping
                    double dPhase=visars[k]->phaseUnwrap[1].point(i,j)-centerPhase;
                    rowPhase << centerPhase+dPhase-std::round(dPhase);
                }
                const double npix=std::max<qsizetype>(rowPhase.size(),1);
                // mean and spread over the window
                auto meanSpread=[npix](const QVector<double> &v) {
                    double mean=0.0, var=0.0;
                    for (double x : v) mean+=x;
                    mean/=npix;
                    for (double x : v) var+=(x-mean)*(x-mean);
                    return std::make_pair(mean, sqrt(var/npix));
                };
                const auto [phaseMean, phaseSpread]=meanSpread(rowPhase);

                meanIntRef/=npix;
                meanIntShot/=npix;
                contrastTmpRef/=npix;
                contrastTmpShot/=npix;

                visars[k]->cIntensity[0] << meanIntRef;
                visars[k]->cIntensity[1] << meanIntShot;
                visars[k]->cContrast[0]  << contrastTmpRef*visars[k]->settingsUi->multRef->value();
                visars[k]->cContrast[1]  << contrastTmpShot;
                // the phase of the shot: mean over the window (it was the value of the central column)
                visars[k]->cPhase[1]  << phaseMean;
                visars[k]->cPhaseErr << phaseSpread;
                visars[k]->cReflErr << meanSpread(rowRefle).second;


            }

            double buffer,bufferold,dummy=0.0;
            double offsetShift=0;
            if(visars[k]->cPhase[1].size()) {
                if (visars[k]->sweepCoeff.size() && visars[k]->sweepCoeff.front()>0) {
                    bufferold=visars[k]->cPhase[1].first();
                    for (int j=1;j<visars[k]->cPhase[1].size();j++){
                        buffer=visars[k]->cPhase[1][j];
                        if (fabs(buffer-bufferold)>0.5) dummy+=SIGN(bufferold-buffer);
                        bufferold=buffer;
                        visars[k]->cPhase[1][j]+=dummy;
                    }
                    offsetShift=visars[k]->cPhase[1].first();
                } else {
                    bufferold=visars[k]->cPhase[1].last();
                    for (int j=visars[k]->cPhase[1].size()-2;j>=0;j--){
                        buffer=visars[k]->cPhase[1][j];
                        if (fabs(buffer-bufferold)>0.5) dummy+=SIGN(bufferold-buffer);
                        bufferold=buffer;
                        visars[k]->cPhase[1][j]+=dummy;
                    }
                    offsetShift=visars[k]->cPhase[1].last();
                }
            }

            QPolygonF myLine;
            for (int i=0;i<visars[k]->cPhase[1].size();i++){
                double posx=geom2.x()+geom2.width()/2.0+(visars[k]->cPhase[1][i]+visars[k]->cPhase[0][i])*visars[k]->settingsUi->interfringe->value();
                double posy=visars[k]->time_phase[i];
                if (direction(k)==0) {		//fringes are vertical
                    myLine << QPointF(posx,posy);
                } else {
                    myLine << QPointF(posy,posx);
                }
            }
            visars[k]->fringeLine->setPoints(myLine);

            QCPGraph* graph;
            QPen pen;
            if (visars[k]->settingsUi->interfringe->value() != 0.0) {
                graph = visars[k]->settingsUi->plotPhaseIntensity->addGraph(visars[k]->settingsUi->plotPhaseIntensity->xAxis, visars[k]->settingsUi->plotPhaseIntensity->yAxis);
                graph->setName("Phase Visar "+QLocale().toString(k+1));
                pen.setColor(visars[k]->settingsUi->plotPhaseIntensity->yAxis->labelColor());
                graph->setPen(pen);
                graph->setData(visars[k]->time_phase,visars[k]->cPhase[1]);
            }

            visars[k]->velocityUi->offset->setTitle("Offset "+QLocale().toString(offsetShift));
            for (int j=0;j<visars[k]->cPhase[1].size();j++){
                if (direction(k)!=0) {		//fringes are vertical
                    visars[k]->cPhase[1][j] = offsetShift-visars[k]->cPhase[1][j];
                } else {
                    visars[k]->cPhase[1][j] = visars[k]->cPhase[1][j]-offsetShift;
                }
            }

            for (unsigned int m=0;m<2;m++) {

                pen.setStyle((m==1?Qt::SolidLine : Qt::DashLine));


                graph = visars[k]->settingsUi->plotPhaseIntensity->addGraph(visars[k]->settingsUi->plotPhaseIntensity->xAxis, visars[k]->settingsUi->plotPhaseIntensity->yAxis2);
                graph->setName("Intensity Visar "+QLocale().toString(k+1) + " " + (m==0?"ref":"shot"));
                pen.setColor(visars[k]->settingsUi->plotPhaseIntensity->yAxis2->labelColor());
                graph->setPen(pen);
                graph->setData(visars[k]->time_phase,visars[k]->cIntensity[m]);

                graph = visars[k]->settingsUi->plotPhaseIntensity->addGraph(visars[k]->settingsUi->plotPhaseIntensity->xAxis, visars[k]->settingsUi->plotPhaseIntensity->yAxis3);
                graph->setName("Contrast Visar "+QLocale().toString(k+1) + " " + (m==0?"ref":"shot"));
                pen.setColor(visars[k]->settingsUi->plotPhaseIntensity->yAxis3->labelColor());
                graph->setPen(pen);
                graph->setData(visars[k]->time_phase,visars[k]->cContrast[m]);

            }
            visars[k]->settingsUi->plotPhaseIntensity->rescaleAxes();
            visars[k]->settingsUi->plotPhaseIntensity->replot();
        }
    }
}

void
Visar::export_txt_multiple() {
    QString fnametmp=QFileDialog::getSaveFileName(this,tr("Save VISARs and SOP"),property("NeuSave-fileTxt").toString(),tr("Text files (*.txt *.csv);;Any file (*)"));
    if (!fnametmp.isEmpty()) {
        setProperty("NeuSave-fileTxt", fnametmp);
        QFile t(fnametmp);
        if (!t.open(QIODevice::WriteOnly| QIODevice::Text)) {
            statusBar()->showMessage(tr("Cannot write ")+fnametmp+": "+t.errorString());
            return;
        }
        QTextStream out(&t);
        for (unsigned int k=0;k<visars.size();k++){
            out << export_one(k);
            out << Qt::endl << Qt::endl;
        }
        out << export_sop();
        t.close();
        statusBar()->showMessage(tr("Export in file:")+fnametmp);
    }
}

void
Visar::export_txt() {
    QString title=tr("Export ");
    switch (tabs->currentIndex()) {
        case 0:
            title=tr("VISAR ")+QLocale().toString(tabPhase->currentIndex()+1);
            break;
        case 1:
            title=tr("VISAR ")+QLocale().toString(tabVelocity->currentIndex()+1);
            break;
        case 2:
            title=tr("SOP");
            break;
    }
    QString fnametmp=QFileDialog::getSaveFileName(this,tr("Save ")+title,property("NeuSave-fileTxt").toString(),tr("Text files (*.txt *.csv);;Any file (*)"));
    if (!fnametmp.isEmpty()) {
        setProperty("NeuSave-fileTxt", fnametmp);
        QFile t(fnametmp);
        if (!t.open(QIODevice::WriteOnly| QIODevice::Text)) {
            statusBar()->showMessage(tr("Cannot write ")+fnametmp+": "+t.errorString());
            return;
        }
        QTextStream out(&t);
        switch (tabs->currentIndex()) {
            case 0:
                out << export_one(tabPhase->currentIndex());
                break;
            case 1:
                out << export_one(tabVelocity->currentIndex());
                break;
            case 2:
                out << export_sop();
                break;
            default:
                break;
        }
        t.close();
        statusBar()->showMessage(tr("Export in file:")+fnametmp);
    }
}

void
Visar::export_clipboard() {
    QClipboard *clipboard = QApplication::clipboard();
    switch (tabs->currentIndex()) {
        case 0:
            clipboard->setText(export_one(tabPhase->currentIndex()));
            statusbar->showMessage(tr("Points copied to clipboard ")+tabPhase->tabText(tabPhase->currentIndex()));
            break;
        case 1: {
                QString txt("");
                for (unsigned int k=0;k<visars.size();k++){
                    txt += export_one(k)+"\n\n";
                }
                clipboard->setText(txt);
                statusbar->showMessage(tr("Points copied to clipboard ")+QLocale().toString(visars.size())+" visars");
                break;
            }
        case 2:
            clipboard->setText(export_sop());
            statusbar->showMessage(tr("Points copied to clipboard SOP"));
            break;
        default:
            break;
    }
}

QString Visar::export_sop() {
    QString out;
    if (enableSOP->isChecked()) {
        out += QString("#SOP Origin         : %L1\n").arg(sopOrigin->value());
        out += QString("#SOP Offset         : %L1\n").arg(sopTimeOffset->value());
        out += QString("#Center & magnif.   : %L1 %L2\n").arg(physOriginSpace->value()).arg(magnification->value());
        out += QString("#SOP Time scale     : %L1\n").arg(sopScale->text());
        out += QString("#SOP Direction      : %L1\n").arg(sopDirection->currentIndex()==0 ? "Vertical" : "Horizontal");
        out += QString("#Reflectivity       : %L1\n").arg(whichRefl->currentText());
        out += QString("#Calib              : %L1 %L2\n").arg(sopCalibT0->value()).arg(sopCalibA->value());
        QRectF geom2=sopRect->getRectF();
        out += QString("#Region (px)        : ") + QString::number(geom2.left())+" "+QString::number(geom2.right())+" "+QString::number(geom2.top())+" "+QString::number(geom2.bottom())+"\n";
        out += QString("#Time\tCounts\tT(R)\tT(R=0)\n");

        for (int i=0;i<time_sop.size();i++) {
            out += QLocale().toString(time_sop[i])+ " ";
            for (unsigned int j=0;j<sopCurve.size();j++) {
                double val=sopCurve[j][i];
                out+=(val>=0?"+":"-")+QLocale().toString(fabs(val),'E',4)+ " ";
            }
            out += "\n";
        }
    }
    return out;
}

// the calculated data (python: Pan.results(what)): the columns of the exports, as arrays
// {"visar": [{"name", "enabled", "time", "velocity", ...} one per VISAR], "sop": {"time", "counts", ...}}.
// what: "sop" for the SOP alone, the number of a VISAR (0 for the first) or its name ("Visar1") for that VISAR alone
QVariantMap Visar::results(QVariant what) {
    auto list = [](const QVector<double> &vec) { return QVariant::fromValue(QList<double>(vec)); };
    QVariantList visarList;
    for (auto &c : visars) {
        QVariantMap one;
        one["name"]=tabPhase->tabText(c->k);
        one["enabled"]=c->velocityUi->enableVisar->isChecked();
        // velocity (time of the sweep)
        one["time"]=list(c->time_vel);
        one["velocity"]=list(c->velocity);
        one["velocityError"]=list(c->velError);
        one["reflectivity"]=list(c->reflectivity);
        one["reflectivityError"]=list(c->reflError);
        one["quality"]=list(c->quality);
        // phase (pixels along the time axis of the image)
        one["pixel"]=list(c->time_phase);
        one["shift"]=list(c->cPhase[1]);
        one["shiftError"]=list(c->cPhaseErr);
        one["shiftReference"]=list(c->cPhase[0]);
        one["intensityReference"]=list(c->cIntensity[0]);
        one["intensityShot"]=list(c->cIntensity[1]);
        one["contrastReference"]=list(c->cContrast[0]);
        one["contrastShot"]=list(c->cContrast[1]);
        visarList.append(one);
    }
    QVariantMap ret;
    ret["visar"]=visarList;
    if (enableSOP->isChecked()) {
        QVariantMap sop;
        sop["time"]=list(time_sop);
        sop["counts"]=list(sopCurve[0]);
        // the temperature with the reflectivity of the VISARs, or without (where there is none): 0 in the other
        sop["temperature"]=list(sopCurve[1]);
        sop["temperatureNoReflectivity"]=list(sopCurve[2]);
        ret["sop"]=sop;
    }
    if (what.isValid()) {
        if (what.toString().compare("sop",Qt::CaseInsensitive)==0) return ret.value("sop").toMap();
        bool isNumber=false;
        int k=what.toInt(&isNumber);
        for (int i=0; !isNumber && i<(int)visars.size(); i++) {
            if (tabPhase->tabText(i).compare(what.toString(),Qt::CaseInsensitive)==0) k=i, isNumber=true;
        }
        if (isNumber && k>=0 && k<visarList.size()) return visarList[k].toMap();
        return QVariantMap();
    }
    return ret;
}

QString Visar::export_one(unsigned int k) {
    QString out;
    if (k<visars.size()) {
        if (visars[k]->velocityUi->enableVisar->isChecked()) {
            out += "#VISAR " + QLocale().toString(k+1) + "\n";
            out += QString("#Offset shift       : %L1 (%L2)\n").arg(visars[k]->velocityUi->offsetShift->value()).arg(visars[k]->velocityUi->offset->title());
            out += QString("#Sensitivity        : %L1\n").arg(visars[k]->settingsUi->sensitivity->value());
            out += QString("#Slit               : %L1\n").arg(visars[k]->settingsUi->resolution->value());
            out += QString("#Interfr. & angle   : %L1 %L2\n").arg(visars[k]->settingsUi->interfringe->value()).arg(visars[k]->settingsUi->angle->value());
            out += QString("#Intensity params   : %L1 %L2 %L3\n").arg(visars[k]->settingsUi->offRef->value()).arg(visars[k]->settingsUi->intensityShift->value()).arg(visars[k]->settingsUi->multRef->value());
            out += QString("#Reflectivity       : %L1 %L2\n").arg(visars[k]->velocityUi->reflOffset->value()).arg(visars[k]->velocityUi->reflRef->value());
            out += QString("#Sweep Time         : %L1 %L2\n").arg(visars[k]->settingsUi->physScaleType->currentText()).arg(visars[k]->settingsUi->physScale->text());
            out += QString("#Time zero & delay  : %L1 %L2\n").arg(visars[k]->velocityUi->physOrigin->value()).arg(visars[k]->velocityUi->offsetTime->value());
            out += QString("#Center & magnif.   : %L1 %L2\n").arg(visars[k]->settingsUi->physOriginSpace->value()).arg(visars[k]->settingsUi->magnification->value());
            out += QString("#Jumps              : %L1\n").arg(visars[k]->velocityUi->jumpst->text());
            QRectF geom2=visars[k]->fringeRect->getRectF();
            out += QString("#Region (px)        : ") + QString::number(geom2.left())+" "+QString::number(geom2.right())+" "+QString::number(geom2.top())+" "+QString::number(geom2.bottom())+"\n";
            out += QString("# Time       Velocity    ErrVel      Reflect     ErrRefl     Quality     Pixel       Shift       ErrShift    RefInt      ShotInt     RefContr    ShotContr.\n");
            // all the columns have the same length only after updatePlot: the shortest (it read past the end)
            VisarChannel &c=*visars[k];
            const int n=std::min({c.time_phase.size(), c.time_vel.size(), c.velocity.size(), c.velError.size(),
                                  c.reflectivity.size(), c.reflError.size(), c.quality.size(), c.cPhase[1].size(),
                                  c.cPhaseErr.size(), c.cIntensity[0].size(), c.cIntensity[1].size(),
                                  c.cContrast[0].size(), c.cContrast[1].size()});
            for (int j=0;j<n;j++) {
                QVector<double> values {visars[k]->time_vel[j],visars[k]->velocity[j], visars[k]->velError[j],
                            visars[k]->reflectivity[j], visars[k]->reflError[j], visars[k]->quality[j],
                            visars[k]->time_phase[j],
                            visars[k]->cPhase[1][j],visars[k]->cPhaseErr[j],
                            visars[k]->cIntensity[0][j], visars[k]->cIntensity[1][j],
                            visars[k]->cContrast[0][j],visars[k]->cContrast[1][j]};
                foreach (double val, values) {
                    out+=(val>=0?"+":"-")+QLocale().toString(fabs(val),'E',4)+ " ";
                }
                out += '\n';
            }
        }
    }
    return out;
}

void Visar::copy_image() {
    switch (tabs->currentIndex()) {
        case 0:
            if (tabPhase->currentIndex()>=0 && tabPhase->currentIndex()<(int)visars.size())
                visars[tabPhase->currentIndex()]->settingsUi->plotPhaseIntensity->copy_image();
            statusbar->showMessage("Phase image copied to clipboard");
            break;
        case 1:
            plotVelocity->copy_image();
            statusbar->showMessage("Velocity image copied to clipboard");
            break;
        case 2:
            sopPlot->copy_image();
            statusbar->showMessage("SOP image copied to clipboard");
            break;
    }
}
