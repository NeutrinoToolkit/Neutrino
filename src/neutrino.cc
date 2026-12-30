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


#include "nVersion.h"
#include "nSettings.h"
#include "nPhysHdf5.h"
#include <QMetaObject>
#include <QtSvg>
#include <QDirIterator>
#include <QUuid>
#include <QToolButton>
#include <QPrintDialog>
#include <QVector>
#include <QList>

#include "nPhysImageF.h"
#include "nPhysFormats.h"

#include "neutrino.h"
#include "nRecorderWin.h"
#include <omp.h>
// #include "nApp.h"
#include "nCore.h"

#include "nView.h"
// #include "nPluginLoader.h"
#include "nPanPlug.h"
#include "nPreferences.h"
#include "nOpenRAW.h"
#include "nHelp.h"
#include <limits>

#include "ui_nAbout.h"

neutrino::~neutrino()
{
    currentBuffer=nullptr;
    foreach (nPhysD *phys, physList) {
        delete phys;
    }
}

/// Creator
neutrino::neutrino():
    currentBuffer(nullptr),
    recorder(nullptr)
{
    // the first window initialises what the windows share (icon theme before setupUi)
    nCore::self();
    setupUi(this);
    setAcceptDrops(true);
    recorder=new nRecorder(this);

    setProperty("winId",qApp->property("numWin").toInt()+1);
    qApp->setProperty("numWin",property("winId"));

    setProperty("NeuSave-gamma",1);

    setWindowTitle(property("winId").toString()+QString(": Neutrino"));

    QString menuTransformationDefault=nSettings().value("menuTransformationDefault", "").toString();
    foreach (QAction * act, menuTransformation->actions()) {
        if (!menuTransformationDefault.isEmpty()) {
            if (act->text()==menuTransformationDefault) {
                menuTransformation->setDefaultAction(act);
                updateMenuButtons();
            }
        } else if (act->icon().cacheKey()==actionFlipRotate->icon().cacheKey()) {
            menuTransformation->setDefaultAction(act);
        }
    }
    connect(actionFlipRotate, &QAction::triggered, this, &neutrino::menuFlipRotate);

    QString defualtActionPath=nSettings().value("defualtActionPath", "Rectangle").toString();

    foreach (QAction * act, menuPath->actions()) {
        if (!defualtActionPath.isEmpty()) {
            if (act->text()==defualtActionPath) {
                menuPath->setDefaultAction(act);
                updateMenuButtons();
            }
        } else if (act->icon().cacheKey()==actionPaths->icon().cacheKey()) {
            menuPath->setDefaultAction(act);
        }
    }
    connect(actionPaths, &QAction::triggered, this, &neutrino::menuPaths);

    // the paths and flip/rotate buttons of the toolbar: a click repeats the last choice, their arrow shows the menu
    // (it was only a click with a modifier, hard to find)
    for (auto [action, menu] : {std::pair{actionPaths, menuPath}, std::pair{actionFlipRotate, menuTransformation}}) {
        if (QToolButton *button = qobject_cast<QToolButton*>(toolBar->widgetForAction(action))) {
            button->setMenu(menu);
            button->setPopupMode(QToolButton::MenuButtonPopup);
        }
    }
    updateMenuButtons();


    connect(actionLine, &QAction::triggered, this, &neutrino::createDrawLine);
    connect(actionRect, &QAction::triggered, this, &neutrino::createDrawRect);
    connect(actionPoint, &QAction::triggered, this, &neutrino::createDrawPoint);
    connect(actionEllipse, &QAction::triggered, this, &neutrino::createDrawEllipse);

    connect(actionNew, &QAction::triggered, this, &neutrino::fileNew);
    // connect(actionOpen, &QAction::triggered, this, [this]() { this->fileOpen(); });
    connect(actionOpen, &QAction::triggered, this, [this]() { nRecorder::UserScope user(this); this->fileOpen(); });
    connect(actionOpen_RAW, &QAction::triggered, this, &neutrino::openRAW);
    connect(actionSave, &QAction::triggered, this, qOverload<>(&neutrino::fileSave));

    connect(actionReopen_to_saved, &QAction::triggered, this, &neutrino::fileReopen);

    connect(actionSave_Session, &QAction::triggered, this, [this]() { this->saveSession(); });

    connect(actionExport, &QAction::triggered, this, qOverload<>(&neutrino::exportGraphics));
    connect(actionExport_all, &QAction::triggered, this, &neutrino::exportAllGraphics);
    connect(actionExport_all_original_name, &QAction::triggered, this, &neutrino::exportAllGraphicsOriginalName);
    connect(actionPrint, &QAction::triggered, this, &neutrino::print);

    // connect(actionQuit, SIGNAL(triggered()), qApp, SLOT(closeAllWindows())) ;
    // only the Neutrino windows (QApplication::closeAllWindows would also close the other windows of a library user)
    connect(actionQuit, &QAction::triggered, nCore::self(), &nCore::closeAllWindows);

    // connect(actionClose, SIGNAL(triggered()), this, SLOT(close()));
    // the close shortcut of the menu (on macOS also in the pans) closes the active window: it was in closeEvent,
    // but there it cancelled QApplication::quit (which closes all the windows) when a pan was the active window
    connect(actionClose, &QAction::triggered, this, [this]() {
        QWidget *active=QApplication::activeWindow();
        if (active && active!=this) {
            active->close();
        } else {
            close();
        }
    });
    connect(actionAbout, &QAction::triggered, this, &neutrino::about);
    actionHelp->setShortcuts(QKeySequence::HelpContents); // F1 (⌘? on macOS)
    connect(actionHelp, &QAction::triggered, this, [this]() { nHelp::showPage(QString(), this); });
    // the help at the right of the toolbar, after a spacer: the plugin buttons go before them (addPluginActions
    // inserts a button before the first action with a larger plugin-order)
    {
        QWidget *spacer=new QWidget(toolBar);
        spacer->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
        toolBar->addWidget(spacer)->setProperty("plugin-order",std::numeric_limits<int>::max());
        toolBar->addAction(actionHelp);
        actionHelp->setProperty("plugin-order",std::numeric_limits<int>::max());
    }
    // (was the plugin Shortcuts)
    connect(actionShortcuts, &QAction::triggered, this, [this]() { nHelp::showPage("Shortcuts", this); });
    connect(actionPreferences, &QAction::triggered, this, &neutrino::Preferences);


    connect(actionPrev_Buffer, &QAction::triggered, my_view, &nView::prevBuffer);
    connect(actionNext_Buffer, &QAction::triggered, my_view, &nView::nextBuffer);

    connect(actionClose_Buffer, &QAction::triggered, this, &neutrino::closeCurrentBuffer, Qt::UniqueConnection);

    connect(actionShow_mouse, &QAction::triggered, my_view, &nView::nextMouseShape);

    connect(actionRescale99, &QAction::triggered, my_view, &nView::rescale99);
    connect(actionRescale_max, &QAction::triggered, my_view, [r=my_view]() { r->rescaleColor(); });

    connect(actionShow_less_pixels, &QAction::triggered, my_view, &nView::rescaleLess);
    connect(actionShow_more_pixels, &QAction::triggered, my_view, &nView::rescaleMore);

    connect(actionShow_ruler, &QAction::triggered, my_view, &nView::toggleRuler);
    connect(actionShow_grid, &QAction::triggered, my_view, &nView::toggleGrid);

    connect(actionRotate_left, &QAction::triggered, this, &neutrino::rotateLeft);
    connect(actionRotate_right, &QAction::triggered, this, &neutrino::rotateRight);
    connect(actionFlip_up_down, &QAction::triggered, this, &neutrino::flipUpDown);
    connect(actionFlip_left_right, &QAction::triggered, this, &neutrino::flipLeftRight);
    connect(actionTranspose, &QAction::triggered, this, &neutrino::transpose);

    connect(actionSet_origin, &QAction::triggered, my_view, &nView::setMouseOrigin);
    // (Alt with Ctrl+0 never triggered the Ctrl+0 shortcut): its own action
    connect(actionSet_origin_all, &QAction::triggered, my_view, &nView::setMouseOriginAll);

    connect(actionZoom_in, &QAction::triggered, my_view, &nView::zoomIn);
    connect(actionZoom_out, &QAction::triggered, my_view, &nView::zoomOut);
    connect(actionZoom_eq, &QAction::triggered, my_view, &nView::zoomEq);

    connect(actionIncrement, &QAction::triggered, my_view, &nView::incrGamma);
    connect(actionDecrement, &QAction::triggered, my_view, &nView::decrGamma);
    connect(actionReset, &QAction::triggered, my_view, &nView::resetGamma);
    connect(actionCycle_over_items, &QAction::triggered, my_view, &nView::cycleOverItems);

    connect(actionNext_LUT, &QAction::triggered, my_view, &nView::nextColorTable);
    connect(actionPrevious_LUT, &QAction::triggered, my_view, &nView::previousColorTable);

    // connect(actionPlugin, SIGNAL(triggered()), this, SLOT(loadPlugin()));


    connect(actionLockColors, &QAction::toggled, my_view, &nView::setLockColors);

    connect(actionCopy, &QAction::triggered, my_view, &nView::copyImage);
    connect(actionExport_pixmap, &QAction::triggered, my_view, &nView::exportPixmap);

    statusbar->addPermanentWidget(sbarra, 0);

    setAttribute(Qt::WA_DeleteOnClose);
    setCentralWidget(centralwidget);

    connect(my_view, &nView::mouseposition, this, &neutrino::mouseposition);
    connect(my_view, &nView::mousePressEvent_sig, this, &neutrino::mouseClickPosition);
    connect(my_view, &nView::zoomChanged, this, &neutrino::zoomChanged);
    connect(my_view, &nView::bufferChanged, this, &neutrino::emitBufferChanged);
    connect(my_view, &nView::updatecolorbar, statusbar, [this](QString msg) { statusbar->showMessage(msg); });

    //recent file stuff

    nSettings my_set;
    my_set.beginGroup("nPreferences");
    for (int i = 0; i < my_set.value("MaxRecentFiles",20).toInt(); ++i) {
        QAction *act = new QAction(this);
        act->setVisible(false);
        connect(act, &QAction::triggered, this, &neutrino::openRecentFile);
        menuOpen_Recent->addAction(act);
        recentFileActs << act;
    }
    my_set.endGroup();

    menuOpen_Recent->addSeparator();
    QAction *act = new QAction("Clear Menu", this);
    act->setVisible(true);
    connect(act, &QAction::triggered, this, &neutrino::clearRecentFile);
    menuOpen_Recent->addAction(act);

    updateRecentFileActions();

    loadDefaults();

    show();

    // plugins
    // scanPlugins();
    addPluginActions();

    // the python recorder (File menu, neutrino.ui): its window and a mark in the status bar while it records
    // (the label is made here: Designer cannot put widgets in a status bar)
    connect(actionPython_recorder, &QAction::triggered, this, &neutrino::showRecorder);
    connect(actionCopy_image_python, &QAction::triggered, this, &neutrino::copyImageScript);
    // QLabel *recordingLabel=new QLabel(tr("\u25CF recording python"), this);
    // recordingLabel->setStyleSheet("color: red");
    // recordingLabel->setToolTip(tr("File > Python recorder"));
    // just a red dot (the text is in the tooltip)
    QLabel *recordingLabel=new QLabel(this);
    recordingLabel->setFixedSize(10,10);
    recordingLabel->setStyleSheet("background-color: red; border-radius: 5px");
    recordingLabel->setToolTip(tr("Recording python (File > Python recorder)"));
    recordingLabel->hide();
    statusBar()->addPermanentWidget(recordingLabel);
    connect(recorder, &nRecorder::recordingChanged, recordingLabel, &QLabel::setVisible);


    // autosave config
    QTimer *timerSaveDefaults =  new QTimer(this);
    connect(timerSaveDefaults, &QTimer::timeout, this, &neutrino::saveDefaults);
    timerSaveDefaults->start(60000); // 1 min

    for (int i=0; i<metaObject()->methodCount(); i++){
        if (strcmp(metaObject()->method(i).typeName(),"nGenericPan*")==0 && metaObject()->method(i).parameterCount() == 0 )
            qDebug() << metaObject()->method(i).name() << metaObject()->method(i).methodSignature();
    }

    // nApp *napp(qobject_cast<nApp*> (qApp));
    //
    // actionLog_info->setChecked(napp->log_win.isVisible());
    // connect (actionLog_info, SIGNAL(toggled(bool)), &(napp->log_win), SLOT(setVisible(bool)));
    //
    // connect(actionCheck_for_updates, SIGNAL(triggered()),napp,SLOT(checkUpdates()));
    nCore *core=nCore::self();

    actionLog_info->setChecked(core->logWin()->isVisible());
    connect(actionLog_info, &QAction::toggled, core->logWin(), &QWidget::setVisible);

    connect(actionCheck_for_updates, &QAction::triggered, core, &nCore::checkUpdates);

    // the next lines should be useful once we get rid of the plugin stuff...
//#define xxstring(s) xstring(s)
//#define xstring(s) #s
//    QString lista(xxstring(NEU_PLUGIN_LIST));
//    QStringList lista2=lista.split(" ",QString::SkipEmptyParts);
//    for(auto &l : lista2) {
//        qDebug() << l;
//        int id = QMetaType::type((l+"*").toStdString().c_str());
//        if (id != QMetaType::UnknownType) {
//            qDebug() << id;
//        }
//    }
}

void neutrino::scanDir(QString dirpath, QString pattern)
{
    qDebug() << "Scanning: " << pattern << dirpath;
    QDir dir(dirpath);
    dir.setNameFilters(QStringList(pattern));
    foreach (QFileInfo my_info, dir.entryInfoList(QDir::Files | QDir::Readable | QDir::NoDotAndDotDot)) {
        qDebug() << my_info.absoluteFilePath();
        fileOpen(my_info.absoluteFilePath());
    }

    foreach (QFileInfo my_info, dir.entryInfoList(QDir::AllDirs | QDir::NoDotAndDotDot | QDir::NoSymLinks)) {
        scanDir(my_info.absoluteFilePath(), pattern);
    }
}

void neutrino::on_actionOpen_Glob_triggered () {
    QString dirName = QFileDialog::getExistingDirectory(this,tr("Change glob directory"),property("NeuSave-globdir").toString());
    if (!dirName.isEmpty()) {
        bool ok;
        QString globstring = QInputDialog::getText(this, dirName,tr("Pattern"), QLineEdit::Normal, property("NeuSave-globstring").toString(), &ok);
        if (ok) {

            setProperty("NeuSave-globdir",dirName);
            setProperty("NeuSave-globstring",globstring);

            foreach (QString my_filter, globstring.split(";")) {
                scanDir(dirName, my_filter.trimmed());
            }
        }

    }
}



bool neutrino::event(QEvent *event) {
    if (event->type()==QEvent::DeferredDelete) nCore::disconnectChildren(this);
    return QMainWindow::event(event);
}

void neutrino::contextMenuEvent (QContextMenuEvent *ev) {
    QMenu *my_menu=new QMenu(this);
    my_menu->setAttribute(Qt::WA_DeleteOnClose);
    foreach(QAction *act, menubar->actions()) {
        my_menu->addAction(act);
    }
    my_menu->exec(ev->globalPos());

}

// icon and tooltip of the paths and flip/rotate buttons from the default action of their menu
void neutrino::updateMenuButtons() {
    const QString modifier=QKeySequence(Qt::SHIFT).toString(QKeySequence::NativeText).remove('+');
    for (auto [action, menu] : {std::pair{actionPaths, menuPath}, std::pair{actionFlipRotate, menuTransformation}}) {
        if (QAction *def=menu->defaultAction()) {
            action->setIcon(def->icon());
            action->setToolTip(tr("%1 (click). Arrow or %2+click: %3").arg(def->text().remove('&'), modifier,
                               action==actionPaths ? tr("other paths") : tr("other flips and rotations")));
        }
    }
}

void neutrino::menuPaths() {
    if ( QApplication::keyboardModifiers()!=Qt::NoModifier) {
        menuPath->exec(QCursor::pos());
    } else {
        menuPath->defaultAction()->trigger();
    }
}

void neutrino::menuFlipRotate() {
    if ( QApplication::keyboardModifiers()!=Qt::NoModifier) {
        menuTransformation->exec(QCursor::pos());
    } else {
        menuTransformation->defaultAction()->trigger();
    }
}

void neutrino::rotateLeft() {
    menuTransformation->setDefaultAction(actionRotate_left);
    if (currentBuffer) {
        physMath::phys_rotate_left(*dynamic_cast<physD*>(currentBuffer));
        currentBuffer->reset_display();
        showPhys();
    }
    updateMenuButtons();
    nSettings().setValue("menuTransformationDefault",menuTransformation->defaultAction()->text());

}

void neutrino::rotateRight() {
    menuTransformation->setDefaultAction(actionRotate_right);
    if (currentBuffer) {
        physMath::phys_rotate_right(*dynamic_cast<physD*>(currentBuffer));
        currentBuffer->reset_display();
        showPhys();
    }
    updateMenuButtons();
    nSettings().setValue("menuTransformationDefault",menuTransformation->defaultAction()->text());
}

void neutrino::flipUpDown() {
    menuTransformation->setDefaultAction(actionFlip_up_down);
    if (currentBuffer) {
        physMath::phys_flip_ud(*dynamic_cast<physD*>(currentBuffer));
        currentBuffer->reset_display();
        showPhys();
    }
    nSettings().setValue("menuTransformationDefault",menuTransformation->defaultAction()->text());
    updateMenuButtons();
}

void neutrino::flipLeftRight() {
    menuTransformation->setDefaultAction(actionFlip_left_right);
    if (currentBuffer) {
        physMath::phys_flip_lr(*dynamic_cast<physD*>(currentBuffer));
        currentBuffer->reset_display();
        showPhys();
    }
    nSettings().setValue("menuTransformationDefault",menuTransformation->defaultAction()->text());
    updateMenuButtons();
}

void neutrino::transpose() {
    menuTransformation->setDefaultAction(actionTranspose);
    if (currentBuffer) {
        physMath::phys_transpose(*dynamic_cast<physD*>(currentBuffer));
        currentBuffer->reset_display();
        showPhys();
    }
    nSettings().setValue("menuTransformationDefault",menuTransformation->defaultAction()->text());
    updateMenuButtons();
}

nPhysD* neutrino::getBuffer(int i) {
    return physList.value(i);
}

nPhysD* neutrino::getBuffer(QString name) {
    for(auto &phys : getBufferList()) {
        if (phys->getShortName() == name.toStdString() || phys->getName() == name.toStdString() )
            return phys;
    }
    return nullptr;
}

nPhysD* neutrino::getBufferById(QString id) {
    if (id.isEmpty()) return nullptr;
    for(auto &phys : getBufferList()) {
        if (QString::fromStdString(phys->getId()) == id) return phys;
    }
    return nullptr;
}

// ------------------ PLUGINS -----------------------

// The plugins are compiled into libNeutrino and registered by NEUTRINO_PLUGIN (nPanPlug.h).
// scanPlugins (the plugin directories, also those of the preferences) and loadPlugin (actionPlugin: a plugin file)
// went with the dynamic plugins (nPluginLoader)

// the menu of a plugin: "File;Scripting" is the submenu Scripting of File, created if missing (a new menu of the
// menubar goes before Help); empty: Analysis. Was nPluginLoader::getMenu
QMenu* neutrino::pluginMenu(QString menuEntry) {
    QPointer<QMenu> my_menu;

    if (menuEntry.isEmpty()) {
        my_menu=menuAnalysis;
    } else {
        QStringList my_list=menuEntry.split(";");
        // need a QWidget because it might be a QToolBar or QMenu
        QWidget *parentMenu=menubar;
        for (int i=0; i<my_list.size(); i++) {
            bool found=false;
            foreach (QMenu *menu, parentMenu->findChildren<QMenu*>()) {
                if (menu->title()==my_list.at(i) || menu->objectName()==QString("menu"+my_list.at(i))) {
                    found=true;
                    parentMenu = my_menu = menu;
                    break;
                }
            }
            if (!found) {
                if (qobject_cast<QMenuBar*>(parentMenu)) {
                    // looking for help menu to insert this before
                    QAction *menuHelp=nullptr;
                    foreach (QMenu *menu, parentMenu->findChildren<QMenu*>()) {
                        if (menu->title() == "Help") {
                            menuHelp=menu->menuAction();
                            break;
                        }
                    }
                    if (menuHelp) {
                        my_menu=new QMenu(my_list.at(i),parentMenu);
                        (qobject_cast<QMenuBar*>(parentMenu))->insertMenu(menuHelp,my_menu);
                    } else {
                        my_menu=(qobject_cast<QMenuBar*>(parentMenu))->addMenu(my_list.at(i));
                    }
                } else if(qobject_cast<QMenu*>(parentMenu)) {
                    my_menu=(qobject_cast<QMenu*>(parentMenu))->addMenu(my_list.at(i));
                }
                my_menu->setTitle(my_list.at(i));
                parentMenu = my_menu;
            }
        }
    }
    return my_menu;
}

// a menu entry for every plugin, and a toolbar button for those with an icon (placed by their order).
// Was the constructor of nPluginLoader
void neutrino::addPluginActions() {
    for (auto &plug : nPanPlug::all()) {
        const QString name_plugin=plug.name;
        const QIcon icon_plugin=plug.icon();
        const QKeySequence shortcut_key=plug.shortcut();
        auto create=plug.create;

        if (!icon_plugin.isNull()) {
            QToolButton *my_button = new QToolButton(toolBar);
            QPointer<QAction> my_action;
            foreach (QAction  *my_action_tmp, toolBar->actions()) {
                QVariant  var=my_action_tmp->property("plugin-order");
                if (var.toInt() > plug.order) {
                    my_action = toolBar->insertWidget(my_action_tmp,my_button);
                    break;
                }
            }
            if(!my_action) {
                my_action = toolBar->addWidget(my_button);
            }
            my_action->setProperty("plugin-order",plug.order);
            // connect (my_action, &QAction::triggered, this, [this, create]() { create(this); });
            connect (my_action, &QAction::triggered, this, [this, create]() { nRecorder::UserScope user(this); create(this); });
            my_button->setDefaultAction(my_action);
            my_action->setText(name_plugin);
            my_action->setIcon(icon_plugin);
            if (!shortcut_key.isEmpty()) {
                my_action->setToolTip(my_action->toolTip()+" ["+shortcut_key.toString(QKeySequence::NativeText)+"]");
            }
        }

        QMenu *my_menu=pluginMenu(plug.menuEntry);
        QAction *my_action = new QAction(icon_plugin, QString(name_plugin).replace("_"," "), this);
        my_action->setShortcut(shortcut_key);
        my_action->setToolTip(my_action->toolTip()+" "+ shortcut_key.toString(QKeySequence::NativeText));
        my_action->setProperty("neuPlugin",true);
        // connect (my_action, &QAction::triggered, this, [this, create]() { create(this); });
        connect (my_action, &QAction::triggered, this, [this, create]() { nRecorder::UserScope user(this); create(this); });
        my_menu->addAction(my_action);
    }
}

void neutrino::emitBufferChanged(nPhysD *my_phys) {
    // (no QApplication::processEvents(): see nView::showPhys)
    if (my_phys) {
        double gamma_val=1.0;
        if (nPhysExists(my_phys)) {
            gamma_val=my_phys->gamma();
        }

        gamma->setText(QString(QChar(0x03B3))+" "+QString(gamma_val<1? "1/"+ QLocale().toString(int(1.0/gamma_val)) : QLocale().toString(int(gamma_val))));

        QString winName=QString::fromUtf8(my_phys->getShortName().c_str());
        winName.prepend(property("winId").toString()+QString(":")+QLocale().toString(indexOf(my_phys))+QString(" "));

        QString mypath=QString::fromUtf8(my_phys->getFromName().c_str());
        winName.append(QString(" ")+mypath);
        setWindowTitle(winName);

        if (my_phys->getType()==PHYS_FILE || my_phys->getType()==PHYS_RFILE) {
            setWindowFilePath(mypath);
        } else {
            setWindowFilePath("");
        }
    }
    my_view->update();
    emit bufferChanged(my_phys);
}

void neutrino::emitPanAdd(nGenericPan* pan) {
    QAction *act = new QAction(pan->windowTitle(),this);
    //    QAction *act = new QAction(pan->panName().replace("_"," "),this);
    QVariant v;
    v.setValue(pan);
    act->setData(v);
    connect(act, &QAction::triggered, pan, &nGenericPan::raiseIt);
    menuWindow->addAction(act);

    panList.removeAll(pan);
    panList.append(pan);
    emit panAdd(pan);
    recorder->panOpened(pan);
}

void neutrino::emitPanDel(nGenericPan* pan) {
    foreach (QAction *action,  menuWindow->actions()) {
        if (action->data().value<nGenericPan*>() == pan) {
            action->deleteLater();
        }
    }
    recorder->panClosed(pan);
    panList.removeAll(pan);
    emit panDel(pan);
}


/// Returns the QT drawings area
QGraphicsScene&
neutrino::getScene() {
    return my_view->my_scene;
}

/// This is called form a Open recent file menu.
void neutrino::openRecentFile()
{
    QAction *action = qobject_cast<QAction *>(sender());
    if (action) {
        QString fname=action->data().toString();
        nRecorder::UserScope user(this);
        fileOpenAsk(fname);
    }
}

// Remove Open recent files menu.
void neutrino::clearRecentFile()
{
    for (int i = 0; i < recentFileActs.size(); ++i) {
        recentFileActs[i]->setVisible(false);
    }
    nSettings my_set;
    my_set.remove("recentFiles");
}


/// This is called form a Open recent buffer menu.
void neutrino::openRecentBuffer()
{
    QAction *action = qobject_cast<QAction *>(sender());
    if (action) {
        nPhysD *phys=(nPhysD*) (action->data().value<nPhysD*>());
        showPhys(phys);
    }
}

/// This resets the recent Open file menu after opening a new file.
void neutrino::updateRecentFileActions(QString fname)
{
    nSettings my_set;
    QStringList listarecentfiles=my_set.value("recentFiles").toStringList();
    listarecentfiles.prepend(fname);
    foreach (QString str, listarecentfiles) {
        if (!QFile(str).exists()) {
            listarecentfiles.removeAll(str);
        }
    }
    listarecentfiles.removeDuplicates();

    my_set.beginGroup("nPreferences");
    while (listarecentfiles.size()>my_set.value("MaxRecentFiles",20).toInt()) listarecentfiles.removeLast();
    my_set.endGroup();

    int i=0;
    foreach (QString fname, listarecentfiles) {
        if (QFile(fname).exists()) {
            recentFileActs[i]->setText(QFileInfo(fname).fileName()+QString(": ")+fname);
            recentFileActs[i]->setData(fname);
            recentFileActs[i]->setVisible(true);
            i++;
        }
    }

    my_set.setValue("recentFiles",listarecentfiles);
}

void neutrino::setGamma(int value) {
    my_view->setGamma(value);
    setProperty("NeuSave-gamma",value);
}

// public slots

// file menu actions
neutrino* neutrino::fileNew() {
    return new neutrino();
}

void
neutrino::fileReopen() {
    if(currentBuffer && currentBuffer->getType()==PHYS_FILE) {
        QString fname=QString::fromUtf8(currentBuffer->getFromName().c_str());
        nRecorder::UserScope user(this);
        fileOpen(fname);
    }
}

QList <nPhysD *> neutrino::fileOpen(QStringList fnames) {
    QList <nPhysD *> imagelist;
    for(auto fname: fnames){
        imagelist.append(fileOpen(fname));
    }
    return imagelist;
}

// true if neutrino can open a file itself
static bool neutrinoReads(const QString &fname) {
    const QString suffix=QFileInfo(fname).suffix().toLower();
    return suffix=="neus" || physFormat::phys_can_open(QFile::encodeName(fname).toStdString()) ||
           QImageReader::supportedImageFormats().contains(suffix.toLatin1());
}

QList <nPhysD *> neutrino::fileOpenAsk(QString fname) {
    QStringList openers;
    if (QFile(fname).exists()) {
        if (neutrinoReads(fname)) openers << "Neutrino";
        for (auto &plug : nPanPlug::forFile(fname)) openers << plug->name;
    }
    if (openers.size()<2) return fileOpen(fname);

    QMessageBox dlg(QMessageBox::Question, tr("Open file"), QFileInfo(fname).fileName()+" "+tr("can be opened in several ways.")+"\n"+tr("Which one do you want to use?"), QMessageBox::Cancel, this);
    QMap<QAbstractButton*, QString> buttons;
    for (auto &opener : openers) {
        QPushButton *button=dlg.addButton(QString(opener).replace("_"," "), QMessageBox::AcceptRole);
        if (buttons.isEmpty()) dlg.setDefaultButton(button);
        buttons[button]=opener;
    }
    dlg.exec();
    const QString opener=buttons.value(dlg.clickedButton());
    if (opener.isEmpty()) return QList<nPhysD *>(); // cancelled
    return fileOpen(fname, opener);
}

// ------------------------------------------------------------ New images defaults
// the steps applied to the images of the files when they are opened (Preferences, New images defaults), in their
// order: key=value, the same text in the image (phys_open_defaults, and its history) and in the property
// newImageDefaults of the window that replaces the preferences (written by Copy as Python)
NewImageSteps newImageStepsFromSettings() {
    NewImageSteps steps;
    nSettings my_set;
    my_set.beginGroup("nPreferences");
    if (!my_set.value("enableNewImageSettings",false).toBool()) return steps;
    auto num=[](double v) { return QString::number(v,'g',10); };
    if (my_set.value("lockRotate",false).toBool()) {
        steps << NewImageStep(my_set.value("rotateSameSize",true).toBool() ? "fast_rotate" : "rotate", num(my_set.value("rotate",0.0).toDouble()));
    }
    if (my_set.value("lockCrop",false).toBool()) {
        // -1: the size of the image
        steps << NewImageStep("crop", QString("%1 %2 %3 %4").arg(my_set.value("cropW",-1).toInt()).arg(my_set.value("cropH",-1).toInt())
                              .arg(my_set.value("cropDx",0).toInt()).arg(my_set.value("cropDy",0).toInt()));
    }
    if (my_set.value("lockFlip",false).toBool()) {
        if (my_set.value("flipX").toBool()) steps << NewImageStep("flip_x", "1");
        if (my_set.value("flipY").toBool()) steps << NewImageStep("flip_y", "1");
        if (my_set.value("transpose").toBool()) steps << NewImageStep("transpose", "1");
    }
    if (my_set.value("lockOrigin",false).toBool()) {
        steps << NewImageStep("origin", num(my_set.value("originX",0.0).toDouble())+" "+num(my_set.value("originY",0.0).toDouble()));
    }
    if (my_set.value("lockScale",false).toBool()) {
        steps << NewImageStep("scale", num(my_set.value("scaleX",1.0).toDouble())+" "+num(my_set.value("scaleY",1.0).toDouble()));
    }
    if (my_set.value("lockMath",false).toBool()) {
        steps << NewImageStep("subtract", num(my_set.value("subtract",0).toDouble()));
        steps << NewImageStep("multiply", num(my_set.value("multiply",1).toDouble()));
    }
    if (my_set.value("lockMedian",false).toBool()) {
        steps << NewImageStep("median", QString::number(my_set.value("median",1).toUInt()));
    }
    if (my_set.value("lockBlur",false).toBool()) {
        steps << NewImageStep("blur", num(my_set.value("blurX",1).toDouble())+" "+num(my_set.value("blurY",1).toDouble()));
    }
    if (my_set.value("lockColors",false).toBool()) {
        if (my_set.value("colorSpin").toDouble() != 100) steps << NewImageStep("colors_percent", num(my_set.value("colorSpin").toDouble()));
        if (my_set.value("gamma",1).toInt() != 1) steps << NewImageStep("gamma", QString::number(my_set.value("gamma",0).toInt()));
        bool ok1, ok2;
        double mymin=my_set.value("colorMin").toDouble(&ok1);
        double mymax=my_set.value("colorMax").toDouble(&ok2);
        if (ok1 && ok2) steps << NewImageStep("display_range", num(mymin)+" "+num(mymax));
    }
    return steps;
}

QString newImageStepsText(const NewImageSteps &steps) {
    QStringList lines;
    for (auto &step : steps) lines << step.first+"="+step.second;
    return lines.join("\n");
}

NewImageSteps newImageStepsParse(const QString &text) {
    NewImageSteps steps;
    for (auto &line : text.split(QRegularExpression("[\n;]"), Qt::SkipEmptyParts)) {
        const int eq=line.indexOf('=');
        if (eq>0) steps << NewImageStep(line.left(eq).trimmed(), line.mid(eq+1).trimmed());
    }
    return steps;
}

// applies the steps (my_phys may be replaced, by the rotation); returns what changed the values or the axes, for
// the messages (empty if only the display). The image keeps the steps in phys_open_defaults and, if they changed it,
// in its history: open_defaults(file, steps...)
QString newImageStepsApply(nPhysD *&my_phys, const NewImageSteps &steps, const QString &fname) {
    std::vector<phys_history_param> params;
    QStringList applied;
    for (auto &step : steps) {
        const QString &key=step.first;
        QStringList v=step.second.split(' ', Qt::SkipEmptyParts);
        auto d=[&](int i, double def) { bool ok=false; double x=i<v.size() ? v[i].toDouble(&ok) : def; return ok ? x : def; };
        bool data=true;
        if (key=="rotate" || key=="fast_rotate") {
            nPhysD rotated = key=="fast_rotate" ? my_phys->fast_rotated(d(0,0)) : my_phys->rotated(d(0,0));
            delete my_phys;
            my_phys=new nPhysD(rotated);
        } else if (key=="crop") {
            int w=int(d(0,-1)), h=int(d(1,-1));
            physMath::phys_crop(*my_phys, w<0 ? my_phys->getW() : w, h<0 ? my_phys->getH() : h, int(d(2,0)), int(d(3,0)));
        } else if (key=="flip_x") {
            physMath::phys_flip_lr(*my_phys);
            my_phys->reset_display();
        } else if (key=="flip_y") {
            physMath::phys_flip_ud(*my_phys);
            my_phys->reset_display();
        } else if (key=="transpose") {
            physMath::phys_transpose(*my_phys);
            my_phys->reset_display();
        } else if (key=="origin") {
            my_phys->set_origin(d(0,0), d(1,0));
        } else if (key=="scale") {
            my_phys->set_scale(d(0,1), d(1,1));
        } else if (key=="subtract") {
            physMath::phys_subtract(*my_phys, d(0,0));
        } else if (key=="multiply") {
            physMath::phys_multiply(*my_phys, d(0,1));
        } else if (key=="median") {
            physMath::phys_median_filter(*my_phys, unsigned(d(0,1)));
        } else if (key=="blur") {
            physMath::phys_fast_gaussian_blur(*my_phys, d(0,1), d(1,1));
        } else if (key=="colors_percent") {
            my_phys->prop["display_range"]=physMath::getColorPrecentPixels(*my_phys, d(0,100));
            data=false;
        } else if (key=="gamma") {
            my_phys->prop["gamma"]=int(d(0,1));
            data=false;
        } else if (key=="display_range") {
            my_phys->prop["display_range"]=vec2f(d(0,0), d(1,1));
            data=false;
        } else {
            qWarning() << "New images defaults: unknown step" << key;
            continue;
        }
        if (data) {
            params.emplace_back(key.toStdString(), step.second.toStdString());
            applied << key+" "+step.second;
        }
    }
    my_phys->prop["phys_open_defaults"]=newImageStepsText(steps).toStdString();
    if (!params.empty()) {
        const std::string shortName=my_phys->getShortName().empty() ? QFileInfo(fname).fileName().toStdString() : my_phys->getShortName();
        my_phys->setHistory("open_defaults", std::vector<phys_history_input>{phys_history_input("", shortName, QFile::encodeName(fname).toStdString())}, params);
        my_phys->setShortName(shortName);
    }
    my_phys->setType(PHYS_FILE);
    return applied.join(", ");
}

// gives a file to a plugin, in its window if already open
static void openWithPlugin(neutrino *neu, const nPanPlug *plug, const QString &fname) {
    nGenericPan *my_pan=nullptr;
    for (auto &pan : neu->getPanList()) {
        if (plug->name==pan->metaObject()->className()) {
            my_pan=pan;
            my_pan->raiseIt();
            break;
        }
    }
    if (!my_pan) my_pan=plug->create(neu);
    my_pan->openFile(fname);
}

QList <nPhysD *> neutrino::fileOpen(QString fname, QString opener) {
    neutrino *my_neu=this;

    nSettings my_set;
    my_set.beginGroup("nPreferences");
    if (getBufferList().size()!=0 && my_set.value("openNewWindow",false).toBool()) {
        my_neu=fileNew();
    }
    my_set.endGroup();

    QList <nPhysD *> imagelist;
    if (QFile(fname).exists()) {
        // the recorder writes this open if it is the user's, and nothing of what happens inside (a session)
        const nPanPlug *plugin=nPanPlug::find(opener); // nullptr for "Neutrino" and for no opener
        nRecorder::FileScope recorded(this, fname, plugin ? opener : QString());

        setProperty("NeuSave-fileOpen", fname);
        if (!property("NeuSave-fileSave").isValid()) {
            setProperty("NeuSave-fileSave",property("NeuSave-fileOpen"));
        }
        my_set.beginGroup("nPreferences");
        bool separate_rgb= my_set.value("separateRGB",false).toBool();
        my_set.endGroup();

        QString suffix=QFileInfo(fname).suffix().toLower();
        if (plugin) {
            openWithPlugin(my_neu, plugin, fname);
        } else if (suffix=="neus") {
            imagelist=openSession(fname);
        } else {
            std::vector<physD> my_vec;
            try {
                    std::string my_fname=QFile::encodeName(fname).toStdString();
                    if (!std::filesystem::exists(my_fname)) {
                        qWarning() << fname;
                    }
                    my_vec=physFormat::phys_open(my_fname,separate_rgb);
            } catch (std::exception &e) {
                    QMessageBox dlg(QMessageBox::Critical, tr("Exception"), e.what());
                    dlg.setWindowFlags(dlg.windowFlags() | Qt::WindowStaysOnTopHint);
                    dlg.exec();
            }
            for(std::vector<physD>::iterator it=my_vec.begin();it!=my_vec.end();it++) {
                nPhysD *new_phys = new nPhysD(std::move(*it)); // my_vec is not used after this
                imagelist.push_back(new_phys);
            }
            if (imagelist.size()==0) {
                QImage image(fname);
                if (!image.isNull()) {
                    if (image.isGrayscale() || !separate_rgb) {
                        qDebug() << image.size();
                        nPhysD *datamatrix = new nPhysD(fname.toStdString());
                        datamatrix->resize(image.width(), image.height());
                        datamatrix->setType(PHYS_FILE);
                        for (int i=0;i<image.height();i++) {
                            for (int j=0;j<image.width();j++) {
                                datamatrix->Timg_matrix[i][j]= (double) (qGray(image.pixel(j,i)));
                            }
                        }
                        datamatrix->TscanBrightness();
                        imagelist.push_back(datamatrix);
                    } else {
                        std::array<nPhysD*,3> datamatrix;
                        std::array<std::string,3> name;
                        name[0]="Red";
                        name[1]="Green";
                        name[2]="Blue";
                        for (unsigned int k=0;k<3;k++) {
                            datamatrix[k] = new nPhysD(QFileInfo(fname).fileName().toStdString());
                            datamatrix[k]->setShortName(name[k]);
                            datamatrix[k]->setName(name[k]+" "+QFileInfo(fname).fileName().toStdString());
                            datamatrix[k]->setFromName(fname.toStdString());
                            datamatrix[k]->resize(image.width(), image.height());
                            datamatrix[k]->setType(PHYS_FILE);
                        }
                        for (int i=0;i<image.height();i++) {
                            for (int j=0;j<image.width();j++) {
                                QRgb px = image.pixel(j,i);
                                datamatrix[0]->Timg_matrix[i][j]= static_cast<double>(qRed(px));
                                datamatrix[1]->Timg_matrix[i][j]= static_cast<double>(qGreen(px));
                                datamatrix[2]->Timg_matrix[i][j]= static_cast<double>(qBlue(px));
                            }
                        }
                        for (unsigned int k=0;k<3;k++) {
                            datamatrix[k]->TscanBrightness();
                            imagelist.push_back(datamatrix[k]);
                        }
                    }

                }
            }
            if (imagelist.size()>0) {
                QList <nPhysD *> imagelistold;
                for (auto &my_phys : imagelist) {
                    if (my_phys) {
                        if (my_phys->getSurf()>0) {
                            // the "New images defaults" of the preferences, or those of the property newImageDefaults
                            // of the window (python scripts: the same result whatever the preferences)
                            const QVariant forced=property("newImageDefaults");
                            const NewImageSteps steps=forced.isValid() ? newImageStepsParse(forced.toString()) : newImageStepsFromSettings();
                            const QString applied=steps.isEmpty() ? QString() : newImageStepsApply(my_phys, steps, fname);
                            my_neu->addShowPhys(my_phys);
                            if (!applied.isEmpty()) { // after the show (it writes the zoom in the status bar)
                                const QString msg=QFileInfo(fname).fileName()+": "+tr("New images defaults applied")+" ("+applied+")";
                                my_neu->statusbar->showMessage(msg, 10000);
                                qInfo().noquote() << msg;
                            }
                            imagelistold << my_phys;
                        } else {
                            delete my_phys;
                        }
                    }
                }
                imagelist=imagelistold;
            } else if (const auto plugs=nPanPlug::forFile(fname); !plugs.empty()) {
                // not an image for neutrino: the plugin that registered the extension
                openWithPlugin(my_neu, plugs.front(), fname);
            } else if (std::vector<std::string> known=physFormat::phys_image_open_formats();
                       std::find(known.begin(), known.end(), suffix.toStdString())!=known.end() || suffix.startsWith("tif") ||
                       QImageReader::supportedImageFormats().contains(suffix.toLatin1())) {
                // a known format that could not be read: say it (the raw reader is only for unknown files)
                my_neu->statusbar->showMessage(tr("Cannot read %1").arg(QFileInfo(fname).fileName()), 10000);
                qWarning().noquote() << tr("Cannot read %1").arg(fname);
            } else if (suffix!="neus") {
                // unknown: the raw reader, as a last resort
                nOpenRAW *openRAW=(nOpenRAW *)my_neu->getPan("nOpenRAW"); // one for all the raw files
                if (!openRAW) {
                    openRAW = new nOpenRAW(my_neu);
                }
                openRAW->add(fname);
            }
        }

        my_neu->updateRecentFileActions(fname);

    } else {
        QString formats("Neutrino Images (");
        for (auto &format : physFormat::phys_image_open_formats()) {
            formats+="*."+ QString::fromStdString(format)+" ";
        }
        for (auto &plug : nPanPlug::all()) {
            for (auto &ext : plug.extensions) {
                if (!formats.contains("*."+ext+" ")) formats+="*."+ext+" ";
            }
        }
        formats+=" *.neus);; Images (";
        foreach (QByteArray format, QImageReader::supportedImageFormats() ) {
            formats+="*."+format+" ";
        }
        formats.chop(1);
        formats+=");;";
        formats+=("Any file (*)");

        QStringList fnames = QFileDialog::getOpenFileNames(this,tr("Open Image(s)"),property("NeuSave-fileOpen").toString(),formats);
        foreach (QString fname, fnames) {
            imagelist.append(fileOpenAsk(fname));
        }
    }
    // loading runs the event loop (and restores pans): drop images that have been closed meanwhile
    QList <nPhysD *> loaded;
    for (auto& img: imagelist) {
        if (my_neu->nPhysExists(img)) loaded << img;
    }
    for (auto& img: loaded) {
        if (my_neu->nPhysExists(img) && img->prop.have("n_neutrinoPanData")) {
            std::string panString=img->prop["n_neutrinoPanData"];
            qDebug() << panString;
            img->prop.erase("n_neutrinoPanData");
            my_neu->setPanData(panString);
        }
    }
    return loaded;
}

void neutrino::setPanData(std::string panstring){
    DEBUG(">\n>\n>\n>\n>\n>\n>\n>\n>\n>\n>\n>\n>\n>\n>\n>\n>\n>\n>\n>\n>\n" << panstring);
    std::istringstream ifile(panstring);
    std::string line;
    while(ifile.peek()!=-1) {
        getline(ifile,line);
        QString qLine=QString::fromStdString(line);
        if (line.find("NeutrinoPan-begin")==0) {
            QStringList listLine=QString::fromStdString(line).split(" ");
            QString pName=listLine.at(1);

            nGenericPan *my_pan=openPan(pName, false);

            if (my_pan) {
                QTemporaryFile tmpFile(this);
                // tmpFile.open();
                if (!tmpFile.open()) {
                    QMessageBox::critical(this,tr("Session error"),tr("Cannot create temporary file for ")+pName+"\n"+tmpFile.errorString(), QMessageBox::Ok);
                    continue;
                }

                while(!ifile.eof()) {
                    getline(ifile,line);
                    qLine=QString::fromStdString(line);
                    // qDebug() << qLine;
                    if (qLine.startsWith("NeutrinoPan-end"))
                        break;
                    tmpFile.write(line.c_str());
                    tmpFile.write("\n");
                }
                tmpFile.flush();
                QMetaObject::invokeMethod(my_pan,"loadSettings",Q_ARG(QString,tmpFile.fileName()));
                tmpFile.close(); // this should also remove it...
                my_pan->raiseIt();
            } else {
                QMessageBox::critical(this,tr("Session error"),tr("Cannot find method or plugin for ")+pName,  QMessageBox::Ok);
            }
        }
    }
}

std::string neutrino::getPanData(){
    std::stringstream ofile;
    for (int i=0;i<panList.size(); i++) {
        QString pName=panList.at(i)->metaObject()->className();
        QTemporaryFile tmpFile(this);
        if (tmpFile.open()) {
            QString tmp_filename=tmpFile.fileName();
            tmpFile.close();
            tmpFile.remove();
            panList.at(i)->saveSettings(tmp_filename);

            QFile file(tmp_filename);
            if (file.open(QIODevice::ReadOnly | QIODevice::Text)) {
                ofile << "NeutrinoPan-begin " << pName.toStdString() << std::endl;
                ofile.flush();
                file.seek(0);
                while (!file.atEnd()) {
                    QByteArray line = file.readLine();
                    qDebug() << line;
                    ofile << line.toStdString();
                }
                file.close();
                file.remove();
                ofile << "NeutrinoPan-end " << pName.toStdString() << std::endl;
                ofile.flush();
            } else {
                qWarning() << tr("Cannot write values for ")+panList.at(i)->panName()+QString("\n")+tmp_filename+QString("\n")+tr("Contact dev team.");
            }
        } else {
            qWarning() << tr("Cannot write values for ")+panList.at(i)->panName();
        }
    }
    DEBUG("><><><><" << ofile.str());
    return ofile.str();
}

void neutrino::saveSession (QString fname) {
    nSettings my_set;
    my_set.beginGroup("nPreferences");
    bool dont_save_phys_dyn = my_set.value("dont_save_phys_dyn",false).toBool();
    my_set.endGroup();


    qDebug() << property("NeuSave-fileSave");
    if (fname.isEmpty()) {
        QString extensions=tr("Neutrino session")+QString(" (*.neus);;");
#ifdef HAVE_LIBTIFF
        if (QFileInfo(property("NeuSave-fileSave").toString()).suffix() == "neus") {
            extensions+=tr("Tiff session")+" (*.tiff *.tif);;";
           } else {
            extensions=tr("Tiff session")+" (*.tiff *.tif);;"+extensions;
        }
#endif
        QString fnameSave = QFileDialog::getSaveFileName(this,tr("Save Session"),property("NeuSave-fileSave").toString(),extensions+tr("Any file")+QString(" (*)"));
        if (!fnameSave.isEmpty()) {
            saveSession(fnameSave);
        }
    } else {
        QFileInfo file_info(fname);
        if (file_info.suffix()=="neus") {
            setProperty("NeuSave-fileSave", fname);

            QList<nPhysD*> toSave;
            for (auto &phys : physList) {
                if ((!dont_save_phys_dyn) || phys->getType()!=PHYS_DYN) {
                    toSave << phys;
                } else {
                    qWarning() << "not saving " << QString::fromUtf8(phys->getShortName().c_str());
                }
            }

            QProgressDialog progress("Save session", "Cancel", 0, toSave.size()+1, this);
            progress.setWindowModality(Qt::WindowModal);
            progress.show();

            // write a temporary file and replace the session only when complete:
            // a cancel, an error or a full disk must not destroy the previous session
            QString fnameTmp=fname+".tmp";
            std::ofstream ofile(QFile::encodeName(fnameTmp).toStdString().c_str(), std::ios::out | std::ios::binary);
            bool ok=!ofile.fail();
            QString errorMessage;
            try {
                ofile << "Neutrino " << SHAVERSION__ << " " << toSave.size() << " " << panList.size() << std::endl;

                // compress a batch of images in parallel, then write them in order
                const int batch=std::max(1,omp_get_max_threads()); // the threads of the preferences
                for (int start=0; ok && start<toSave.size(); start+=batch) {
                    if (progress.wasCanceled()) {
                        ok=false;
                        break;
                    }
                    const int nbatch=std::min(batch,(int)toSave.size()-start);
                    progress.setLabelText(QString::fromUtf8(toSave.at(start)->getShortName().c_str()));
                    QApplication::processEvents();
                    std::vector<physFormat::binary_block> blocks(nbatch);
                    std::vector<std::string> errors(nbatch);
#pragma omp parallel for schedule(dynamic)
                    for (int b=0; b<nbatch; b++) {
                        try {
                            blocks[b]=physFormat::phys_compress_binary(toSave.at(start+b));
                        } catch (std::exception &e) {
                            errors[b]=e.what(); // exceptions must not leave the parallel region
                        }
                    }
                    for (int b=0; b<nbatch; b++) {
                        if (!errors[b].empty()) {
                            throw phys_fileerror(toSave.at(start+b)->getShortName()+": "+errors[b]);
                        }
                        ofile << "NeutrinoImage" << std::endl;
                        physFormat::phys_write_binary(toSave.at(start+b),blocks[b],ofile);
                        progress.setValue(start+b+1);
                    }
                }
                if (ok) {
                    ofile << getPanData();
                    ofile.flush();
                    ok=!ofile.fail();
                }
            } catch (std::exception &e) {
                ok=false;
                errorMessage=QString::fromUtf8(e.what());
            }
            ofile.close();
            progress.setValue(toSave.size()+1);

            if (ok && std::rename(QFile::encodeName(fnameTmp).constData(), QFile::encodeName(fname).constData())==0) {
                for (auto &phys : toSave) {
                    phys->setType(PHYS_FILE);
                }
            } else {
                QFile::remove(fnameTmp);
                if (!progress.wasCanceled()) {
                    QMessageBox::warning(this,tr("Attention"),tr("Session not saved")+(errorMessage.isEmpty()?QString():"\n"+errorMessage), QMessageBox::Ok);
                }
                return;
            }
        } else if (file_info.suffix().startsWith("tif")) {
            setProperty("NeuSave-fileSave", fname);
            std::vector <physD *> vecPhys;
            foreach (nPhysD * my_phys, physList) {
                if ((!dont_save_phys_dyn) || my_phys->getType()!=PHYS_DYN) {
                    vecPhys.push_back(dynamic_cast<physD*>(my_phys));
                } else {
                    qWarning() << "not saving " << QString::fromUtf8(my_phys->getShortName().c_str());
                }
            }
            if (vecPhys.size()) {
                std::string pandata=getPanData();
                DEBUG(pandata);
                vecPhys[0]->prop["neutrinoPanData"] = pandata;
            }
            physFormat::phys_write_tiff(vecPhys,QFile::encodeName(fname).toStdString().c_str());
        } else {
            QMessageBox::warning(this,tr("Attention"),tr("Unknown extension: ")+file_info.suffix(), QMessageBox::Ok);
        }
        updateRecentFileActions(fname);
    }
}

QList <nPhysD *> neutrino::openSession (QString fname) {
    QList <nPhysD *> imagelist;
    if (!fname.isEmpty()) {
        updateRecentFileActions(fname);
        setProperty("NeuSave-fileOpen", fname);
        if (physList.size()!=0) {
            neutrino*my_neu= new neutrino();
            my_neu->fileOpen(fname);
        } else {
            QProgressDialog progress("Load session", "Cancel", 0, 0, this);
            std::ifstream ifile(QFile::encodeName(fname).toStdString(), std::ios::in | std::ios::binary);
            std::string line;
            getline(ifile,line);
            QString qLine=QString::fromStdString(line);
            qInfo() << "Session version" << qLine;
            int counter=0;
            if (qLine.startsWith("Neutrino")) {
                progress.setWindowModality(Qt::WindowModal);
                progress.setLabelText(tr("Load Session ")+qLine.split(" ").at(1));
                progress.setMaximum(1+qLine.split(" ").at(2).toInt());
                progress.show();
                QApplication::processEvents();
                std::string panString;

                // images are read in file order and decompressed in parallel, a batch at a time
                const int batch=std::max(1,omp_get_max_threads()); // the threads of the preferences
                std::vector<nPhysD*> pending;
                std::vector<physFormat::binary_block> pendingBlocks;
                auto flushPending = [&]() {
                    std::vector<std::string> errors(pending.size());
#pragma omp parallel for schedule(dynamic)
                    for (int b=0; b<(int)pending.size(); b++) {
                        try {
                            physFormat::phys_inflate_binary(*pending[b],pendingBlocks[b]);
                        } catch (std::exception &e) {
                            errors[b]=e.what(); // exceptions must not leave the parallel region
                        }
                    }
                    for (size_t b=0; b<pending.size(); b++) {
                        if (errors[b].empty() && pending[b]->getSurf()>0) {
                            progress.setLabelText(QString::fromUtf8(pending[b]->getShortName().c_str()));
                            imagelist.push_back(pending[b]);
                            addShowPhys(pending[b]);
                        } else {
                            qWarning() << "Error loading image" << QString::fromStdString(errors[b]);
                            delete pending[b];
                        }
                    }
                    pending.clear();
                    pendingBlocks.clear();
                    QApplication::processEvents();
                };

                while(ifile.peek()!=-1) {
                    getline(ifile,line);
                    QString qLine=QString::fromStdString(line);
                    if (progress.wasCanceled()) break;
                    if (qLine.startsWith("NeutrinoImage")) {
                        progress.setValue(++counter);
                        nPhysD *my_phys=new nPhysD();
                        physFormat::binary_block block;
                        int ret=physFormat::phys_read_binary(*my_phys,ifile,block);
                        if (ret>=0 && my_phys->getSurf()>0) {
                            pending.push_back(my_phys);
                            pendingBlocks.push_back(std::move(block));
                            if ((int)pending.size()>=batch) flushPending();
                        } else {
                            delete my_phys;
                        }
                        QApplication::processEvents();
                    } else if (qLine.startsWith("NeutrinoPan-begin")) {
                        progress.setLabelText("Restoring windows");
                        panString+=line+'\n';
                        while (line.find("NeutrinoPan-end")!=0) {
                            getline(ifile,line);
                            panString+=line+'\n';
                        }
                    }
                    QApplication::processEvents();
                }
                if (progress.wasCanceled()) {
                    for (auto &phys : pending) delete phys;
                    pending.clear();
                    pendingBlocks.clear();
                } else {
                    flushPending();
                }
                qDebug() << ifile.tellg();
                qDebug() << "resurrect pan:\n" << QString::fromStdString(panString);
                setPanData(panString);
            }
            ifile.close();
        }
    }
    qInfo() << fname << "contains" << imagelist.size() << " images";
    return imagelist;
}

void neutrino::addShowPhys(nPhysD* datamatrix) {
    addPhys(datamatrix);
    showPhys(datamatrix);
}

void neutrino::addPhys(nPhysD* datamatrix) {
    if ((!nPhysExists(datamatrix)) && datamatrix->getSurf()>0)	{
        // the id: an image of a session keeps its own (the pans saved it), a copy (same id as its source) or an
        // image without id gets a new one
        QString id=QString::fromStdString(datamatrix->getId());
        if (id.isEmpty() || usedIds.contains(id)) {
            id=QUuid::createUuid().toString(QUuid::WithoutBraces);
            datamatrix->setId(id.toStdString());
        }
        usedIds.insert(id);
        physList << datamatrix;
        addMenuBuffers(datamatrix);
        emit physAdd(datamatrix);
    }
}


QString neutrino::menuBufferText(nPhysD* datamatrix) {
    QString name=QString::fromUtf8(datamatrix->getName().c_str());
    if (datamatrix->getType()==PHYS_FILE || datamatrix->getType()==PHYS_RFILE) {
        // return QFileInfo(name).fileName()+QString(": ")+name; (the long name is not always the path)
        return QFileInfo(QString::fromUtf8(datamatrix->getFromName().c_str())).fileName()+QString(": ")+name;
    }
    return name;
}

void neutrino::addMenuBuffers (nPhysD* datamatrix) {
    QAction *action=new QAction(this);
    action->setText(menuBufferText(datamatrix));
    action->setData(QVariant::fromValue(datamatrix));
    connect(action, &QAction::triggered, this, &neutrino::openRecentBuffer);
    menuBuffers->addAction(action);
}

nPhysD* neutrino:: replacePhys(nPhysD* newPhys, nPhysD* oldPhys, bool show) { //TODO: this should be done in nPhysImage...
    if (newPhys && newPhys->getSurf()) {
        bool redisplay = (currentBuffer==oldPhys);
        if (oldPhys && nPhysExists(oldPhys)) {
//            *oldPhys=*newPhys;
            const std::string id=oldPhys->getId(); // the same image, updated: the references to it stay valid
            *oldPhys=std::move(*newPhys);
            oldPhys->setId(id);
            delete newPhys;
            newPhys=oldPhys;
        } else {
//            newPhys->prop.erase("display_range");
            addPhys(newPhys);
        }
        if (show || redisplay) {
            showPhys(newPhys);
        }
        if (newPhys==oldPhys) {
            // replaced in place: tell the pans only now that it has been redisplayed (display range recomputed)
            emitPhysChanged(newPhys);
        }
        emit physReplace(std::make_pair(oldPhys, newPhys));
    }
    // no QApplication::processEvents() (see nView::showPhys): every step of a pan ends here, and the events handled
    // here ran the next steps inside this one (e.g. holding the arrow of a spin box of Interferometry)
    return newPhys;
}

// order matters: take it out of physList, tell the pans (pointer still valid), show another
// image, and only then delete it, so that nothing ever sees a dangling currentBuffer
void neutrino::removePhys(nPhysD* datamatrix) {
    if (!nPhysExists(datamatrix)) return;

    DEBUG(">>>>>>>>>>>>>>>>> ENTER " << datamatrix->getShortName() << "  :  " << physList.size());
    int position=indexOf(datamatrix);
    physList.removeAll(datamatrix);
    foreach (QAction* action, menuBuffers->actions()) {
        if (action->data() == QVariant::fromValue(datamatrix)) {
            menuBuffers->removeAction(action);
            action->deleteLater();
        }
    }

    emit physDel(datamatrix);

    if (physList.size()>0) {
        if (currentBuffer==datamatrix) {
            showPhys(physList.at(position%physList.size()));
        }
    } else {
        currentBuffer=nullptr;
        emitBufferChanged();
        setWindowTitle(property("winId").toString()+QString(": Neutrino"));
        setWindowFilePath("");
        zoomChanged(1);
        my_view->my_pixitem.setPixmap(QPixmap(":icons/icon.png"));
        my_view->setSize();
    }
    if (currentBuffer==datamatrix) currentBuffer=nullptr;

    delete datamatrix;
    DEBUG(">>>>>>>>>>>>>>>>> EXIT " << physList.size());
}

// properties of an image (name, scale, origin...) changed: update menu, pans and, if visible, the view
void neutrino::emitPhysChanged(nPhysD* my_phys) {
    if (!nPhysExists(my_phys)) return;
    foreach (QAction* action, menuBuffers->actions()) {
        if (action->data() == QVariant::fromValue(my_phys)) {
            action->setText(menuBufferText(my_phys));
        }
    }
    emit physChanged(my_phys);
    if (my_phys==currentBuffer) {
        emitBufferChanged(my_phys);
    }
}

// new order of the images: must be a permutation of physList
bool neutrino::reorderPhys(QList<nPhysD*> newList) {
    if (newList.size()!=physList.size()) return false;
    for (auto &phys : physList) {
        if (newList.count(phys)!=1) return false;
    }
    physList=newList;
    for (auto &phys : physList) {
        foreach (QAction* action, menuBuffers->actions()) {
            if (action->data() == QVariant::fromValue(phys)) {
                menuBuffers->removeAction(action);
                menuBuffers->addAction(action);
            }
        }
    }
    emit physReordered();
    emitBufferChanged(currentBuffer); // window title shows the index
    return true;
}

void
neutrino::showPhys(nPhysD* my_phys) {
    if (!my_phys) my_phys=currentBuffer;
    if (my_phys && !my_phys->prop.have("gamma")) {
        my_phys->prop["gamma"]=property("NeuSave-gamma").toInt();
    }
    my_view->showPhys(my_phys);
}

QString graphicsTypes(QString fname) {
    QStringList exts={"pdf","svg","png"};
    QFileInfo finfo(fname);
    QString ext=finfo.suffix().toLower();
    if (exts.contains(ext)) {
        exts.removeAll(ext);
        exts.push_back(ext);
    }
    QString ftypes="Any file (*)";
    for (auto &str: exts) {
        ftypes.prepend(str.toUpper()+" (*."+str+");; ");
    }
    return ftypes;
}

void neutrino::exportGraphics () {
    QString ftypes=graphicsTypes(property("NeuSave-fileExport").toString());
    QString fout = QFileDialog::getSaveFileName(this,tr("Save Drawing"),property("NeuSave-fileExport").toString(),ftypes);
    if (!fout.isEmpty())
        exportGraphics(fout);
}


void neutrino::exportAllGraphics () {
    QString ftypes=graphicsTypes(property("NeuSave-fileExport").toString());
    QString fout = QFileDialog::getSaveFileName(this,tr("Save All Drawings"),property("NeuSave-fileExport").toString(),ftypes);
    if (!fout.isEmpty()) {
        for (int i=0;i<physList.size() ; i++) {
            my_view->nextBuffer();
            if (currentBuffer) {
                QFileInfo fi(fout);
                exportGraphics(fi.path()+"/"+fi.baseName()+QString("_")+QString("%1").arg(i, 3, 10, QChar('0'))+QString("_")+QString::fromStdString(currentBuffer->getShortName())+"."+fi.completeSuffix());
            }
        }
        setProperty("NeuSave-fileExport",fout);
    }
}

void neutrino::exportAllGraphicsOriginalName () {
    QString ftypes=graphicsTypes(property("NeuSave-fileExport").toString());
    QString fout = QFileDialog::getSaveFileName(this,tr("Save All Drawings"),property("NeuSave-fileExport").toString(),ftypes);
    if (!fout.isEmpty()) {
        for (int i=0;i<physList.size() ; i++) {
            my_view->nextBuffer();
            if (currentBuffer) {
                QFileInfo fi(fout);
                QString origfname=QFileInfo(QString::fromStdString(currentBuffer->getFromName())).baseName();
                exportGraphics(fi.path()+"/"+origfname+"."+fi.completeSuffix());
            }
        }
        setProperty("NeuSave-fileExport",fout);
    }
}

void neutrino::exportGraphics (QString fout) {
    setProperty("NeuSave-fileExport",fout);
    bool resetmouse=my_view->my_mouse.isVisible();
    my_view->my_mouse.setVisible(false);
    QSize my_size=QSize(getScene().width(), getScene().height());
    QRect my_rect=my_view->my_tics.boundingRect().toRect();
    if (QFileInfo(fout).suffix().toLower()==QString("pdf")) {
        QPrinter myPrinter(QPrinter::ScreenResolution);
        myPrinter.setOutputFileName(fout);
        myPrinter.setOutputFormat(QPrinter::PdfFormat);
//        myPrinter.setPageSize(my_rect.size(),QPrinter::DevicePixel);
        //        myPrinter.setPageMargins(my_size.width()/10.0, my_size.height()/10.0, my_size.width()/10.0, my_size.height()/10.0, QPrinter::DevicePixel);
        QPainter myPainter(&myPrinter);
        myPainter.setViewport(my_rect);
        getScene().render(&myPainter);
    } else if (QFileInfo(fout).suffix().toLower()==QString("svg")) {
        QSvgGenerator svgGen;
        svgGen.setFileName(fout);
        svgGen.setSize(my_size);
        svgGen.setViewBox(my_view->my_tics.boundingRect().toRect());
        svgGen.setTitle("Neutrino");
        svgGen.setDescription(windowFilePath());
        QPainter painter(&svgGen);
        getScene().render(&painter);
    } else {
        QPixmap(my_view->grab()).save(fout);
    }
    my_view->my_mouse.setVisible(resetmouse);
}

void neutrino::closeEvent (QCloseEvent *e) {
    qDebug() << "here" << sender();
    qDebug() << QApplication::activeWindow();
//    if (!QApplication::activeWindow() || QApplication::activeWindow() == this) {
//        disconnect(my_view, SIGNAL(mouseposition(QPointF)), this, SLOT(mouseposition(QPointF)));
//        if (fileClose()) {
//            saveDefaults();
//            e->accept();
//        } else {
//            e->ignore();
//            connect(my_view, SIGNAL(mouseposition(QPointF)), this, SLOT(mouseposition(QPointF)));
//        }
//    } else {
//        QApplication::activeWindow()->close();
//        e->ignore();
//    }
    // (the active window is closed by actionClose)
    disconnect(my_view, &nView::mouseposition, this, &neutrino::mouseposition);
    if (fileClose()) {
        saveDefaults();
        e->accept();
        // the help is a window of its own: it would keep the application open after the last Neutrino window
        bool others=false;
        for (auto &neu : nCore::self()->neus()) {
            if (neu!=this && neu->isVisible()) others=true;
        }
        if (!others) nHelp::closeHelp();
    } else {
        e->ignore();
        connect(my_view, &nView::mouseposition, this, &neutrino::mouseposition);
    }
}

void neutrino::on_actionKeyboard_shortcut_triggered() {
    bool ok;
    QString text = QInputDialog::getText(this,"Open","", QLineEdit::Normal,property("NeuSave-shortcut").toString(), &ok, Qt::Sheet);
    if (ok && !text.isEmpty()) {
        setProperty("NeuSave-shortcut",text.replace(" ","_"));
        nRecorder::UserScope user(this);
        nGenericPan *my_pan= openPan(text,false);
        if(!my_pan) {
            statusBar()->showMessage(tr("Can't find ")+text);
        }
    }
}

void neutrino::keyPressEvent (QKeyEvent *)
{
}

void neutrino::keyReleaseEvent (QKeyEvent *)
{
}

// Drag and Drop
void neutrino::dragEnterEvent(QDragEnterEvent *e)
{
    statusBar()->showMessage(tr("Drop content"));
    e->acceptProposedAction();
}

void neutrino::dragMoveEvent(QDragMoveEvent *e)
{
    e->accept();
}

void neutrino::dropEvent(QDropEvent *e) {
    if (e->mimeData()->hasFormat("data/neutrino")) {
        e->acceptProposedAction();
        QList<QByteArray> my_data=e->mimeData()->data("data/neutrino").split(' ');
        foreach(QByteArray bytephys, my_data) {
            bool ok=false;
            DEBUG("here\ndrop\nhere\ndrop\nhere\ndrop\nhere\ndrop\nhere\ndrop\nhere\ndrop\nhere\ndrop\nhere\ndrop\nhere\ndrop\nhere\ndrop\nhere\ndrop\nhere\ndrop\nhere\ndrop\n");
            nPhysD *my_phys=reinterpret_cast<nPhysD *> (bytephys.toLongLong(&ok));
            if (ok && my_phys) {
                if (nPhysExists(my_phys)) {
                    showPhys(my_phys);
                } else {
                    nPhysD *copyhere;
                    copyhere = new nPhysD(*my_phys);
                    addShowPhys(copyhere);
                }
            }
        }

    } else if (e->mimeData()->hasUrls()) {
        e->acceptProposedAction();
        QStringList fileList;
        nRecorder::UserScope user(this);
        foreach (QUrl qurl, e->mimeData()->urls()) {
            fileOpenAsk(qurl.toLocalFile());
        }
    }
}

void
neutrino::zoomChanged(double zoom) {
    statusBar()->showMessage(QString(tr("Zoom")+" : %1").arg(100.0*zoom,0,' ',1));
    emit nZoom(zoom);
    update();
}

double
neutrino::getZoom() {
    return my_view->transform().m11();
}

void
neutrino::mouseposition(QPointF pos_mouse) {
    pos_x->setNum(static_cast<int>(pos_mouse.x()));
    pos_y->setNum(static_cast<int>(pos_mouse.y()));

    if (nPhysExists(currentBuffer)) {
        vec2f vec=currentBuffer->to_real(vec2f(pos_mouse.x(),pos_mouse.y()));
        QPointF pos=QPointF(vec.x(),vec.y());
        dx->setNum(pos.x());
        dy->setNum(pos.y());
        double val=currentBuffer->point(pos_mouse.x(),pos_mouse.y());
        pos_z->setNum(val);
        emit colorValue(val);
        emit mouseAtWorld(pos);
    } else {
        dx->setText("");
        dy->setText("");
    }


    emit mouseAtMatrix(pos_mouse);
}

void
neutrino::mouseClickPosition(QPointF pos_mouse) {
    if (nPhysExists(currentBuffer)) {
        vec2f vec=currentBuffer->to_real(vec2f(pos_mouse.x(),pos_mouse.y()));
        QPointF pos=QPointF(vec.x(),vec.y());
        dx->setNum(pos.x());
        dy->setNum(pos.y());
        double val=currentBuffer->point(pos_mouse.x(),pos_mouse.y());
        pos_z->setNum(val);
        emit colorValue(val);
        emit mouseClickAtWorld(pos);
    }
}

QString neutrino::getFileSave() {
    QString allformats;
    QStringList formats;

    QString suffix=QFileInfo(property("NeuSave-fileSave").toString()).suffix().toLower();

    for (auto &format : physFormat::phys_image_save_formats()) {
        formats << QString::fromStdString(format);
    }
    formats << "neus";
    foreach (QByteArray format, QImageWriter::supportedImageFormats() ) {
        if (!formats.contains(format))
            formats << format ;
    }

    if (formats.contains(suffix)) {
        formats.removeAll(suffix);
        formats.prepend(suffix);
    }

    foreach(QString format, formats ) {
        allformats += format + " files (*."+format+");; ";
    }

    allformats+=("Any file (*)");

    QString fname=QFileDialog::getSaveFileName(this, "Save to...",property("NeuSave-fileSave").toString(),allformats);

    if (!fname.isEmpty()) {
        setProperty("NeuSave-fileSave", fname);
    }
    return fname;
}

// a format that keeps only the colours (png, jpg...): ask before saving (Save and Save numbered images; not python)
bool neutrino::confirmPictureFormat(QString fname) {
    const QString suffix=QFileInfo(fname).suffix().toLower();
    for (auto &format : physFormat::phys_image_save_formats()) {
        if (suffix==QString::fromStdString(format)) return true;
    }
    if (suffix=="neus" || suffix=="dat") return true;
    if (!QImageWriter::supportedImageFormats().contains(suffix.toLatin1())) return true; // fileSave reports it
    return QMessageBox::warning(this, tr("Save as picture"),
                                suffix.toUpper()+tr(" keeps the colours of the image (its palette), not its values, scale "
                                                    "and origin. To keep them use fits, tif, h5, neu or txt.")+"\n\n"+
                                tr("Save the picture anyway?"),
                                QMessageBox::Save | QMessageBox::Cancel, QMessageBox::Cancel) == QMessageBox::Save;
}

void neutrino::on_actionSave_numebered_serie_triggered() {
    QString fsave=getFileSave();
    if (fsave.isEmpty()) return;
    if (!confirmPictureFormat(fsave)) return;
    QFileInfo fname=QFileInfo(fsave);

    QString base=QDir(fname.absolutePath()).filePath(fname.completeBaseName());
    QString suffix="."+fname.suffix();


    int i=0;
    int num_digits=1+int(log10(physList.size()));
    foreach (nPhysD *phys, physList) {
        QString num=QString::number(i).rightJustified(num_digits, '0');
        QString fname_number=base+num+suffix;
        fileSave(phys,fname_number);
        qDebug() << "here" << num_digits << fname_number;
        i++;
    }

}

void
neutrino::fileSave() {
    fileSave(getFileSave());
}

bool neutrino::fileSave(nPhysD *phys) {
    if (!nPhysExists(phys)) return false;
    const QString fname=getFileSave();
    if (fname.isEmpty() || !confirmPictureFormat(fname)) return false;
    return fileSave(phys,fname);
}

void neutrino::fileSave(QString fname) {
    if (!fname.isEmpty()) {
        QString suffix=QFileInfo(fname).suffix().toLower();
        if (suffix.isEmpty()) {
            fname+=".neus";
            suffix=QFileInfo(fname).suffix().toLower();

            if (QFile(fname).exists()) {
                int res=QMessageBox::warning(this,tr("Attention"), fname+QString("\n")+tr("exists. Overwrite?"),
                                             QMessageBox::Yes | QMessageBox::No  | QMessageBox::Cancel);
                switch (res) {
                    case QMessageBox::No:
                        fileSave();
                        return;
                    case QMessageBox::Cancel:
                        return;
                }
            }

        }

        if (suffix.startsWith("neus")) {
            saveSession(fname);
        } else if (confirmPictureFormat(fname)) {
            fileSave(currentBuffer,fname);
        }
    }
}

bool neutrino::fileSave(nPhysD* phys, QString fname) {
    if (nPhysExists(phys) && !fname.isEmpty()) {
        QString suffix=QFileInfo(fname).suffix().toLower();
        // the writers throw phys_fileerror
        try {
        if (suffix.startsWith("neu")) {
            physFormat::phys_dump_binary(phys,QFile::encodeName(fname).toStdString().c_str());
        } else if (suffix=="tif" || suffix=="tiff") {
            physFormat::phys_write_tiff(phys,QFile::encodeName(fname).toStdString().c_str());
        } else if (suffix.startsWith("fit")) {
            physFormat::phys_write_fits(phys,QFile::encodeName("!"+fname).toStdString().c_str(),4);
        } else if (suffix=="hdf") { // HDF4 (.h5 and .hdf5 below)
            physFormat::phys_write_HDF4(phys,QFile::encodeName(fname).toStdString().c_str());
        } else if (suffix.startsWith("txt") || suffix.startsWith("dat")) {
            phys->writeASC(QFile::encodeName(fname).toStdString().c_str());
#ifdef HAVE_LIBHDF5
        } else if (suffix=="h5" || suffix=="hdf5") { // the dataset /neutrino with origin, scale and names
            std::string error;
            if (!nHdf5::writeImage(*phys, QFile::encodeName(fname).toStdString(), qApp->applicationVersion().toStdString(), error)) {
                throw phys_fileerror("Cannot write "+fname.toStdString()+": "+error);
            }
#endif
        } else if (QImageWriter::supportedImageFormats().contains(suffix.toLatin1())) {
            // a picture (colours, not values) of this image with the palette of the view: the pixmap of the view
            // is the one of the current image only
            QImage picture;
            if (phys==currentBuffer) {
                picture=my_view->my_pixitem.pixmap().toImage();
            } else if (my_view->nPalettes.contains(my_view->colorTable) && phys->getSurf()>0) {
                picture=QImage(phys->to_uchar_palette(my_view->nPalettes[my_view->colorTable], my_view->colorTable.toStdString()),
                               phys->getW(), phys->getH(), phys->getW()*3, QImage::Format_RGB888).copy();
            }
            if (picture.isNull() || !picture.save(fname)) {
                throw phys_fileerror("Cannot write "+fname.toStdString());
            }
        } else {
            throw phys_fileerror("Cannot save "+fname.toStdString()+": unknown format ."+suffix.toStdString()+
                                 " (values: neu, fits, tif, h5, hdf (HDF4), txt; pictures: png, jpg...)");
        }
        } catch (std::exception &e) {
            nCore::self()->showException(e.what());
            return false;
        }
        phys->setType(PHYS_FILE);
        phys->setShortName(QFileInfo(fname).fileName().toStdString());
        // phys->setName(phys->getShortName()); (the long name says how it was made: kept; the file is the from name)
        if (phys->getName().empty()) phys->setName(fname.toStdString());
        phys->setFromName(fname.toStdString());
        emitPhysChanged(phys);
        return true;
    }
    return false;
}

bool
neutrino::fileClose() {
    saveDefaults();
    qDebug() << "here" << sender();
    nSettings my_set;
    my_set.beginGroup("nPreferences");
    foreach (nPhysD *phys, physList) {
        DEBUG( phys->getName() << " " << phys->getType());
        // if (phys->getType()==PHYS_DYN && my_set.value("askCloseUnsaved",true).toBool() == true) {
        if (askCloseUnsaved && phys->getType()==PHYS_DYN && my_set.value("askCloseUnsaved",true).toBool() == true) {
            int res=QMessageBox::warning(this,tr("Attention"),
                                         tr("The image")+QString("\n")+QString::fromUtf8(phys->getName().c_str())+QString("\n")+tr("has not been saved. Do you want to save it now?"),
                                         QMessageBox::Yes | QMessageBox::No  | QMessageBox::NoToAll | QMessageBox::Cancel);
            switch (res) {
                case QMessageBox::Yes:
                    if (!fileSave(phys)) return false; // save dialog cancelled: don't exit
                    break;
                case QMessageBox::NoToAll:
                    my_set.setValue("askCloseUnsaved",false);
                    break;
                case QMessageBox::Cancel:
                    return false;
            }
        }
    }
    my_set.endGroup();

    for (auto &pan : getPanList()) {
        pan->hide();
        pan->close();
    }


    deleteLater();
    return true;
}

void neutrino::on_actionClose_All_Buffers_triggered() {
    // the displayed image last: removing the others doesn't redisplay anything
    QList<nPhysD*> toClose=getBufferList();
    if (toClose.removeAll(currentBuffer)) toClose.append(currentBuffer);
    for (auto &my_phys : toClose) {
        if (!closeBuffer(my_phys)) break; // Cancel
    }
//    for (auto &my_phys : physList) {
//        qDebug() << "->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->" << my_phys;
//        removePhys(my_phys);
//    }
}
// returns false if the user cancelled
bool neutrino::closeBuffer(nPhysD* my_phys) {
    bool ret=true;
    nSettings my_set;
    my_set.beginGroup("nPreferences");

    if (nPhysExists(my_phys))  {
        // if (my_phys->getType()==PHYS_DYN && my_set.value("askCloseUnsaved",true).toBool() == true) {
        if (askCloseUnsaved && my_phys->getType()==PHYS_DYN && my_set.value("askCloseUnsaved",true).toBool() == true) {
            int res=QMessageBox::warning(this,tr("Attention"),
                                         tr("The image")+QString::fromUtf8(my_phys->getShortName().c_str())+QString("\n")+QString::fromUtf8(my_phys->getName().c_str())+QString("\n")+tr("has not been saved. Do you vant to save it now?"),
                                         QMessageBox::Yes | QMessageBox::No | QMessageBox::NoToAll | QMessageBox::Cancel);
            switch (res) {
                case QMessageBox::Yes:
                    if (fileSave(my_phys)) {
                        removePhys(my_phys);
                    } else {
                        ret=false;
                    }
                    break;
                case QMessageBox::NoToAll:
                    my_set.setValue("askCloseUnsaved",false);
                case QMessageBox::No:
                    removePhys(my_phys);
                    break;
                default:
                    ret=false;
                    break;
            }
        } else {
            removePhys(my_phys);
        }
    }
    my_set.endGroup();

    return ret;
}

void neutrino::closeCurrentBuffer() {
    nPhysD *my_phys=getCurrentBuffer();
    closeBuffer(my_phys);
}

// testing
void
neutrino::createDrawLine() {
    menuPath->setDefaultAction(actionLine);
    statusBar()->showMessage(tr("Click for points, press Esc to finish"));
    nLine *item = new nLine(this);
    item->interactive();
    updateMenuButtons();
    nSettings().setValue("defualtActionPath",menuPath->defaultAction()->text());
}

QString
neutrino::newRect(QRectF rectangle) {
    nRect *item = new nRect(this);
    item->setRect(rectangle);
    return item->toolTip();
}

void
neutrino::newRect(QRectF rectangle, QString name) {
    nRect *item = new nRect(this);
    item->setRect(rectangle);
    item->setToolTip(name);
}

void
neutrino::createDrawRect() {
    menuPath->setDefaultAction(actionRect);
    statusBar()->showMessage(tr("Click for the first point of the rectangle"));
    nRect *item = new nRect(this);
    item->interactive();
    updateMenuButtons();
    nSettings().setValue("defualtActionPath",menuPath->defaultAction()->text());
}

void
neutrino::createDrawPoint() {
    menuPath->setDefaultAction(actionPoint);
    statusBar()->showMessage(tr("Click for the point"));
    nPoint *item = new nPoint(this);
    item->interactive();
    updateMenuButtons();
    nSettings().setValue("defualtActionPath",menuPath->defaultAction()->text());
}

void
neutrino::createDrawEllipse() {
    menuPath->setDefaultAction(actionEllipse);
    statusBar()->showMessage(tr("Click and release to create the ellipse"));
    nEllipse *item = new nEllipse(this);
    item->interactive();
    updateMenuButtons();
    nSettings().setValue("defualtActionPath",menuPath->defaultAction()->text());
}

void neutrino::print()
{
    QPrinter printer(QPrinter::HighResolution);
    QPrintDialog *printDialog = new QPrintDialog(&printer, this);
    if (printDialog->exec() == QDialog::Accepted) {
        my_view->my_mouse.hide();
        QPainter painter(&printer);
        foreach (QGraphicsItem *oggetto, getScene().items() ) {
            if (qgraphicsitem_cast<nLine *>(oggetto)) {
                nLine *my_nline = static_cast<nLine*>(oggetto);
                my_nline->selectThis(false);
            }
        }
        getScene().render(&painter);
        my_view->my_mouse.show();
    }
}

/// Open raw window
nGenericPan*
neutrino::openRAW() {
    QStringList fnames;
    nGenericPan *win = nullptr;
    fnames = QFileDialog::getOpenFileNames(this,tr("Open RAW"),"",tr("Any file")+QString(" (*)"));
    if (fnames.size()) {
        win=getPan("nOpenRAW");
        if (!win) win= new nOpenRAW(this);
        nOpenRAW *winRAW=qobject_cast<nOpenRAW*>(win);
        if (winRAW) winRAW->add(fnames);
    }
    return win;
}

//save and load across restart
void neutrino::saveDefaults() {
    nSettings my_set;
//    qDebug() << my_set.fileName();
    my_set.beginGroup("nPreferences");
    my_set.setValue("geometry", pos());
    // my_set.setValue("comboIconSizeDefault", toolBar->iconSize().width()/10-1);
    my_set.setValue("iconSizePx", toolBar->iconSize().width());

    my_set.beginGroup("Properties");
    foreach(QByteArray ba, dynamicPropertyNames()) {
        if(ba.startsWith("NeuSave")) {
            my_set.setValue(ba, property(ba));
        }
    }
    my_set.endGroup();
    my_set.endGroup();
}

void neutrino::loadDefaults(){
    nSettings my_set;
    my_set.beginGroup("nPreferences");
    move(my_set.value("geometry",pos()).toPoint());
    qDebug() << "Reading defaults from" <<   my_set.fileName();
    qDebug() << ">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>" << toolBar->iconSize();
    // int comboIconSizeDefault=my_set.value("comboIconSizeDefault", toolBar->iconSize().width()/10-1).toInt();
    // QSize mysize=QSize(10*(comboIconSizeDefault+1),10*(comboIconSizeDefault+1));
    // the size of the icons in pixels; the old setting was the index of a combo Small/Normal/Large (10*(index+1) px)
    int iconPx=toolBar->iconSize().width();
    if (my_set.contains("iconSizePx")) iconPx=my_set.value("iconSizePx").toInt();
    else if (my_set.contains("comboIconSizeDefault")) iconPx=10*(my_set.value("comboIconSizeDefault").toInt()+1);
    iconPx=std::clamp(iconPx,8,64);
    QSize mysize=QSize(iconPx,iconPx);
    foreach (QToolBar *obj, findChildren<QToolBar *>()) {
        if (obj->iconSize()!=mysize) {
            obj->hide();
            obj->setIconSize(mysize);
            obj->show();
        }
    }

    if (my_set.childGroups().contains("Properties")) {
        my_set.beginGroup("Properties");
        foreach(QString my_key, my_set.allKeys()) {
            setProperty(my_key.toUtf8().constData(), my_set.value(my_key));
            qDebug() << my_key;
        }
        my_set.endGroup();
    }

    my_set.endGroup();
}

nGenericPan*
neutrino::Preferences() {
    return new nPreferences(this);
}

void neutrino::about() {
    QDialog myabout(this);
    Ui::nAbout my_about;
    my_about.setupUi(&myabout);
    connect(my_about.buttonBox, &QDialogButtonBox::accepted, &myabout, &QDialog::close);
    connect(my_about.buttonBox, &QDialogButtonBox::rejected, &myabout, &QDialog::close);

    my_about.version->setText(QString(neutrinoVersion)+" ("+QApplication::applicationVersion()+")"); // version (git sha)
    QDirIterator it(":licenses/", QDirIterator::Subdirectories);
    QStringList licenses;
    while (it.hasNext()) {
        QString lic=it.next();
        if (lic.contains("Neutrino")) {
            licenses.prepend(lic);
        } else {
            licenses.append(lic);
        }
    }

    for(auto& fname: licenses) {
        QString basename=QFileInfo(fname).completeBaseName();
        QFile lic(fname);
        if (lic.open(QFile::ReadOnly | QFile::Text)) {
            QString licenseText=QTextStream(&lic).readAll().replace("\n","<br>");
            if (!licenseText.isEmpty()) {
                my_about.creditsText->insertHtml("<h1>"+basename+" license :</h1><PRE>");
                my_about.creditsText->insertHtml(licenseText);
                my_about.creditsText->insertHtml("</PRE><br><hr><br>");
            }
        }
    }

    my_about.creditsText->insertHtml("<h2>QT version : "+QLibraryInfo::version().toString()+"</h2>");

    my_about.creditsText->moveCursor(QTextCursor::Start);
    my_about.creditsText->ensureCursorVisible();
    myabout.exec();
}

nLine* neutrino::line(QString name) {
    foreach (QObject* widget, children()) {
        nLine *obj=qobject_cast<nLine *>(widget);
        if (obj && obj->my_w.name->text() == name) {
            return obj;
        }
    }
    return nullptr;
}

nRect* neutrino::rect(QString name) {
    foreach (QObject* widget, children()) {
        nRect *obj=qobject_cast<nRect *>(widget);
        if (obj && obj->my_w.name->text() == name) {
            return obj;
        }
    }
    return nullptr;
}


nGenericPan* neutrino::openPan(QString pName, bool force) {

    nGenericPan *my_pan=nullptr;

    qDebug() << ">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>" << pName;
    int methodIdx=metaObject()->indexOfMethod((pName+"()").toLatin1().constData());
    qDebug() << "methodIdx" << methodIdx;
    if (methodIdx<0 && pName.size()>1) {
        QString tmp_pName=pName;
        tmp_pName.remove(0,1);
        qDebug() << "methodIdx" << methodIdx << pName << tmp_pName;
        methodIdx=metaObject()->indexOfMethod((tmp_pName+"()").toLatin1().constData());
        qDebug() << "methodIdx" << methodIdx << pName << tmp_pName;
        if (methodIdx>=0) {
            pName=tmp_pName;
        }
    }
    qDebug() << "methodIdx" << methodIdx;

    if (methodIdx>=0) {
        if (!strcmp(metaObject()->method(methodIdx).typeName(),"nGenericPan*") &&
                metaObject()->method(methodIdx).parameterTypes().empty()) {
            QMetaObject::invokeMethod(this,pName.toLatin1().constData(),Q_RETURN_ARG(nGenericPan*, my_pan));
        }
    }
    // if (my_pan==nullptr) {
    //     foreach (QAction *my_action, findChildren<QAction *>()) {
    //         if (!my_action->data().isNull()) {
    //             nPluginLoader *my_qplugin=my_action->data().value<nPluginLoader*>();
    //             qDebug() << my_action->data() << my_qplugin;
    //             if (my_qplugin!=nullptr) {
    //                 qDebug() << pName << "plugin action" << my_qplugin->name();
    //                 if (pName==my_qplugin->name()) {
    //                     my_qplugin->run();
    //                     QApplication::processEvents();
    //                     QObject *p_obj = my_qplugin->instance();
    //                     if (p_obj) {
    //                         nPanPlug *iface = qobject_cast<nPanPlug *>(p_obj);
    //                         if (iface) {
    //                             qDebug() << "reloaded";
    //                             my_pan=iface->pan();
    //                             break; // important otherwise pan might get closed in the meanwhile and give segfault
    //                         }
    //                     }
    //                 }
    //             }
    //         }
    //     }
    // }
    if (my_pan==nullptr) {
        if (const nPanPlug *plug=nPanPlug::find(pName)) {
            my_pan=plug->create(this);
        }
    }

    if (force && my_pan==nullptr) {
        my_pan=new nGenericPan(this);
    }
    return my_pan;
}


// ----------------------------------- scripting --------------------------------------

void neutrino::startRecording() {
    recorder->start();
}

void neutrino::stopRecording() {
    recorder->stop();
}

bool neutrino::isRecording() {
    return recorder->isRecording();
}

QString neutrino::recordedScript() {
    return recorder->script();
}

void neutrino::copyImageScript() {
    nPhysD *phys=getCurrentBuffer();
    if (!phys) return;
    const QString script=nRecorder::historyScript(this, phys);
    QApplication::clipboard()->setText(script);
    statusBar()->showMessage(tr("Python script of the image copied to the clipboard"), 5000);
    qWarning().noquote() << script;
}

void neutrino::showRecorder() {
    nRecorderWin *win=findChild<nRecorderWin*>();
    if (!win) win=new nRecorderWin(this);
    win->show();
    win->raise();
    win->activateWindow();
}

nGenericPan* neutrino::getPan(QString name, int occurrence) {
    int my_occurrence=0;
    foreach(nGenericPan* pan, getPanList()) {
        if(pan->panName()==name) {
            if (occurrence == ++my_occurrence) {
                pan->raiseIt();
                return pan;
            }
        }
    }
    return nullptr;
}

nGenericPan* neutrino::newPan(QString my_string) {

    nGenericPan *my_pan=new nGenericPan(this);

    // a name (not a file): the panName of the pan (title, getPan, the saved settings)
    if (!my_string.isEmpty() && !QFileInfo(my_string).exists()) {
        my_pan->setProperty("panName",my_string);
    }

//    if (!my_string.isEmpty() && QFileInfo(my_string).exists()) {
//        QFile file(my_string);
//        file.open(QFile::ReadOnly);
//        QUiLoader loader;
//        QWidget *uiwidget = loader.load(&file);
//        file.close();

//        qDebug() << uiwidget->objectName();

//        if (uiwidget) {
//            my_pan->setProperty("panName",uiwidget->objectName());
//            uiwidget->setParent(my_pan);

//            my_pan->setUnifiedTitleAndToolBarOnMac(uiwidget->property("unifiedTitleAndToolBarOnMac").toBool());
//            foreach (QWidget *my_widget, uiwidget->findChildren<QWidget *>()) {
//                if(my_widget->objectName()=="centralwidget") {
//                    my_pan->setCentralWidget(my_widget);
//                }
//            }
//            foreach (QStatusBar *my_widget, uiwidget->findChildren<QStatusBar *>()) {
//                my_pan->setStatusBar(my_widget);
//            }
//            foreach (QToolBar *my_widget, uiwidget->findChildren<QToolBar *>()) {
//                my_pan->addToolBar(my_widget);
//            }

//            const QMetaObject *metaobject=uiwidget->metaObject();
//            for (int i=0; i<metaobject->propertyCount(); ++i) {
//                QMetaProperty metaproperty = metaobject->property(i);
//                const char *name = metaproperty.name();
//                QVariant value = uiwidget->property(name);
//            }

//            //            my_pan->setCentralWidget(uiwidget);
//            my_pan->show();
//        }
//    }


    return my_pan;
}


// cool functions outside neutrino....
QVariant toVariant(anydata &my_data) {
    if (my_data.is_i()) {
        return QVariant::fromValue(static_cast<int>(my_data));
    } else if (my_data.is_d()) {
        return QVariant::fromValue(static_cast<double>(my_data));
    } else if (my_data.is_vec()) {
        vec2f my_val(my_data.get_str());
        return QVariant::fromValue(QPointF(my_val.x(),my_val.y()));
    } else if (my_data.is_str()) {
        return QVariant::fromValue(QString::fromStdString(static_cast<std::string>(my_data)));
    }
    return QVariant();
}

anydata toAnydata(QVariant &my_variant) {
    bool ok;
    anydata my_data;
    // a number or a point keeps its type: toInt() of a double QVariant succeeds and rounds it (1.5 -> 2)
    switch (my_variant.metaType().id()) {
        case QMetaType::Double: case QMetaType::Float:
            my_data=my_variant.toDouble();
            return my_data;
        case QMetaType::QPointF: case QMetaType::QPoint: {
            QPointF valPoint=my_variant.toPointF();
            my_data=vec2f(valPoint.x(),valPoint.y());
            return my_data;
        }
        default:
            break;
    }
    int valInt=my_variant.toInt(&ok);
    if (ok) {
        my_data=valInt;
    } else {
        double valDouble=my_variant.toDouble(&ok);
        if (ok) {
            my_data=valDouble;
        } else {
            QPointF valPoint=my_variant.toPointF();
            if (!valPoint.isNull()) {
                vec2f my_vec2f(valPoint.x(),valPoint.y());
                my_data=my_vec2f;
            } else {
                std::string valStr=my_variant.toString().toStdString();
                if (!valStr.empty()) {
                    my_data=valStr;
                }
            }
        }
    }
    return my_data;
}

