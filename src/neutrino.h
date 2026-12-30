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

#include <string>
#include <iostream>
#include <vector>
#include <limits>

#include <QVector>
#include <QList>
#include <QSet>

#include <QClipboard>
#include <QMainWindow>
#include <QMouseEvent>
#include <QString>
#include <QPrinter>
#include <QMap>

#ifndef neutrino_H_
#define neutrino_H_

// physImage
#include "nPhysD.h"
#include "nPhysMaths.h"

#include "nGenericPan.h"

// Items
#include "nLine.h"
#include "nRect.h"
#include "nEllipse.h"
#include "nPoint.h"

#include "ui_neutrino.h"
#include "nRecorder.h"

// the New images defaults (preferences) applied to the images of the files when they are opened, see neutrino.cc
typedef QPair<QString,QString> NewImageStep;
typedef QList<NewImageStep> NewImageSteps;
NewImageSteps newImageStepsFromSettings();
NewImageSteps newImageStepsParse(const QString &);
QString newImageStepsText(const NewImageSteps &);
QString newImageStepsApply(nPhysD *&, const NewImageSteps &, const QString &fname);

class neutrino : public QMainWindow, public Ui::neutrino {

    Q_OBJECT

public:

    neutrino();
    ~neutrino();

    QGraphicsScene& getScene();

    QList <QAction *> recentFileActs;
    void updateRecentFileActions(QString=QString());

    nPhysD* currentBuffer;

    QList<nPhysD*> physList;

    // the ids given to the images of this window (also of those closed since): a copy of a closed image (the
    // operations copy the properties, the id too) gets a new id, so a reference to the closed one doesn't find it
    QSet<QString> usedIds;

    // false: closing an image or the window doesn't ask to save the images not saved (e.g. the python module:
    // a script must not wait for a dialog)
    bool askCloseUnsaved=true;

    // records what the user does as a python script (File > Python recorder)
    nRecorder *recorder;

private:
    QList<nGenericPan*> panList;


public slots:
    inline bool nPhysExists(nPhysD* my_phys) {return physList.contains(my_phys);}
    inline int indexOf(nPhysD* my_phys){return physList.indexOf(my_phys);}

    void setGamma(int value);

    void contextMenuEvent(QContextMenuEvent *) override;
    bool event(QEvent *event) override; // (as nGenericPan::event)
    void menuFlipRotate();
    void rotateLeft();
    void rotateRight();
    void flipUpDown();
    void flipLeftRight();
    void transpose();

    void menuPaths();
    void updateMenuButtons();

    // void loadPlugin();
    // void loadPlugin(QString pname, bool launch);
    //
    // void scanPlugins();
    // void scanPlugins(QString);
    // (the plugins are compiled into libNeutrino: nPanPlug.h)
    void addPluginActions();
    QMenu* pluginMenu(QString menuEntry);

    void openRecentFile();
    void clearRecentFile();
    void openRecentBuffer();

    // save and reload across restar
    void saveDefaults();
    void loadDefaults();

    void scanDir(QString dirpath, QString pattern);
    void on_actionOpen_Glob_triggered();
    void on_actionClose_All_Buffers_triggered();
    void closeCurrentBuffer();
    bool closeBuffer(nPhysD*);

    void addPhys(nPhysD*);
    nPhysD* replacePhys(nPhysD*,nPhysD*,bool=true);
    void removePhys(nPhysD*);
    void emitPhysChanged(nPhysD*);
    bool reorderPhys(QList<nPhysD*>);
    void showPhys(nPhysD* my_phys=nullptr);
    void addShowPhys(nPhysD*);

    nPhysD* getBuffer(int);

    nPhysD* getBuffer(QString);
    // the image with this id (nPhysImageF::getId), nullptr if none
    nPhysD* getBufferById(QString);

    inline nPhysD* getCurrentBuffer() {
        return (physList.size() ? (nPhysExists(currentBuffer)? currentBuffer : nullptr) : nullptr);
    }

    inline QList<nPhysD *> getBufferList() {return physList;}
    inline QList<nGenericPan*> getPanList() {return panList;}

    // menu actions
    void addMenuBuffers(nPhysD*);
    QString menuBufferText(nPhysD*);
    // File
    neutrino* fileNew();

    // opener: a plugin or "Neutrino" (its own readers). Empty: neutrino if it can, or else the first plugin that
    // can (nPanPlug::forFile); it never asks (python, other plugins). No file: the dialog
    QList<nPhysD*> fileOpen(QString=QString(""), QString opener=QString());
    QList<nPhysD*> fileOpen(QStringList);
    // a file opened by the user: asks what to use if several can open it (neutrino and the plugins)
    QList<nPhysD*> fileOpenAsk(QString);
    void fileReopen();

    QString getFileSave();
    bool confirmPictureFormat(QString);
    void fileSave();
    bool fileSave(nPhysD*);
    void fileSave(QString);
    bool fileSave(nPhysD*,QString);
    void on_actionSave_numebered_serie_triggered();
    bool fileClose();
    //	void file_quit_slot();

    QList <nPhysD *> openSession(QString);
    void saveSession(QString=QString());
    std::string getPanData();
    void setPanData(std::string);

    void exportGraphics();
    void exportAllGraphics();
    void exportAllGraphicsOriginalName();
    void exportGraphics(QString);

    void createDrawLine();

    QString newRect(QRectF);
    void newRect(QRectF,QString);
    void createDrawRect();

    void createDrawEllipse();

    void createDrawPoint();

    void mouseposition(QPointF=QPointF());
    void mouseClickPosition(QPointF=QPointF());

    void zoomChanged(double);

    void keyPressEvent (QKeyEvent *) override;
    void keyReleaseEvent (QKeyEvent *) override;

    void closeEvent(QCloseEvent *) override;

    void print();

    double getZoom();

    void emitBufferChanged(nPhysD* = nullptr);

    nGenericPan* openRAW();

    void about();

    nGenericPan* Preferences();

    nGenericPan* openPan(QString,bool=true);

    void emitPanAdd(nGenericPan*);
    void emitPanDel(nGenericPan*);

    // to python

    nLine* line(QString);
    nRect* rect(QString);

    void dragEnterEvent(QDragEnterEvent *) override;
    void dragMoveEvent(QDragMoveEvent *) override;
    void dropEvent(QDropEvent *) override;

    nGenericPan* newPan(QString=QString());
    nGenericPan* getPan(QString, int=1);

    void on_actionKeyboard_shortcut_triggered();

    // the python recorder (python: the script of the user's actions in this window)
    void startRecording();
    void stopRecording();
    bool isRecording();
    QString recordedScript();
    void showRecorder();
    // the python script that makes the visible image again (nRecorder::historyScript), to the clipboard
    void copyImageScript();

signals:
    void colorValue(double);

    // signals for communications with pans
    void mouseAtMatrix(QPointF);					// mouse position on the matrix, no scale
    void mouseAtWorld(QPointF);					// mouse position with scale, relative to reference
    void mouseClickAtWorld(QPointF);
    void nZoom(double);

    void bufferChanged(nPhysD*);						// visible image update
    void physAdd(nPhysD*);
    void physDel(nPhysD*);
    void physReplace(std::pair<nPhysD*,nPhysD*>);
    void physChanged(nPhysD*);                          // name, scale, origin... of an image changed (not necessarily the visible one)
    void physReordered();                               // physList order changed (indexes shown in combos/lists)

    void keyPressEvent();
    void closeAll();
    void panAdd(nGenericPan*);
    void panDel(nGenericPan*);

};

QVariant toVariant(anydata &my_data);

anydata toAnydata(QVariant &my_variant);

#endif
