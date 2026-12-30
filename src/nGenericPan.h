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

#ifndef generic_pan_H
#define generic_pan_H

#include <QtGui>
#include <QWidget>

#include <QComboBox>
#include <QGestureEvent>
#include <QGraphicsScene>
#include <QMainWindow>
#include <QByteArray>

#include <QTextBrowser>
#include <QPrinter>
#include <QPrintDialog>

#include <iostream>
#include <functional>
#include "nPhysD.h"
#include "panThread.h"


#include "nPanPlug.h"
#include "nCore.h"
#include "nRecorder.h"

class neutrino;
// class nApp;

typedef void (*ifunc)(void *, phys_progress &);

class nHelpTextBrowser : public QTextBrowser {
    Q_OBJECT
public:
    nHelpTextBrowser(QWidget* parent) : QTextBrowser(parent) {}

    // the pages made by the program (e.g. the keyboard shortcuts of the menus): their html by url, empty for the
    // others (read from the resources)
    std::function<QString(const QUrl&)> generated;
    QVariant loadResource(int type, const QUrl &name) override {
        if (generated && type==QTextDocument::HtmlResource) {
            QString html=generated(name);
            if (!html.isEmpty()) return html;
        }
        return QTextBrowser::loadResource(type,name);
    }

public slots:
    void print() {
        QPrinter printer(QPrinter::HighResolution);
        QPrintDialog dialog(&printer,this);
        dialog.setWindowTitle(tr("Print Help"));
        if (dialog.exec() == QDialog::Accepted) {
            document()->print(&printer);
        }
    }
};


class nGenericPan : public QMainWindow {
    Q_OBJECT

public:
    Q_INVOKABLE nGenericPan(){}
    Q_INVOKABLE nGenericPan(neutrino *);
    ~nGenericPan() override {}

    QPointer<neutrino> nparent;
    // QPointer<nApp> napp;
    // shared palettes, log and preferences (nApp is the QApplication only in the executable)
    QPointer<nCore> napp;

    nPhysD *currentBuffer;

    // thread stuff
    panThread nThread;
    // runThread is running (the pan handles events meanwhile): the steps of a pan triggered then should not run
    bool inRunThread=false;

    QPointer<QMainWindow> helpwin;
    QPointer<QWidget> widgetNames; // the overlay of showWidgetNames

    // the values of the .ui (and of the constructor), before the saved ones (show): the python recorder writes
    // only those that differ
    QList<nRecorder::Entry> uiDefaults;

    // for the python script of its images (nRecorder::historyScript): an id of the pan (one per window of the pan),
    // its last command (the button or action clicked, until the next one) and its run (a number that grows: the
    // images made by the same run with the same values are made again by one click)
    QString panId;
    QString command;
    qint64 commandRun=0;
    static qint64 newRun();
    void beginCommand(const QString&);
    void endCommand();
    QObject* commandFilter();

public slots:

    void raiseNeutrino();

    QString panName();
    void grabSave();
    void help();

    // the menu of the toolbar (gear): copy as python, widget names, screenshot, reset
    // closes the pan and opens it again with the values of the .ui (as opening it with Alt)
    void reopenWithoutSavedValues();
    // the object names (for python: set, get, button) drawn on the widgets
    void showWidgetNames(bool);

    void showMessage(QString);
    void showMessage(QString,int);
    // a file with one of the extensions registered by the plugin (NEUTRINO_PLUGIN), from neutrino::fileOpen
    virtual void openFile(QString) { }

    virtual void mouseAtMatrix(QPointF) { }
    virtual void mouseAtWorld(QPointF) { }

    virtual void nZoom(double) { }

    virtual void imageMousePress(QPointF) { }
    virtual void imageMouseRelease(QPointF) { }

    void physAdd(nPhysD *);
    void physDel(nPhysD *);
    void refreshComboNames();

    virtual void bufferChanged(nPhysD *);

    // threads
    void runThread(void *iparams, ifunc, QString=QString("Calculating"), int=0);

    // to sync image list on combos on the widget
    void comboChanged(int);
    nPhysD* getPhysFromCombo(QComboBox*);

    QString getNameForCombo(QComboBox*,nPhysD *);

    void raiseIt();

    void closeEvent(QCloseEvent*) override;

    //settings
    void loadDefaults();
    void saveDefaults();
    virtual void loadSettings(QString=QString());
    virtual void saveSettings(QString=QString());
    virtual void loadSettings(QSettings&);
    virtual void saveSettings(QSettings&);
    void loadUi(QSettings&);
    void saveUi(QSettings&);

    bool nPhysExists(nPhysD*);

    // the images made by the pan go to the window through these (not nparent->...): they get the pan in their
    // history (stampHistory) and then go to neutrino::addPhys, addShowPhys, replacePhys
    void addPhys(nPhysD*);
    void addShowPhys(nPhysD*);
    nPhysD* replacePhys(nPhysD*, nPhysD*, bool=true);
    // the history of an image made by the pan: op = the pan, inputs = the images of its image combos, output = the
    // short name (the long name: Pan(input, ..., output=name)); its state (the values of the widgets and objects, as
    // get gives them, the images by id) in the property phys_pan_state. The source file is kept
    void stampHistory(nPhysD*, nPhysD *replaced=nullptr); // (replaced: the image it replaces, not an input)
    // the values of the pan, a line "name = value" each (stampHistory)
    QString stateText();

    // script stuff
    void set(QString, QVariant, int=1);
    QVariant get(QString, int=1);
    QList<QList<qreal> >  getData(QString, int=1);
    void button(QString, int=1);
    QStringList widgets();
    // the names that get and set take, with their kind (the class): the widgets by object name, the objects of the
    // pan (lines, rectangles, points, ellipses) by their name (tooltip)
    QList<std::pair<QString,QString>> entries();

    // the data calculated by the pan (python: Pan.results(what), a dict; lists of numbers are numpy arrays).
    // The default has the curves of the plots: {plot: {graph: {"x": [...], "y": [...]}}}; a plugin reimplements it
    // to give its own results (e.g. Visar: velocity, reflectivity... of each VISAR).
    // what (optional, invalid for all) selects a part, as the pan likes: here the object name of a plot
    Q_INVOKABLE virtual QVariantMap results(QVariant what=QVariant());

    // the objects of the pan that a new pan doesn't have (made by the user or by the saved values, e.g. the shapes
    // of Interferometry): {object name: the python call of the pan that makes it, e.g. addShape("interpolateShape1")}.
    // The python recorder writes the call before setting the object
    virtual QList<std::pair<QString,QString>> scriptObjects() { return {}; }

    void show(bool onlyOneAllowed=false);

    void keyPressEvent(QKeyEvent *event) override;
    // the deleteLater of the pan: its children are destroyed after the destructors of the plugin and their signals
    // (destroyed, currentChanged of the tabs...) must not reach its slots (function pointer connections call them)
    bool event(QEvent *event) override;
    void print();


protected:
    void decorate(QWidget *wdg);
    void focusOutEvent(QFocusEvent *event) override;

};

//Q_DECLARE_METATYPE(nGenericPan*);

#endif
