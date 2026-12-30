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
#ifndef nRecorder_H_
#define nRecorder_H_

#include <QObject>
#include <QPointer>
#include <QHash>
#include <QSet>
#include <QStringList>
#include <QVariant>

class neutrino;
class nGenericPan;
class QAction;
class nPhysD;

// Records what the user does in a window as a python script of the neutrino module (the same commands as
// "Copy as Python": w.fileOpen, w.openPan, pan.set, pan.button...).
// What is the user's: a change of a widget of a pan is recorded only if the user is acting on that widget (the last
// mouse/key/wheel event went to it or to one of its children, or it is losing the focus, which commits a spin box);
// the changes made by the pans themselves (e.g. a button that fills other boxes), by loading the settings or by
// python are their consequences and are not written: replaying the command reproduces them. The UI entry points of
// the window (open a file, open a pan from the menus, drop) are marked with UserScope; what happens inside them
// (e.g. the pans of a session) is not written.
// The widgets are connected only when the user first touches them (also those made later, e.g. the tabs of Visar).
// Images are referred to by their short name, w.image("name") (the last image with that name) or
// w.image("name", k) (the k-th), as the window has them when they are used.
// The script opens the pans with the values of their .ui (panWithoutSavedValues) and then sets those that differ.
class nRecorder : public QObject {
    Q_OBJECT

public:
    explicit nRecorder(neutrino *);

    bool isRecording() const { return recording; }
    QString script() const;

    // the user's actions of the window (menus, drop): what they open is written, what happens inside is not
    class UserScope {
    public:
        explicit UserScope(neutrino *);
        ~UserScope();
    private:
        QPointer<nRecorder> rec;
    };
    // neutrino::fileOpen of an existing file: written if inside a UserScope (and not inside another file)
    class FileScope {
    public:
        // plugin: the one chosen by the user to open it (empty: not chosen)
        FileScope(neutrino *, const QString &fname, const QString &plugin=QString());
        ~FileScope();
    private:
        QPointer<nRecorder> rec;
    };

    // neutrino::emitPanAdd, emitPanDel
    void panOpened(nGenericPan*);
    void panClosed(nGenericPan*);

    // the values of a pan as python literals, a line per name of entries() (nGenericPan::show keeps those of the
    // .ui: the script writes only the values that differ, and the image combos)
    struct Entry {
        QString name;
        int occurrence;
        QString value;
        bool image;
        nPhysD *phys=nullptr; // (image combos: compared by the image, the text may change)
    };
    static QList<Entry> panState(nGenericPan*);

    // the setup of a pan in a script, from a pan opened with the values of its .ui: the values that differ from
    // them (and the image combos), then the calls that make the objects a new pan doesn't have (scriptObjects),
    // then the values of these (and of the widgets made by the values set before, e.g. the tabs of Visar).
    // An item is a call of the pan if call is not empty, otherwise the set of entry
    struct SetupItem {
        QString call;
        Entry entry;
    };
    static QList<SetupItem> panSetup(nGenericPan*, const QList<Entry> &defaults, const QList<Entry> &state);
    // the setup as text, a call of the pan per line (set("name", value), addShape("name")...), the images as
    // image("id", "short name"): the property phys_pan_state of the images made by the pan (nGenericPan::stampHistory).
    // The image combos with one of the images in skip are left out (the result itself, the image it replaces)
    static QString panSetupText(nGenericPan*, const QList<nPhysD*> &skip={});

    // the python script that makes this image again, from its history: the files it comes from (fileOpen), then
    // the runs of the pans that made it and the images it needs (the properties phys_pan_*: the pan, its setup,
    // the command), in the order they ran
    static QString historyScript(neutrino*, nPhysD*);

    // python literals
    static QString quoted(QString);
    static QString literal(const QVariant&);
    // w.image("short name") (or w.image("short name", k) if it is not the last of that name), None if not there
    static QString imageRef(neutrino*, nPhysD*);

public slots:
    void start();
    void stop();

signals:
    void scriptChanged();
    void recordingChanged(bool);

protected:
    bool eventFilter(QObject*, QEvent*) override;

private:
    QPointer<neutrino> neu;
    bool recording=false;
    QStringList lines;
    // the New images defaults written in the script (w.setProperty("newImageDefaults", ...)), null before the first
    QString defaultsWritten;
    QStringList keys; // of each line: (pan, name, occurrence) for a set, empty for the others
    QString lastKey; // the last line sets this (pan, name, occurrence): a new value replaces it (drag, typing)

    QHash<nGenericPan*, QString> panVar;
    // the values of each pan as the script has them: set by the script or by the commands it replays. Before a
    // command the values that differ (consequences of intermediate values, e.g. an operation that checks another
    // radio button, then merged with the next change of the same widget) are written
    QHash<nGenericPan*, QList<Entry>> known;
    QSet<QString> usedVars;

    // the last user input (the receiver of a mouse press, key, wheel, shortcut), the widget losing the focus
    QPointer<QObject> lastInput, focusOut;
    const QEvent *lastEvent=nullptr; // (the same event propagated to the parents)
    int lastType=0;
    quint64 lastStamp=0;

    QSet<QObject*> connected;
    QList<QMetaObject::Connection> connections;
    QHash<QObject*, int> commandPos; // where the command goes (before what its slot does, after the commits)

    int userScope=0, suppress=0;

    void addLine(const QString &line, const QString &key=QString());
    void insertLine(int pos, const QString &line);
    QString panVarFor(nGenericPan*, int *pos=nullptr);
    QString newPanVar(nGenericPan*);
    void writePanState(nGenericPan*, const QString &var, const QList<Entry> &defaults);
    void addSet(nGenericPan*, const QString &name, int occurrence, const QString &value);
    void writeSet(const QString &var, const QString &name, int occurrence, const QString &value);
    void syncPan(nGenericPan*);

    void prepare(QObject*);
    void prepareAction(QAction*);
    void connectValue(QObject*);
    void connectButton(QObject*);
    void connectObjects();
    void track(QObject*, const QMetaObject::Connection&);

    void valueChanged(QObject*);
    void buttonClicked(QObject*);
    void actionTriggered(QAction*);
    void objectChanged(QObject*);
    void bufferChanged(nPhysD*);

    bool userIsOn(QObject*) const;
    bool userOutsidePans() const;
};

#endif
