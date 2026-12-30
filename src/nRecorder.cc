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
#include "nRecorder.h"
#include "nSettings.h"
#include "nRecorderWin.h"
#include "neutrino.h"
#include "nGenericPan.h"
#include "nPanPlug.h"

#include <cmath>
#include <functional>

#include <QRegularExpression>

#include <QAbstractItemView>
#include <QApplication>
#include <QCheckBox>
#include <QClipboard>
#include <QComboBox>
#include <QDateTime>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QGroupBox>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QRadioButton>
#include <QSaveFile>
#include <QSettings>
#include <QSpinBox>
#include <QTabBar>
#include <QTabWidget>
#include <QTextEdit>
#include <QToolButton>

// ------------------------------------------------------------ helpers

namespace {

// the widgets that set/get know (the same classes, see nGenericPan::set), and the buttons
enum Kind { None, Combo, DSpin, Spin, Plain, Text, Line, Check, Radio, Tab, Button };

Kind kindOf(QObject *o) {
    if (qobject_cast<QComboBox*>(o)) return Combo;
    if (qobject_cast<QDoubleSpinBox*>(o)) return DSpin;
    if (qobject_cast<QSpinBox*>(o)) return Spin;
    if (qobject_cast<QPlainTextEdit*>(o)) return Plain;
    if (qobject_cast<QTextEdit*>(o)) return Text;
    if (qobject_cast<QLineEdit*>(o)) return Line;
    if (qobject_cast<QCheckBox*>(o)) return Check;
    if (qobject_cast<QRadioButton*>(o)) return Radio;
    if (qobject_cast<QTabWidget*>(o)) return Tab;
    if (qobject_cast<QPushButton*>(o) || qobject_cast<QToolButton*>(o)) return Button;
    return None;
}

// a name set/get/button can use (not those of Qt, e.g. the line edit inside a spin box)
bool named(QObject *o) {
    return !o->objectName().isEmpty() && !o->objectName().startsWith("qt_");
}

nGenericPan* panOf(QObject *obj) {
    for (QObject *o=obj; o; o=o->parent()) {
        if (nGenericPan *pan=qobject_cast<nGenericPan*>(o)) return pan;
    }
    return nullptr;
}

bool isAncestorOrSelf(const QObject *anc, const QObject *obj) {
    for (const QObject *o=obj; o; o=o->parent()) {
        if (o==anc) return true;
    }
    return false;
}

// the radio buttons are set by their group (nGenericPan::set: the group box with that name)
QGroupBox* groupOf(QObject *radio) {
    for (QObject *o=radio->parent(); o; o=o->parent()) {
        QGroupBox *g=qobject_cast<QGroupBox*>(o);
        if (g && named(g)) return g;
        if (qobject_cast<nGenericPan*>(o)) break;
    }
    return nullptr;
}

// the occurrence that set/get take: the position among the widgets of that class with that name
template<class T> int occurrenceOf(nGenericPan *pan, QObject *w) {
    int occ=0;
    for (T *o : pan->findChildren<T*>()) {
        if (o->objectName()==w->objectName()) {
            occ++;
            if (o==w) return occ;
        }
    }
    return 1;
}

// the objects of a pan (lines, rectangles, points, ellipses): by their name (tooltip), among those of the pan
template<class T> int objectOccurrence(nGenericPan *pan, T *obj) {
    int occ=0;
    for (T *o : pan->nparent->template findChildren<T*>()) {
        if (o->parent()==pan && o->toolTip()==obj->toolTip()) {
            occ++;
            if (o==obj) return occ;
        }
    }
    return 1;
}

QString occArg(int occurrence) {
    return occurrence>1 ? ", "+QString::number(occurrence) : QString();
}

// the actions of the window that change the images (the others change the view, or open a dialog)
const QStringList windowActions={"actionRotate_left","actionRotate_right","actionFlip_up_down",
                                 "actionFlip_left_right","actionTranspose","actionClose_Buffer"};

}

// ------------------------------------------------------------ scopes

nRecorder::UserScope::UserScope(neutrino *neu) : rec(neu ? neu->recorder : nullptr) {
    if (rec) rec->userScope++;
}

nRecorder::UserScope::~UserScope() {
    if (rec) rec->userScope--;
}

nRecorder::FileScope::FileScope(neutrino *neu, const QString &fname, const QString &plugin) : rec(neu ? neu->recorder : nullptr) {
    if (!rec) return;
    if (rec->recording && rec->userScope>0 && rec->suppress==0) {
        // the New images defaults this open will use (neutrino::fileOpen), if they changed: the script gives the same
        // images on another computer. Not for the plugins and the sessions, which don't use them
        if (plugin.isEmpty() && QFileInfo(fname).suffix().toLower()!="neus") {
            const QVariant forced=neu->property("newImageDefaults");
            const QString defaults=newImageStepsText(forced.isValid() ? newImageStepsParse(forced.toString()) : newImageStepsFromSettings());
            if (rec->defaultsWritten.isNull() || defaults!=rec->defaultsWritten) {
                rec->addLine("w.setProperty(\"newImageDefaults\", "+quoted(defaults)+")");
                rec->defaultsWritten=defaults.isNull() ? QString("") : defaults;
            }
        }
        rec->addLine("w.fileOpen("+quoted(QFileInfo(fname).absoluteFilePath())+(plugin.isEmpty() ? QString() : ", "+quoted(plugin))+")");
    }
    rec->suppress++;
}

nRecorder::FileScope::~FileScope() {
    if (rec) rec->suppress--;
}

// ------------------------------------------------------------ literals

QString nRecorder::quoted(QString str) {
    return "\""+str.replace("\\","\\\\").replace("\"","\\\"").replace("\n","\\n").replace("\t","\\t")+"\"";
}

QString nRecorder::literal(const QVariant &v) {
    if (!v.isValid()) return "None";
    switch (v.metaType().id()) {
        case QMetaType::Bool:
            return v.toBool() ? "True" : "False";
        case QMetaType::Int: case QMetaType::UInt: case QMetaType::Long: case QMetaType::ULong:
        case QMetaType::LongLong: case QMetaType::ULongLong: case QMetaType::Short: case QMetaType::UShort:
            return QString::number(v.toLongLong());
        case QMetaType::Double: case QMetaType::Float: {
            const double d=v.toDouble();
            if (std::isnan(d)) return "float(\"nan\")";
            if (std::isinf(d)) return d>0 ? "float(\"inf\")" : "-float(\"inf\")";
            // the shortest text that reads back as the same double: a replayed set doesn't move the value
            return QString::number(d,'g',QLocale::FloatingPointShortest);
        }
        case QMetaType::QPointF: case QMetaType::QPoint: {
            const QPointF p=v.toPointF();
            return "("+literal(p.x())+", "+literal(p.y())+")";
        }
        case QMetaType::QRectF: case QMetaType::QRect: {
            const QRectF r=v.toRectF();
            return "("+literal(r.x())+", "+literal(r.y())+", "+literal(r.width())+", "+literal(r.height())+")";
        }
        case QMetaType::QVariantList: {
            QStringList items;
            for (auto &item : v.toList()) items << literal(item);
            return "["+items.join(", ")+"]";
        }
        default:
            return quoted(v.toString());
    }
}

QString nRecorder::imageRef(neutrino *neu, nPhysD *phys) {
    if (!neu || !phys || !neu->nPhysExists(phys)) return "None";
    // as Window.image: the images with that short name (the long name if it has none)
    QString name=QString::fromStdString(phys->getShortName());
    QList<nPhysD*> same;
    if (!name.isEmpty()) {
        for (auto &img : neu->getBufferList()) {
            if (QString::fromStdString(img->getShortName())==name) same << img;
        }
    } else {
        name=QString::fromStdString(phys->getName());
        for (auto &img : neu->getBufferList()) {
            if (img->getShortName().empty() && QString::fromStdString(img->getName())==name) same << img;
        }
    }
    const int k=same.indexOf(phys)+1;
    return "w.image("+quoted(name)+(k>0 && k<same.size() ? ", "+QString::number(k) : QString())+")";
}

QList<nRecorder::Entry> nRecorder::panState(nGenericPan *pan) {
    QList<Entry> ret;
    if (!pan || !pan->nparent) return ret;
    QHash<QString,int> count;
    for (auto &[name, kind] : pan->entries()) {
        const int occ=++count[name];
        Entry e{name, occ, QString(), false};
        QComboBox *combo=nullptr;
        int n=0;
        for (QComboBox *c : pan->findChildren<QComboBox*>()) {
            if (c->objectName()==name && ++n==occ) {
                combo=c;
                break;
            }
        }
        if (combo && combo->metaObject()->className()==kind && combo->property("neutrinoImage").isValid()) {
            e.image=true;
            e.phys=pan->getPhysFromCombo(combo);
            if (!pan->nPhysExists(e.phys)) e.phys=nullptr;
            e.value=imageRef(pan->nparent, e.phys);
        } else {
            e.value=literal(pan->get(name, occ));
        }
        ret << e;
    }
    return ret;
}

QList<nRecorder::SetupItem> nRecorder::panSetup(nGenericPan *pan, const QList<Entry> &defaults, const QList<Entry> &state) {
    QList<SetupItem> ret;
    QHash<QString,QString> def;
    QSet<QString> defNames;
    for (auto &e : defaults) {
        def[e.name+"\n"+QString::number(e.occurrence)]=e.value;
        defNames.insert(e.name);
    }
    for (auto &e : state) {
        if (!defNames.contains(e.name)) continue;
        const QString key=e.name+"\n"+QString::number(e.occurrence);
        if (e.image ? e.phys!=nullptr : (!def.contains(key) || def[key]!=e.value)) ret << SetupItem{QString(), e};
    }
    for (auto &[name, call] : pan->scriptObjects()) {
        if (!defNames.contains(name)) ret << SetupItem{call, Entry{}};
    }
    for (auto &e : state) {
        if (!defNames.contains(e.name) && !(e.image && !e.phys)) ret << SetupItem{QString(), e};
    }
    return ret;
}

QString nRecorder::panSetupText(nGenericPan *pan, const QList<nPhysD*> &skip) {
    QStringList out;
    for (auto &item : panSetup(pan, pan->uiDefaults, panState(pan))) {
        if (!item.call.isEmpty()) {
            out << item.call;
            continue;
        }
        const Entry &e=item.entry;
        QString value=e.value;
        if (e.image) {
            if (skip.contains(e.phys)) continue;
            value="image("+quoted(QString::fromStdString(e.phys->getId()))+", "+quoted(QString::fromStdString(e.phys->getShortName()))+")";
        }
        out << "set("+quoted(e.name)+", "+value+occArg(e.occurrence)+")";
    }
    return out.join("\n");
}

// ------------------------------------------------------------ recorder

nRecorder::nRecorder(neutrino *parent) : QObject(parent), neu(parent) {
}

QString nRecorder::script() const {
    // return lines.join("\n")+"\n\n# neutrino.exec()  # keeps the window open\n";
    // a set followed by another of the same name with only sets in between is not needed (e.g. the saved value
    // of a pan, then the one typed by the user)
    QStringList out;
    QSet<QString> later;
    for (int i=lines.size()-1; i>=0; i--) {
        const QString key=keys.value(i);
        if (key.isEmpty()) {
            later.clear();
        } else if (later.contains(key)) {
            continue;
        } else {
            later.insert(key);
        }
        out.prepend(lines[i]);
    }
    return out.join("\n")+"\n\n# neutrino.exec()  # keeps the window open\n";
}

void nRecorder::addLine(const QString &line, const QString &key) {
    if (!key.isEmpty() && key==lastKey && !lines.isEmpty()) {
        lines.last()=line;
    } else {
        lines << line;
        keys << key;
    }
    lastKey=key;
    emit scriptChanged();
}

void nRecorder::insertLine(int pos, const QString &line) {
    pos=std::clamp<int>(pos, 0, lines.size());
    lines.insert(pos, line);
    keys.insert(pos, QString());
    lastKey.clear();
    emit scriptChanged();
}

QString nRecorder::newPanVar(nGenericPan *pan) {
    QString base;
    for (QChar c : pan->panName().toLower()) {
        base += (c.isLetterOrNumber() && c.unicode()<128) ? c : QChar('_');
    }
    while (base.contains("__")) base.replace("__","_");
    if (base.endsWith("_")) base.chop(1);
    if (base.isEmpty() || base.at(0).isDigit()) base="pan_"+base;
    QString var=base;
    for (int i=2; usedVars.contains(var); i++) var=base+"_"+QString::number(i);
    usedVars.insert(var);
    panVar[pan]=var;
    connect(pan, &QObject::destroyed, this, [this, pan]() { panVar.remove(pan); known.remove(pan); });
    return var;
}

// a pan the script doesn't know (opened by a file, by a pan, by python...): taken as it is in the window.
// With pos, its line goes there (before a command inserted at pos, which moves on by one), otherwise at the end
QString nRecorder::panVarFor(nGenericPan *pan, int *pos) {
    if (panVar.contains(pan)) return panVar[pan];
    int occurrence=0;
    for (auto &p : neu->getPanList()) {
        if (p->panName()==pan->panName()) occurrence++;
        if (p==pan) break;
    }
    const QString var=newPanVar(pan);
    const QString line=var+" = w.getPan("+quoted(pan->panName())+occArg(occurrence)+")  # (not opened by the script)";
    // addLine(line);
    if (pos) {
        *pos=std::clamp<int>(*pos, 0, lines.size());
        insertLine((*pos)++, line);
    } else {
        addLine(line);
    }
    return var;
}

void nRecorder::writeSet(const QString &var, const QString &name, int occurrence, const QString &value) {
    addLine(var+".set("+quoted(name)+", "+value+occArg(occurrence)+")", var+"\n"+name+"\n"+QString::number(occurrence));
}

void nRecorder::writePanState(nGenericPan *pan, const QString &var, const QList<Entry> &defaults) {
    const QList<Entry> state=panState(pan);
    for (auto &item : panSetup(pan, defaults, state)) {
        if (item.call.isEmpty()) {
            writeSet(var, item.entry.name, item.entry.occurrence, item.entry.value);
        } else {
            addLine(var+"."+item.call);
        }
    }
    known[pan]=state;
}

void nRecorder::addSet(nGenericPan *pan, const QString &name, int occurrence, const QString &value) {
    const QString var=panVarFor(pan);
    // addLine(var+".set("+quoted(name)+", "+value+occArg(occurrence)+")", var+"\n"+name+"\n"+QString::number(occurrence));
    writeSet(var, name, occurrence, value);
    if (!known.contains(pan)) return;
    for (auto &e : known[pan]) {
        if (e.name==name && e.occurrence==occurrence) {
            e.value=value;
            if (e.image) e.phys=nullptr; // (taken again at the next sync)
            break;
        }
    }
}

// before a command: the values of the pan that the script doesn't have
void nRecorder::syncPan(nGenericPan *pan) {
    if (!pan) return;
    const QList<Entry> state=panState(pan);
    if (!known.contains(pan)) { // (a pan the script takes as it is, w.getPan)
        known[pan]=state;
        return;
    }
    QHash<QString,const Entry*> old;
    for (auto &e : known[pan]) old[e.name+"\n"+QString::number(e.occurrence)]=&e;
    QList<const Entry*> diff;
    for (auto &e : state) {
        const Entry *o=old.value(e.name+"\n"+QString::number(e.occurrence), nullptr);
        const bool same = o && (e.image ? (o->phys ? o->phys==e.phys : o->value==e.value) : o->value==e.value);
        if (!same && !(e.image && !e.phys)) diff << &e;
    }
    if (!diff.isEmpty()) {
        const QString var=panVarFor(pan);
        for (auto e : diff) writeSet(var, e->name, e->occurrence, e->value);
    }
    known[pan]=state;
}

void nRecorder::start() {
    if (recording || !neu) return;
    lines.clear();
    lastKey.clear();
    defaultsWritten=QString();
    panVar.clear();
    known.clear();
    usedVars={"w","neutrino","app"};
    commandPos.clear();
    lastInput=nullptr;
    focusOut=nullptr;
    recording=true;

    keys.clear();
    for (auto &line : {"# recorded by Neutrino, "+QDateTime::currentDateTime().toString(Qt::ISODate), QString("import neutrino"),
                       QString(), QString("neutrino.app()"), QString("w = neutrino.Window()"),
                       QString("# the pans open with the values of their .ui: the script sets those that differ"),
                       QString("w.setProperty(\"panWithoutSavedValues\", True)")}) {
        addLine(line);
    }
    QStringList files;
    for (auto &img : neu->getBufferList()) {
        const QString from=QString::fromStdString(img->getFromName());
        if (img->getType()==PHYS_FILE && QFileInfo(from).isFile()) {
            if (!files.contains(from)) {
                files << from;
                addLine("w.fileOpen("+quoted(QFileInfo(from).absoluteFilePath())+")");
            }
        } else {
            addLine("# image "+quoted(QString::fromStdString(img->getShortName()))+" ("+
                    QString::fromStdString(img->getName())+"): not from a file, not in the script");
        }
    }
    if (neu->getCurrentBuffer()) addLine(imageRef(neu, neu->getCurrentBuffer())+".show()");
    for (auto &pan : neu->getPanList()) {
        const QString cls=pan->metaObject()->className();
        const QString var=newPanVar(pan);
        addLine("");
        if (!nPanPlug::find(cls)) addLine("# "+pan->panName()+": not a plugin, it may not open from python");
        addLine(var+" = w.openPan("+quoted(cls)+")");
        writePanState(pan, var, pan->uiDefaults);
    }
    addLine("");

    // the window: the visible image and the actions that change the images (also from the menu bar of macOS,
    // which gives no events)
    track(neu, connect(neu, &neutrino::bufferChanged, this, &nRecorder::bufferChanged));
    for (auto &name : windowActions) {
        for (QAction *act : neu->findChildren<QAction*>(name)) {
            if (!panOf(act)) track(act, connect(act, &QAction::triggered, this, [this, act]() { actionTriggered(act); }));
        }
    }
    connectObjects();
    qApp->installEventFilter(this);
    emit recordingChanged(true);
    emit scriptChanged();
}

void nRecorder::stop() {
    if (!recording) return;
    qApp->removeEventFilter(this);
    for (auto &c : connections) disconnect(c);
    connections.clear();
    connected.clear();
    recording=false;
    emit recordingChanged(false);
    emit scriptChanged();
}

void nRecorder::track(QObject *obj, const QMetaObject::Connection &c) {
    connections << c;
    if (!connected.contains(obj)) {
        connected.insert(obj);
        connections << connect(obj, &QObject::destroyed, this, [this, obj]() { connected.remove(obj); commandPos.remove(obj); });
    }
}

// ------------------------------------------------------------ pans

void nRecorder::panOpened(nGenericPan *pan) {
    if (!recording || !pan || pan->nparent!=neu || suppress>0 || userScope==0 || panVar.contains(pan)) return;
    const QString cls=pan->metaObject()->className();
    const QString var=newPanVar(pan);
    addLine("");
    if (!nPanPlug::find(cls)) addLine("# "+pan->panName()+": not a plugin, it may not open from python");
    addLine(var+" = w.openPan("+quoted(cls)+")");
    // opened with the saved values: those that differ from the .ui
    writePanState(pan, var, pan->uiDefaults);
    lastKey.clear();
    connectObjects();
}

void nRecorder::panClosed(nGenericPan *pan) {
    if (!recording || !panVar.contains(pan) || suppress>0) return;
    addLine(panVar[pan]+".close()");
    panVar.remove(pan);
    known.remove(pan);
}

// ------------------------------------------------------------ user input

bool nRecorder::eventFilter(QObject *obj, QEvent *ev) {
    switch (ev->type()) {
        case QEvent::MouseButtonPress:
        case QEvent::MouseButtonDblClick:
        case QEvent::MouseButtonRelease:
        case QEvent::KeyPress:
        case QEvent::Wheel:
        case QEvent::Shortcut:
        case QEvent::TouchBegin: {
            const quint64 stamp=ev->isInputEvent() ? static_cast<QInputEvent*>(ev)->timestamp() : 0;
            // the same event propagated to a parent (not a new event at the same address, e.g. QTest)
            if (ev==lastEvent && ev->type()==lastType && stamp==lastStamp && lastInput && obj!=lastInput &&
                isAncestorOrSelf(obj, lastInput)) break;
            lastEvent=ev;
            lastType=ev->type();
            lastStamp=stamp;
            if (ev->type()==QEvent::MouseButtonRelease) {
                // only the menus: they trigger the action at the release (the buttons have their press)
                if (QMenu *menu=qobject_cast<QMenu*>(obj)) {
                    lastInput=menu;
                    focusOut=nullptr;
                    if (QAction *act=menu->actionAt(static_cast<QMouseEvent*>(ev)->position().toPoint())) prepareAction(act);
                }
                break;
            }
            if (ev->type()==QEvent::KeyPress) {
                if (QMenu *menu=qobject_cast<QMenu*>(obj)) { // Return on the highlighted item
                    lastInput=menu;
                    focusOut=nullptr;
                    if (menu->activeAction()) prepareAction(menu->activeAction());
                    break;
                }
            }
            lastInput=obj;
            focusOut=nullptr;
            prepare(obj);
            break;
        }
        case QEvent::FocusOut:
            // a spin box (keyboardTracking off) or a line edit commits its text when it loses the focus
            focusOut=obj;
            break;
        default:
            break;
    }
    return false;
}

// before the event is delivered: connect the widget the user acts on (after the slots of the pan: a command is
// written when its slot has finished)
void nRecorder::prepare(QObject *obj) {
    if (QAction *act=qobject_cast<QAction*>(obj)) { // a shortcut
        prepareAction(act);
        return;
    }
    QWidget *wdg=qobject_cast<QWidget*>(obj);
    if (!wdg) return;
    if (wdg->window()==neu) connectObjects(); // (the objects of the pans are moved in the view)
    nGenericPan *pan=panOf(wdg);
    if (!pan || pan->nparent!=neu) return;
    for (QObject *o=wdg; o && o!=pan; o=o->parent()) {
        const Kind k=kindOf(o);
        if (k==None) continue;
        if (k==Button) {
            QToolButton *tb=qobject_cast<QToolButton*>(o);
            if (tb && tb->defaultAction()) {
                prepareAction(tb->defaultAction());
            } else if (named(o) && !(tb && tb->menu())) {
                connectButton(o);
            }
            return;
        }
        if (k==Radio) {
            if (groupOf(o)) connectValue(o);
            return;
        }
        if (!named(o)) continue; // e.g. the line edit of a spin box: the spin box
        connectValue(o);
        return;
    }
}

void nRecorder::prepareAction(QAction *act) {
    if (!act) return;
    nGenericPan *pan=panOf(act);
    if (pan && pan->nparent==neu && recording && suppress==0 && panVar.contains(pan)) syncPan(pan);
    commandPos[act]=lines.size();
    if (connected.contains(act)) return;
    if (panOf(act) && panOf(act)->nparent==neu) {
        track(act, connect(act, &QAction::triggered, this, [this, act]() { actionTriggered(act); }));
    }
}

void nRecorder::connectValue(QObject *o) {
    if (connected.contains(o)) return;
    auto changed=[this, o]() { valueChanged(o); };
    switch (kindOf(o)) {
        case Combo: track(o, connect(static_cast<QComboBox*>(o), &QComboBox::currentIndexChanged, this, changed)); break;
        case DSpin: track(o, connect(static_cast<QDoubleSpinBox*>(o), &QDoubleSpinBox::valueChanged, this, changed)); break;
        case Spin: track(o, connect(static_cast<QSpinBox*>(o), &QSpinBox::valueChanged, this, changed)); break;
        case Plain: track(o, connect(static_cast<QPlainTextEdit*>(o), &QPlainTextEdit::textChanged, this, changed)); break;
        case Text: track(o, connect(static_cast<QTextEdit*>(o), &QTextEdit::textChanged, this, changed)); break;
        case Line: track(o, connect(static_cast<QLineEdit*>(o), &QLineEdit::textChanged, this, changed)); break;
        case Check: track(o, connect(static_cast<QCheckBox*>(o), &QCheckBox::toggled, this, changed)); break;
        case Radio: track(o, connect(static_cast<QRadioButton*>(o), &QRadioButton::toggled, this, [this, o](bool on) { if (on) valueChanged(o); })); break;
        case Tab: track(o, connect(static_cast<QTabWidget*>(o), &QTabWidget::currentChanged, this, changed)); break;
        default: break;
    }
}

void nRecorder::connectButton(QObject *o) {
    if (connected.contains(o)) return;
    QAbstractButton *b=static_cast<QAbstractButton*>(o);
    // released comes after the press (and the commits of the focus out) and before clicked: the command goes there,
    // before what its slot writes
    // track(o, connect(b, &QAbstractButton::released, this, [this, o]() { commandPos[o]=lines.size(); }));
    track(o, connect(b, &QAbstractButton::released, this, [this, o]() {
        nGenericPan *pan=panOf(o);
        if (pan && recording && suppress==0 && lastInput && isAncestorOrSelf(o, lastInput)) syncPan(pan);
        commandPos[o]=lines.size();
    }));
    track(o, connect(b, &QAbstractButton::clicked, this, [this, o]() { buttonClicked(o); }));
}

void nRecorder::connectObjects() {
    if (!neu) return;
    for (auto &pan : neu->getPanList()) {
        for (QObject *child : pan->children()) {
            if (connected.contains(child)) continue;
            auto changed=[this, child]() { objectChanged(child); };
            if (nLine *o=qobject_cast<nLine*>(child)) track(child, connect(o, &nLine::sceneChanged, this, changed));
            else if (nPoint *o=qobject_cast<nPoint*>(child)) track(child, connect(o, &nPoint::sceneChanged, this, changed));
            else if (nObject *o=qobject_cast<nObject*>(child)) track(child, connect(o, &nObject::sceneChanged, this, changed));
        }
    }
}

// the user is acting on this widget (or on one of its children: the line edit of a spin box, the popup of a combo)
bool nRecorder::userIsOn(QObject *o) const {
    if (QTabWidget *tab=qobject_cast<QTabWidget*>(o)) { // a tab, not a click inside a page
        return lastInput && isAncestorOrSelf(tab->tabBar(), lastInput);
    }
    if (qobject_cast<QRadioButton*>(o)) { // (the arrows move the check to another button of the group)
        QGroupBox *group=groupOf(o);
        return lastInput && group && isAncestorOrSelf(group, lastInput);
    }
    if (lastInput && isAncestorOrSelf(o, lastInput)) return true;
    if (focusOut && isAncestorOrSelf(o, focusOut)) return true;
    return false;
}

// the last input was not in a pan (the view, the menus, the list of the images), or there was none: the menu bar
// of macOS gives no events
bool nRecorder::userOutsidePans() const {
    if (!lastInput) return true;
    for (QObject *o=lastInput; o; o=o->parent()) {
        if (qobject_cast<QComboBox*>(o)) return false; // (its popup is an item view)
        if (qobject_cast<QAbstractItemView*>(o)) return true; // e.g. Image_list
    }
    return panOf(lastInput)==nullptr;
}

void nRecorder::valueChanged(QObject *o) {
    if (!recording || suppress>0 || !userIsOn(o)) return;
    nGenericPan *pan=panOf(o);
    if (!pan) return;
    QString name=o->objectName(), value;
    int occ=1;
    switch (kindOf(o)) {
        case Combo: {
            QComboBox *c=static_cast<QComboBox*>(o);
            occ=occurrenceOf<QComboBox>(pan, o);
            value = c->property("neutrinoImage").isValid() ? imageRef(neu, pan->getPhysFromCombo(c)) : QString::number(c->currentIndex());
            break;
        }
        case DSpin:
            occ=occurrenceOf<QDoubleSpinBox>(pan, o);
            value=literal(static_cast<QDoubleSpinBox*>(o)->value());
            break;
        case Spin:
            occ=occurrenceOf<QSpinBox>(pan, o);
            value=literal(static_cast<QSpinBox*>(o)->value());
            break;
        case Plain:
            occ=occurrenceOf<QPlainTextEdit>(pan, o);
            value=quoted(static_cast<QPlainTextEdit*>(o)->toPlainText());
            break;
        case Text:
            occ=occurrenceOf<QTextEdit>(pan, o);
            value=quoted(static_cast<QTextEdit*>(o)->toPlainText());
            break;
        case Line:
            occ=occurrenceOf<QLineEdit>(pan, o);
            value=quoted(static_cast<QLineEdit*>(o)->text());
            break;
        case Check:
            occ=occurrenceOf<QCheckBox>(pan, o);
            value=literal(static_cast<QCheckBox*>(o)->isChecked());
            break;
        case Radio: {
            QGroupBox *group=groupOf(o);
            if (!group) return;
            name=group->objectName();
            occ=occurrenceOf<QGroupBox>(pan, group);
            value=quoted(o->objectName());
            break;
        }
        case Tab:
            occ=occurrenceOf<QTabWidget>(pan, o);
            value=QString::number(static_cast<QTabWidget*>(o)->currentIndex());
            break;
        default:
            return;
    }
    addSet(pan, name, occ, value);
}

void nRecorder::buttonClicked(QObject *o) {
    if (!recording || suppress>0 || !(lastInput && isAncestorOrSelf(o, lastInput))) return;
    nGenericPan *pan=panOf(o);
    if (!pan) return;
    const int occ = qobject_cast<QPushButton*>(o) ? occurrenceOf<QPushButton>(pan, o) : occurrenceOf<QToolButton>(pan, o);
    // const QString line=panVarFor(pan)+".button("+quoted(o->objectName())+occArg(occ)+")";
    // insertLine(commandPos.value(o, lines.size()), line);
    int pos=commandPos.value(o, lines.size());
    const QString line=panVarFor(pan, &pos)+".button("+quoted(o->objectName())+occArg(occ)+")";
    insertLine(pos, line);
    commandPos.remove(o);
    if (known.contains(pan)) known[pan]=panState(pan); // (what the command did is done by the replay too)
}

void nRecorder::actionTriggered(QAction *act) {
    if (!recording || suppress>0) return;
    nGenericPan *pan=panOf(act);
    QString line;
    int pos=commandPos.value(act, lines.size());
    if (pan) {
        bool user = lastInput==act;
        if (QMenu *menu=qobject_cast<QMenu*>(lastInput.data())) user = user || menu->actions().contains(act);
        if (QToolButton *tb=qobject_cast<QToolButton*>(lastInput.data())) user = user || tb->defaultAction()==act;
        if (!user) return;
        if (named(act)) {
            // line=panVarFor(pan)+".button("+quoted(act->objectName())+occArg(occurrenceOf<QAction>(pan, act))+")";
            line=panVarFor(pan, &pos)+".button("+quoted(act->objectName())+occArg(occurrenceOf<QAction>(pan, act))+")";
        } else {
            line="# "+pan->panName()+": \""+QString(act->text()).remove('&')+"\" (not scriptable)";
        }
    } else {
        if (!userOutsidePans() || !windowActions.contains(act->objectName())) return;
        line="w.action("+quoted(act->objectName())+")";
    }
    // insertLine(commandPos.value(act, lines.size()), line);
    insertLine(pos, line);
    commandPos.remove(act);
    if (pan && known.contains(pan)) known[pan]=panState(pan);
}

void nRecorder::objectChanged(QObject *obj) {
    if (!recording || suppress>0) return;
    // moved by the user in the view of the window (or with the keys there)
    QWidget *in=qobject_cast<QWidget*>(lastInput.data());
    if (!in || in->window()!=neu) return;
    nGenericPan *pan=qobject_cast<nGenericPan*>(obj->parent());
    if (!pan || pan->nparent!=neu) return;
    QString name;
    int occ=1;
    if (nLine *o=qobject_cast<nLine*>(obj)) { name=o->toolTip(); occ=objectOccurrence(pan, o); }
    else if (nPoint *o=qobject_cast<nPoint*>(obj)) { name=o->toolTip(); occ=objectOccurrence(pan, o); }
    else if (nRect *o=qobject_cast<nRect*>(obj)) { name=o->toolTip(); occ=objectOccurrence(pan, o); }
    else if (nEllipse *o=qobject_cast<nEllipse*>(obj)) { name=o->toolTip(); occ=objectOccurrence(pan, o); }
    if (name.isEmpty()) return;
    addSet(pan, name, occ, literal(pan->get(name, occ)));
}

void nRecorder::bufferChanged(nPhysD *phys) {
    // (not inside an action of the window, e.g. opening a pan)
    if (!recording || suppress>0 || userScope>0 || !phys || !userOutsidePans()) return;
    const QString line=imageRef(neu, phys)+".show()";
    if (!lines.isEmpty() && lines.last()==line) return;
    addLine(line, "show");
}

// ------------------------------------------------------------ script of an image

namespace {

// a python name from the name of an image or of a pan, not in used
QString pythonName(const QString &name, QSet<QString> &used, const QString &prefix) {
    QString base;
    for (QChar c : name.toLower()) base += (c.isLetterOrNumber() && c.unicode()<128) ? c : QChar('_');
    while (base.contains("__")) base.replace("__","_");
    while (base.startsWith("_")) base.remove(0,1);
    while (base.endsWith("_")) base.chop(1);
    if (base.isEmpty() || base.at(0).isDigit()) base=prefix+base;
    QString var=base;
    for (int i=2; used.contains(var); i++) var=base+"_"+QString::number(i);
    used.insert(var);
    return var;
}

const QRegularExpression imageInSetup("image\\(\"([^\"]*)\", \"((?:[^\"\\\\]|\\\\.)*)\"\\)");

bool madeByPan(nPhysD *p) {
    return p->prop.have("phys_pan_class") && p->prop.have("phys_pan_run");
}

std::string propStr(nPhysD *p, const std::string &key) {
    return p->prop.have(key) ? p->prop[key].get_str() : std::string();
}

}

QString nRecorder::historyScript(neutrino *neu, nPhysD *target) {
    if (!neu || !target || !neu->nPhysExists(target)) return QString();

    // the images needed, each after those it needs (the images of the image combos of the pan that made it)
    QList<nPhysD*> order;
    QSet<nPhysD*> seen;
    QStringList missing;
    std::function<void(nPhysD*)> visit=[&](nPhysD *p) {
        if (seen.contains(p)) return;
        seen.insert(p);
        if (madeByPan(p)) {
            auto it=imageInSetup.globalMatch(QString::fromStdString(propStr(p, "phys_pan_state")));
            while (it.hasNext()) {
                auto m=it.next();
                nPhysD *dep=neu->getBufferById(m.captured(1));
                if (dep && dep!=p) {
                    visit(dep);
                } else if (!dep && !missing.contains(m.captured(2))) {
                    missing << m.captured(2);
                }
            }
        }
        order << p;
    };
    visit(target);

    QStringList out;
    out << "# made by Neutrino from the history of "+quoted(QString::fromStdString(target->getShortName()))+", "+
           QDateTime::currentDateTime().toString(Qt::ISODate)
        << "import neutrino"
        << ""
        << "neutrino.app()"
        << "w = neutrino.Window()"
        << "# the pans open with the values of their .ui: the script sets those that differ"
        << "w.setProperty(\"panWithoutSavedValues\", True)";
    for (auto &name : missing) out << "# the image "+quoted(name)+" is not in the window any more: it is left out";

    QSet<QString> used={"w","neutrino","app"};
    QHash<QString,QString> varOf; // id -> python name
    auto varFor=[&](nPhysD *p) {
        const QString id=QString::fromStdString(p->getId());
        if (!varOf.contains(id)) varOf[id]=pythonName(QString::fromStdString(p->getShortName()), used, "image_");
        return varOf[id];
    };

    // files and images not made by a pan
    // run -> its images (the runs in the order they ran). The same run with another setup is another block: the
    // images that the pan made by itself after the command, when a value changed (the command is the last one)
    QMap<std::pair<qint64,QString>, QList<nPhysD*>> runs;
    bool first=true;
    // the New images defaults with which each file was opened, written before its fileOpen (the property of the
    // window replaces the preferences of the computer that runs the script)
    QString defaults;
    bool defaultsWritten=false;
    for (auto &p : order) {
        if (madeByPan(p)) {
            runs[{QString::fromStdString(propStr(p, "phys_pan_run")).toLongLong(), QString::fromStdString(propStr(p, "phys_pan_state"))}] << p;
            continue;
        }
        if (first) out << "";
        first=false;
        const QString from=QString::fromStdString(p->getFromName());
        if (p->getType()==PHYS_FILE && QFileInfo(from).isFile()) {
            QList<nPhysD*> same; // (a file can have several images: the k-th)
            for (auto &img : neu->getBufferList()) {
                if (img->getType()==PHYS_FILE && img->getFromName()==p->getFromName()) same << img;
            }
            const QString used=QString::fromStdString(propStr(p, "phys_open_defaults"));
            if (!defaultsWritten || used!=defaults) {
                out << (used.isEmpty() ? "# opened without the New images defaults of the preferences"
                                       : "# opened with these New images defaults (preferences)")
                    << "w.setProperty(\"newImageDefaults\", "+quoted(used)+")";
                defaults=used;
                defaultsWritten=true;
            }
            out << varFor(p)+" = w.fileOpen("+quoted(QFileInfo(from).absoluteFilePath())+")["+QString::number(std::max<int>(0, same.indexOf(p)))+"]";
        } else {
            out << "# "+quoted(QString::fromStdString(p->getShortName()))+": "+QString::fromStdString(p->getName())+
                   " (not from a file nor from a pan: not reproduced)"
                << varFor(p)+" = None";
        }
    }

    // the runs of the pans: open the pan (or take it again), set its values, run the command, take its images
    QHash<QString,QString> panVarOf;          // pan id -> python name
    QHash<QString,QStringList> panLines;      // pan id -> its setup at its last run in the script
    for (auto it=runs.begin(); it!=runs.end(); it++) {
        nPhysD *head=it.value().first();
        const QString panId=QString::fromStdString(propStr(head, "phys_pan_id"));
        const QString cls=QString::fromStdString(propStr(head, "phys_pan_class"));
        const QString command=QString::fromStdString(propStr(head, "phys_pan_command"));
        QStringList setup=QString::fromStdString(propStr(head, "phys_pan_state")).split("\n", Qt::SkipEmptyParts);
        for (auto &line : setup) { // the images by their names in the script
            QString done;
            int pos=0;
            auto m=imageInSetup.globalMatch(line);
            while (m.hasNext()) {
                auto match=m.next();
                done+=line.mid(pos, match.capturedStart()-pos);
                done+=varOf.value(match.captured(1), "None");
                pos=match.capturedEnd();
            }
            line=done+line.mid(pos);
        }
        out << "";
        QStringList write;
        QString var;
        if (!panVarOf.contains(panId)) {
            var=pythonName(QString::fromStdString(propStr(head, "phys_pan")), used, "pan_");
            panVarOf[panId]=var;
            if (!nPanPlug::find(cls)) out << "# "+cls+": not a plugin, it may not open from python";
            out << var+" = w.openPan("+quoted(cls)+")";
            write=setup;
        } else { // the same pan again: what changed
            var=panVarOf[panId];
            for (auto &line : setup) {
                if (!panLines[panId].contains(line)) write << line;
            }
        }
        panLines[panId]=setup;
        for (auto &line : write) out << var+"."+line;
        if (!command.isEmpty()) {
            out << var+".button("+quoted(command)+")";
        } else {
            out << "# (no command: the pan makes it when its values change)";
        }
        for (auto &p : it.value()) {
            out << varFor(p)+" = w.image("+quoted(QString::fromStdString(p->getShortName()))+")";
        }
    }
    out << ""
        << varFor(target)+".show()"
        << ""
        << "# neutrino.exec()  # keeps the window open";
    return out.join("\n")+"\n";
}

// ------------------------------------------------------------ window

nRecorderWin::nRecorderWin(neutrino *parent) : QWidget(parent, Qt::Window), neu(parent) {
    setupUi(this);
    uiReady=true;
    setAttribute(Qt::WA_DeleteOnClose);
    setWindowTitle(parent->property("winId").toString()+": "+windowTitle());
    // the font of the panels (nPreferences::changePanFont); the script in the fixed font of the same size (changeEvent)
    nSettings settings;
    settings.beginGroup("nPreferences");
    QFont panFont;
    if (settings.contains("panFont") && panFont.fromString(settings.value("panFont").toString())) setFont(panFont);
    settings.endGroup();
    // text->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
    QFont fixed=QFontDatabase::systemFont(QFontDatabase::FixedFont);
    fixed.setPointSizeF(font().pointSizeF());
    text->setFont(fixed);

    nRecorder *rec=parent->recorder;
    connect(recordButton, &QPushButton::clicked, rec, [rec]() { rec->isRecording() ? rec->stop() : rec->start(); });
    connect(copyButton, &QPushButton::clicked, this, [this]() { QApplication::clipboard()->setText(text->toPlainText()); });
    connect(saveButton, &QPushButton::clicked, this, [this]() {
        QString fname=QFileDialog::getSaveFileName(this, tr("Save the script"), neu->property("NeuSave-fileRecorder").toString(), tr("Python (*.py)"));
        if (fname.isEmpty()) return;
        QSaveFile file(fname);
        if (file.open(QIODevice::WriteOnly | QIODevice::Text)) {
            file.write(text->toPlainText().toUtf8());
            if (file.commit()) neu->setProperty("NeuSave-fileRecorder", fname);
        }
    });
    connect(rec, &nRecorder::scriptChanged, this, &nRecorderWin::update);
    connect(rec, &nRecorder::recordingChanged, this, &nRecorderWin::update);
    update();
}

void nRecorderWin::changeEvent(QEvent *e) {
    if (uiReady && e->type()==QEvent::FontChange) {
        QFont fixed=QFontDatabase::systemFont(QFontDatabase::FixedFont);
        fixed.setPointSizeF(font().pointSizeF());
        text->setFont(fixed);
    }
    QWidget::changeEvent(e);
}

void nRecorderWin::update() {
    nRecorder *rec=neu ? neu->recorder : nullptr;
    if (!rec) return;
    recordButton->setText(rec->isRecording() ? tr("Stop") : tr("Record"));
    const QString script=rec->script();
    if (text->toPlainText()!=script) {
        text->setPlainText(script);
        text->moveCursor(QTextCursor::End);
    }
}
