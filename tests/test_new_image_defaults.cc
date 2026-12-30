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
// the New images defaults (flip, crop, subtract, ...) applied when a file is opened, and their python script
#include <QApplication>
#include <QFile>
#include "neutrino.h"
#include "nRecorder.h"
#include "nTest.h"
using namespace nTest;


int main(int argc, char **argv) {
    setup();
    QApplication app(argc, argv);
    neutrino *w=new neutrino();
    const QString d=QDir::currentPath();
    nPhysD *src=new nPhysD(6,4,0.0,"src");
    for (size_t i=0;i<src->getSurf();i++) src->set(i, i);
    w->addShowPhys(src);
    check(w->fileSave(src, d+"/raw.txt"), "raw saved");

    w->setProperty("newImageDefaults", "flip_x=1\ncrop=4 3 1 0\nsubtract=2\nmultiply=10\norigin=1.5 -2\ndisplay_range=0 5");
    auto imgs=w->fileOpen(d+"/raw.txt");
    check(imgs.size()==1, "opened");
    nPhysD *p=imgs.value(0);
    if (!p) done();
    // raw row0: 0 1 2 3 4 5 ; flip_x -> 5 4 3 2 1 0 ; crop w4 h3 dx1 -> 4 3 2 1 ; (v-2)*10 -> 20 10 0 -10
    check(p->getW()==4 && p->getH()==3, "cropped 4x3: "+QString::number(p->getW())+"x"+QString::number(p->getH()));
    check(p->point(0,0)==20 && p->point(3,0)==-10, "values flipped, subtracted, multiplied: "+QString::number(p->point(0,0))+" "+QString::number(p->point(3,0)));
    check(p->get_origin().x()==1.5 && p->get_origin().y()==-2, "origin");
    QString name=QString::fromStdString(p->getName());
    check(name.startsWith("open_defaults(raw.txt") && name.contains("flip_x=1") && name.contains("crop=4 3 1 0") && !name.contains("display_range"), "history name: "+name);
    check(QString::fromStdString(p->getShortName())=="raw.txt", "short name kept");
    check(p->getType()==PHYS_FILE && QString::fromStdString(p->getFromName()).endsWith("raw.txt"), "still a file image, from raw.txt");
    check(w->statusbar->currentMessage().contains("New images defaults applied"), "status bar: "+w->statusbar->currentMessage());
    QString script=nRecorder::historyScript(w, p);
    check(script.contains("w.setProperty(\"newImageDefaults\", \"flip_x=1\\ncrop=4 3 1 0\\nsubtract=2\\nmultiply=10\\norigin=1.5 -2\\ndisplay_range=0 5\")"), "Copy as Python writes the defaults");
    int sp=script.indexOf("newImageDefaults"), fo=script.indexOf("w.fileOpen");
    check(sp>=0 && fo>sp, "before the fileOpen");

    // empty property: nothing applied, script says so
    w->setProperty("newImageDefaults", "");
    auto plain=w->fileOpen(d+"/raw.txt");
    nPhysD *q=plain.value(0);
    check(q && q->getW()==6 && q->getH()==4 && q->point(0,0)==0, "empty property: image as in the file");
    QString s2=q ? nRecorder::historyScript(w, q) : QString();
    check(s2.contains("w.setProperty(\"newImageDefaults\", \"\")"), "script of a plain image: defaults off explicitly");
    check(q && !QString::fromStdString(q->getName()).startsWith("open_defaults"), "plain image: no open_defaults history");

    // rotate replaces the image
    w->setProperty("newImageDefaults", "fast_rotate=90");
    auto r=w->fileOpen(d+"/raw.txt");
    check(r.size()==1 && r[0]->getW()==6 && QString::fromStdString(r[0]->getName()).contains("fast_rotate=90"), "fast_rotate step");
    fprintf(stderr,"%s\n", script.toUtf8().constData());
    done();
}
