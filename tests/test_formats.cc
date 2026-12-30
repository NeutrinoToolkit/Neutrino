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
// round trips of the image formats (values, origin, scale, units), foreign text files, Shimadzu .dat, the picture warning
#include <QApplication>
#include <QTimer>
#include <QMessageBox>
#include <QAbstractButton>
#include <QFile>
#include <cmath>
#include <fstream>
#include "neutrino.h"
#include "nPhysFormats.h"
#include "nTest.h"
using namespace nTest;


static std::vector<physD> openAll(neutrino *w, QString f) {
    (void)w;
    try { return physFormat::phys_open(QFile::encodeName(f).toStdString()); }
    catch (std::exception &e) { fprintf(stderr, "     exception %s\n", e.what()); return {}; }
}

int main(int argc, char **argv) {
    setup();
    QApplication app(argc, argv);
    neutrino *w=new neutrino();
    const QString d=QDir::currentPath();

    nPhysD *a=new nPhysD(7,4,0.0,"a");
    for (size_t i=0;i<a->getSurf();i++) a->set(i, 123456789.123456789 + i*1e-7 - (i%3)*1e5);
    a->set(5, -3.25e-12);
    a->set_origin(-12.5, 3.75);
    a->set_scale(0.123456789012, 2.5e-3);
    a->prop["unitsX"]="µm"; a->prop["unitsY"]="ps"; a->prop["unitsCB"]="rad";
    a->TscanBrightness();
    w->addShowPhys(a);

    struct F { QString ext; double tol; bool units; };
    std::vector<F> formats={F{"txt",0,true}, F{"dat",0,true}, F{"tif",0,true}, F{"TIFF",0,true}, F{"fits",1e-7,false}, F{"neu",0,true}};
#ifdef HAVE_LIBHDF5
    formats.insert(formats.end(), {F{"h5",0,false}, F{"hdf5",0,false}});
#endif
    for (F f : formats) {
        QString fn=d+"/rt."+f.ext;
        QFile::remove(fn);
        bool saved=w->fileSave(a, fn);
        check(saved && QFile::exists(fn), "."+f.ext+" saved");
        std::vector<physD> back;
        back=openAll(w, fn); // .h5: the core reads the files written by neutrino
        if (back.size()!=1) { check(false, "."+f.ext+" read back: "+QString::number(back.size())+" images"); continue; }
        physD &b=back[0];
        double maxrel=0;
        bool same=b.getW()==a->getW() && b.getH()==a->getH();
        if (same) for (size_t i=0;i<a->getSurf();i++) maxrel=std::max(maxrel, std::abs(b.point(i)-a->point(i))/std::max(1e-300,std::abs(a->point(i))));
        check(same && maxrel<=f.tol, "."+f.ext+" values (max rel. error "+QString::number(maxrel)+")");
        check(std::abs(b.get_origin().x()+12.5)<1e-12 && std::abs(b.get_origin().y()-3.75)<1e-12, "."+f.ext+" origin "+QString::number(b.get_origin().x())+","+QString::number(b.get_origin().y()));
        check(std::abs(b.get_scale().x()-0.123456789012)<1e-12 && std::abs(b.get_scale().y()-2.5e-3)<1e-15, "."+f.ext+" scale "+QString::number(b.get_scale().x(),'g',15)+","+QString::number(b.get_scale().y(),'g',15));
        if (f.units) check(b.prop["unitsX"].get_str()=="µm" && b.prop["unitsCB"].get_str()=="rad", "."+f.ext+" units");
    }

    // old/foreign text files: comments anywhere, CRLF, a single column of one-digit values
    { std::ofstream o((d+"/old.txt").toStdString()); o << "# a comment\r\n1 2 3\r\n# another\r\n4 5 6\r\n\r\n7 8 9\r\n"; }
    auto t=openAll(w, d+"/old.txt");
    check(t.size()==1 && t[0].getW()==3 && t[0].getH()==3 && t[0].point(0,0)==1 && t[0].point(2,2)==9 && t[0].point(0,1)==4, "foreign txt with comments and CRLF: 3x3, right values");
    { std::ofstream o((d+"/col.txt").toStdString()); o << "5\n6\n7\n"; }
    t=openAll(w, d+"/col.txt");
    check(t.size()==1 && t[0].getW()==1 && t[0].getH()==3 && t[0].point(0,2)==7, "single column of one-digit values: 1x3");
    // numpy-style reading of our txt: comments skipped, rows of 7 numbers
    { std::ifstream i((d+"/rt.txt").toStdString()); std::string l; int data=0, cols=0; while (getline(i,l)) { if (l.empty()||l[0]=='#') continue; data++; std::stringstream s(l); double v; cols=0; while (s>>v) cols++; }
      check(data==4 && cols==7, "txt body: 4 rows of 7 numbers after the # header"); }
    // Shimadzu: a big .dat still goes to the Shimadzu reader
    { std::ofstream o((d+"/big.dat").toStdString(), std::ios::binary); std::vector<char> z(2*400*250*256, 0); o.write(z.data(), z.size()); }
    t=openAll(w, d+"/big.dat");
    check(t.size()==256, "Shimadzu-size .dat: 256 frames");

    // the picture warning: Cancel saves nothing, Save saves
    auto answer=[&](QMessageBox::StandardButton which, QString *text) {
        QTimer::singleShot(100, [=]() {
            for (QWidget *tw : QApplication::topLevelWidgets())
                if (auto *mb=qobject_cast<QMessageBox*>(tw)) if (mb->isVisible()) { *text=mb->text(); mb->button(which)->click(); }
        });
    };
    QString txt;
    QFile::remove(d+"/pic.png");
    answer(QMessageBox::Cancel, &txt);
    w->fileSave(d+"/pic.png");
    check(!txt.isEmpty() && !QFile::exists(d+"/pic.png"), "png: warning shown, Cancel saves nothing");
    txt.clear();
    answer(QMessageBox::Save, &txt);
    w->fileSave(d+"/pic.png");
    check(!txt.isEmpty() && QFile::exists(d+"/pic.png"), "png: Save writes it");
    txt.clear();
    QTimer::singleShot(100, [&]() { for (QWidget *tw : QApplication::topLevelWidgets()) if (auto *mb=qobject_cast<QMessageBox*>(tw)) if (mb->isVisible()) { txt=mb->text(); mb->reject(); } });
    QFile::remove(d+"/nopopup.fits");
    w->fileSave(d+"/nopopup.fits");
    QCoreApplication::processEvents(); QThread::msleep(200); QCoreApplication::processEvents();
    check(txt.isEmpty() && QFile::exists(d+"/nopopup.fits"), "fits: no warning");
    check(!w->fileSave(a, d+"/x.xyz"), "unknown format still refused");

    done();
}
