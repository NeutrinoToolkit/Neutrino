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
// the progress of the threads of the pans: Stop ends parallel loops, errors are shown; saving files (extensions, pictures of other images)
#include <QApplication>
#include <QTimer>
#include <QMessageBox>
#include <QToolButton>
#include <QImage>
#include <QFile>
#include <thread>
#include <vector>
#include "neutrino.h"
#include "nGenericPan.h"
#include "nTest.h"
using namespace nTest;


static void throwing(void *, phys_progress &iter) { iter=0; for (int i=0;i<3;i++) phys_progress_step(iter); throw std::runtime_error("boom 42"); }
static std::atomic<bool> loopExited{false};
static std::atomic<int> loopSteps{0};
// many omp threads stepping as fast as possible, like the Abel loops: Stop must not be undone
static void spinning(void *, phys_progress &iter) {
    iter=0;
#pragma omp parallel
    {
        while (phys_progress_step(iter)) { loopSteps++; }
    }
    loopExited=true;
}

int main(int argc, char **argv) {
    setup();
    QApplication app(argc, argv);

    // 1. raw race test of phys_progress_step: stop while 8 threads step, -1 must stay
    for (int rep=0; rep<200; rep++) {
        phys_progress p(0);
        std::vector<std::thread> ts;
        for (int t=0;t<8;t++) ts.emplace_back([&p](){ for (int k=0;k<20000;k++) if (!phys_progress_step(p)) break; });
        std::this_thread::sleep_for(std::chrono::microseconds(rep*5));
        p=-1;
        for (auto &t: ts) t.join();
        if (p.load()!=-1) { check(false, QString("race %1: stop undone (%2)").arg(rep).arg(p.load())); break; }
        if (rep==199) check(true, "stop never undone in 200 races");
    }

    neutrino *w=new neutrino();
    nPhysD *a=new nPhysD(30,20,1.0,"a"); for (size_t i=0;i<a->getSurf();i++) a->set(i,i);
    nPhysD *b=new nPhysD(7,5,1.0,"b");  for (size_t i=0;i<b->getSurf();i++) b->set(i,i);
    a->TscanBrightness(); b->TscanBrightness();
    w->addShowPhys(a);
    w->addShowPhys(b); // b current
    QString d=QDir::currentPath();

    // 2. save
    check(!w->fileSave(a, d+"/x.xyz") && !QFile::exists(d+"/x.xyz"), "unknown .xyz: false, no file");
    check(w->fileSave(a, d+"/a.png"), "png of a non-current image: true");
    QImage ia(d+"/a.png"); check(ia.width()==30 && ia.height()==20, "png of a has a's size (not the shown b) "+QString::number(ia.width())+"x"+QString::number(ia.height()));
    check(w->fileSave(b, d+"/b.PNG"), "png (upper case) of the current image: true");
    QImage ib(d+"/b.PNG"); check(ib.width()==7 && ib.height()==5, "png of b has b's size");
    check(!w->fileSave(a, d+"/nodir/a.png"), "png in a missing folder: false");
    check(w->fileSave(a, d+"/a.TIF") && QFile::exists(d+"/a.TIF"), "upper-case .TIF is written as tiff");
    check(w->fileSave(a, d+"/a.fits") && QFile::exists(d+"/a.fits"), "fits still saved");

    // 3. thread error is shown
    nGenericPan *pan=new nGenericPan(w);
    QString shown;
    QTimer::singleShot(0, [&]() {}); // nothing
    QTimer closer; closer.setInterval(50);
    QObject::connect(&closer, &QTimer::timeout, [&]() {
        for (QWidget *tw : QApplication::topLevelWidgets()) {
            if (auto *mb=qobject_cast<QMessageBox*>(tw)) { if (mb->isVisible()) { shown=mb->text(); mb->accept(); } }
        }
    });
    closer.start();
    pan->runThread(nullptr, throwing, "Throwing", 10);
    check(shown.contains("boom 42"), "error message shown: "+shown);
    check(pan->nThread.failed && pan->nThread.n_iter==-1, "failed flag set, n_iter -1");

    // 4. stop
    shown.clear();
    QTimer::singleShot(300, [&]() {
        for (auto *b : pan->findChildren<QToolButton*>()) if (b->text()=="Stop") b->click();
    });
    QElapsedTimer t; t.start();
    pan->runThread(nullptr, spinning, "Spinning", 1000000000);
    qint64 ms=t.elapsed();
    check(loopExited && ms<5000, "Stop ends the parallel loop ("+QString::number(ms)+" ms, "+QString::number(loopSteps.load())+" steps)");
    check(pan->nThread.n_iter==-1 && !pan->nThread.failed && shown.isEmpty(), "after Stop: n_iter -1, no error, no message");

    // 5. a normal run resets the error
    pan->runThread(nullptr, [](void*, phys_progress &it){ it=0; phys_progress_step(it); }, "Ok", 10);
    check(!pan->nThread.failed && pan->nThread.n_iter==1, "normal run: no error, n_iter 1");

    done();
}
