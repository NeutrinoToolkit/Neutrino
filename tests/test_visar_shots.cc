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
// Visar: the patterns of the shots (VisarShots.h). The refresh button makes them from the files of the images (the
// number of the run in the directories or in the name), the runs are found level by level in the directories
#include <QCoreApplication>
#include "VisarShots.h"
#include "nTest.h"
using namespace nTest;

int main(int argc, char **argv) {
    setup();
    QCoreApplication app(argc, argv);
    // a tree like the one of an experiment: groups of runs, a directory per run and per diagnostic, a file per image
    // (reference, shots), other cameras and files that the patterns must not take
    const QString root=folder("tree")+"/online-processing";
    struct Run { QString group; int run; QStringList ids; };
    const QList<Run> runs={
        {"run_0001_0050", 13, {"111_reference"}},
        {"run_0001_0050", 14, {"121_reference", "161_shot"}},
        {"run_0051_0100", 72, {"221_reference", "261_shot"}},
        {"run_0051_0100", 74, {"341_shot", "361_shot", "381_shot", "391_shot"}},
        {"run_0051_0100", 75, {"421_reference", "461_shot", "481_shot"}},
        {"run_0051_0100", 90, {"901_reference"}},
    };
    for (auto &r : runs) {
        const QString dir=root+"/"+r.group+QString("/run_%1/VISAR/").arg(r.run, 4, 10, QChar('0'));
        for (auto &id : r.ids) {
            write(dir+"VISAR_1w_DEWARPED_2829000"+id+".tiff");
            write(dir+"VISAR_2w_DEWARPED_2829000"+id+".tiff");
            write(dir+"VISAR_1w_RAW_2829000"+id+".tiff");
            write(dir+"VISAR_1w_2829000"+id+".png");
        }
        if (r.run!=13 && r.run!=90) write(dir+QString("VISAR_p013356_r%1.h5").arg(r.run, 4, 10, QChar('0')));
        write(dir+".VISAR_p013356.h5.lock");
        write(QString(dir).replace("/VISAR/", "/VAREX/")+"VAREX_tid_2829000000_shot.tiff");
    }
    const QString r72=root+"/run_0051_0100/run_0072/VISAR/";

    auto g=VisarShots::makeGlobs(r72+"VISAR_1w_DEWARPED_2829000221_reference.tiff", r72+"VISAR_1w_DEWARPED_2829000261_shot.tiff");
    info("base "+g[0].base+", patterns "+g[0].pattern+" "+g[1].pattern);
    check(g[0].base==root && g[0].pattern=="^run_\\d+_\\d+/run_(\\d+)/VISAR/VISAR_1w_DEWARPED_\\d+_reference\\.tiff$", "reference pattern: the run in the directories");
    check(g[1].base==root && g[1].pattern=="^run_\\d+_\\d+/run_(\\d+)/VISAR/VISAR_1w_DEWARPED_\\d+_shot\\.tiff$", "shot pattern");
    auto refs=VisarShots::find(g[0].base, g[0].pattern), shots=VisarShots::find(g[1].base, g[1].pattern);
    check(refs.keys()==QList<qlonglong>({13, 14, 72, 75, 90}), "the runs with a reference, in both groups of runs");
    check(shots.keys()==QList<qlonglong>({14, 72, 74, 75}), "the runs with shots");
    check(shots[74].size()==4 && shots[75].size()==2 && shots[75][0].endsWith("461_shot.tiff"), "all the shots of a run, in order");
    check(refs[72].size()==1 && refs[72][0]==r72+"VISAR_1w_DEWARPED_2829000221_reference.tiff", "only the camera of the pattern (not 2w nor RAW)");
    // one file for the reference and the shot (HDF5), the image after the pattern
    auto h=VisarShots::makeGlobs(r72+"VISAR_p013356_r0072.h5", r72+"VISAR_p013356_r0072.h5", "/VISAR_1w/image[0]", "/VISAR_1w/image[1]");
    check(h[0].base==root && h[0].pattern=="^run_\\d+_\\d+/run_\\d+/VISAR/VISAR_p\\d+_r(\\d+)\\.h5$:/VISAR_1w/image[0]", "h5 pattern, the run in the file name, the image after it: "+h[0].pattern);
    check(h[1].pattern.endsWith(".h5$:/VISAR_1w/image[1]"), "h5 shot pattern");
    check(VisarShots::find(h[0].base, h[0].pattern).keys()==QList<qlonglong>({14, 72, 74, 75}), "h5: the runs (the image after the pattern is not part of the file)");
    QString file, item;
    VisarShots::split(h[0].pattern, file, item);
    check(item=="/VISAR_1w/image[0]" && file.endsWith(".h5$"), "split at the last :/");
    VisarShots::split("^(?:a|b)_(\\d+)\\.tif$", file, item);
    check(item.isEmpty() && file=="^(?:a|b)_(\\d+)\\.tif$", "a colon of the regular expression is not the image");
    // the patterns of before: a directory and a file name
    auto old=VisarShots::find(r72, "VISAR_1w_DEWARPED_(\\d+)_shot.tiff");
    check(old.size()==1 && old.contains(2829000261LL), "old pattern (a file name in a directory)");
    auto one=VisarShots::makeGlobs("/data/shots/img_0042.tif", "");
    check(one[0].base=="/data/shots" && one[0].pattern=="^img_(\\d+)\\.tif$", "one image, the number in its name: "+one[0].base+" "+one[0].pattern);
    qlonglong s; int i;
    check(VisarShots::parseLabel(VisarShots::label(74, 2, 4), s, i) && s==74 && i==2 && VisarShots::label(72, 0, 1)=="72", "labels of the shots of a run");
    done();
}
