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
// the settings (nSettings): in the INI file of the folder NEUTRINO_SETTINGS when it is set, otherwise where the
// settings of neutrino always were (QSettings of the organisation neutrino)
#include <QCoreApplication>
#include <QSettings>
#include "nSettings.h"
#include "nTest.h"
using namespace nTest;

int main(int argc, char **argv) {
    setup();
    QCoreApplication app(argc, argv);
    const QString folder=QString::fromLocal8Bit(qgetenv("NEUTRINO_SETTINGS"));
    {
        nSettings s;
        check(s.fileName()==folder+"/neutrino.ini", "NEUTRINO_SETTINGS: the INI file of the folder ("+s.fileName()+")");
        s.beginGroup("nTest");
        s.setValue("value", 42);
        s.endGroup();
    }
    {
        nSettings s;
        check(s.value("nTest/value").toInt()==42, "written and read back");
        QSettings ini(folder+"/neutrino.ini", QSettings::IniFormat);
        check(ini.value("nTest/value").toInt()==42, "in that file");
    }
    // without the variable: the file of the organisation neutrino (only its name: nothing is read nor written)
    qunsetenv("NEUTRINO_SETTINGS");
    {
        nSettings s;
        QSettings old("neutrino", "");
        check(s.fileName()==old.fileName(), "without NEUTRINO_SETTINGS: the settings of neutrino ("+s.fileName()+")");
    }
    done();
}
