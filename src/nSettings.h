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
#ifndef nSettings_H
#define nSettings_H

#include <QSettings>
#include <QDir>
#include <QByteArray>

// The settings of Neutrino (preferences, values of the pans, recent files...), always opened with nSettings:
// the native settings of the organisation "neutrino" (com.neutrino.plist on macOS, ~/.config/neutrino.conf on
// Linux, the registry on Windows). With the environment variable NEUTRINO_SETTINGS set to a folder, an INI file
// there instead (neutrino.ini): tests, or a separate profile, without touching the user's settings
class nSettings : public QSettings {
public:
    nSettings() : QSettings(format(), QSettings::UserScope, "neutrino", "") { }

    // the folder of NEUTRINO_SETTINGS, empty if not set
    static QString customFolder() {
        return QString::fromLocal8Bit(qgetenv("NEUTRINO_SETTINGS"));
    }

private:
    static QSettings::Format format() {
        const QString folder=customFolder();
        if (folder.isEmpty()) return QSettings::NativeFormat;
        static const bool pathSet=[&folder]() {
            QDir().mkpath(folder);
            QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, folder);
            return true;
        }();
        (void)pathSet;
        return QSettings::IniFormat;
    }
};

#endif
