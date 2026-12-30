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
#ifndef VisarShots_H
#define VisarShots_H

#include <array>
#include <QDir>
#include <QSet>
#include <QMap>
#include <QRegularExpression>
#include <QStringList>

// The files of the shots: a base directory and a pattern, a regular expression on the path of the file relative to
// the base (directories separated by /), whose first group is the shot number (compared as an integer: run_0072 and
// r72 are the same shot). E.g. base .../online-processing and pattern
//   run_\d+_\d+/run_(\d+)/VISAR/VISAR_1w_DEWARPED_\d+_reference\.tiff
// A pattern without / is a file name in the base directory (the patterns of before). The directories are searched
// level by level: each component of the pattern but the last must match the whole name of a directory.
// For a file holding several images (HDF5), the image follows the file pattern after the last ":/", as is (not a
// regular expression): its dataset and, for a dataset of frames, the frame in brackets, a number or a label of the
// dataset type of the group (e.g. ...\.h5:/VISAR_1w/image[0], ...\.h5:/VISAR_1w/image[reference]).
namespace VisarShots {

// the file pattern and the image in the file (empty if none)
inline void split(const QString &pattern, QString &file, QString &item) {
    const int i=pattern.lastIndexOf(":/");
    file = i<0 ? pattern : pattern.left(i);
    item = i<0 ? QString() : pattern.mid(i+1);
}

// shot number -> the files (sorted)
inline QMap<qlonglong, QStringList> find(const QString &base, const QString &pattern) {
    QMap<qlonglong, QStringList> out;
    QString filePattern, item;
    split(pattern, filePattern, item);
    if (base.isEmpty() || filePattern.isEmpty()) return out;
    const QRegularExpression whole(filePattern);
    if (!whole.isValid()) return out;
    QString p=filePattern;
    if (p.startsWith('^')) p.remove(0,1);
    if (p.endsWith('$') && !p.endsWith("\\$")) p.chop(1);
    const QStringList segments=p.split('/');
    QStringList dirs{QString()}; // relative to base
    for (int level=0; level<segments.size()-1; level++) {
        const QRegularExpression seg(QRegularExpression::anchoredPattern(segments[level]));
        QStringList next;
        for (const QString &rel : dirs) {
            for (const QString &name : QDir(base+"/"+rel).entryList(QDir::Dirs|QDir::NoDotAndDotDot, QDir::Name)) {
                if (!seg.isValid() || seg.match(name).hasMatch()) next << (rel.isEmpty() ? name : rel+"/"+name);
            }
        }
        dirs=next;
    }
    for (const QString &rel : dirs) {
        for (const QString &name : QDir(base+"/"+rel).entryList(QDir::Files, QDir::Name)) {
            const QString path=rel.isEmpty() ? name : rel+"/"+name;
            const QRegularExpressionMatch m=whole.match(path);
            if (!m.hasMatch() || m.lastCapturedIndex()<1) continue;
            bool ok;
            const qlonglong n=m.captured(1).toLongLong(&ok);
            if (ok) out[n] << QDir(base).filePath(path);
        }
    }
    for (QStringList &l : out) l.sort();
    return out;
}

// the entries of the list of shots: the number, or with several files for one shot "number · index" (from 1)
inline QString label(qlonglong shot, int index, int count) {
    return count>1 ? QString("%1 · %2").arg(shot).arg(index+1) : QString::number(shot);
}
inline bool parseLabel(const QString &text, qlonglong &shot, int &index) {
    bool ok;
    shot=text.section(" · ",0,0).trimmed().toLongLong(&ok);
    index=text.contains(" · ") ? std::max(0, text.section(" · ",1,1).toInt()-1) : 0;
    return ok;
}

// The base and the pattern from the files of the reference and of the shot of one shot (one of them may be empty).
// The shot number is the last number (2 digits or more) that both paths have, or the last one of the file name with
// one path only. Its last occurrence is the group (\d+), all the other numbers are \d+ (e.g. the train ids). The base
// is the first directory above the shot number whose name has no digits (run_0072 in run_0051_0100: both vary), or
// the directory of the file if the number is only in the file name. Empty base if no number. The images in the files
// (the names of the images in HDF5 files, e.g. /VISAR_1w/image[0]) follow the patterns after ":"
struct Glob { QString base, pattern; };
inline std::array<Glob,2> makeGlobs(const QString &refPath, const QString &shotPath, const QString &refItem=QString(), const QString &shotItem=QString()) {
    static const QRegularExpression number("\\d\\d+");
    auto numbers=[](const QString &path) {
        QList<QRegularExpressionMatch> l;
        auto it=number.globalMatch(path);
        while (it.hasNext()) l << it.next();
        return l;
    };
    const std::array<QString,2> paths={{QDir::cleanPath(refPath), QDir::cleanPath(shotPath)}};
    // the shot number
    qlonglong shot=-1;
    const auto nRef=numbers(paths[0]), nShot=numbers(paths[1]);
    if (!paths[0].isEmpty() && !paths[1].isEmpty() && refPath.size() && shotPath.size()) {
        QSet<qlonglong> inShot;
        for (auto &m : nShot) inShot << m.captured().toLongLong();
        for (int i=nRef.size()-1; i>=0 && shot<0; i--) if (inShot.contains(nRef[i].captured().toLongLong())) shot=nRef[i].captured().toLongLong();
    } else {
        const QString &p = refPath.size() ? paths[0] : paths[1];
        const auto all=numbers(p);
        const int fileStart=p.lastIndexOf('/')+1;
        if (all.size() && all.last().capturedStart()>=fileStart) shot=all.last().captured().toLongLong();
    }
    std::array<Glob,2> out;
    if (shot<0) return out;
    for (int k=0; k<2; k++) {
        const QString &p=paths[k];
        if (p.isEmpty() || (k==0 ? refPath : shotPath).isEmpty()) continue;
        const auto all=numbers(p);
        int first=-1, last=-1; // the occurrences of the shot number
        for (int i=0; i<all.size(); i++) if (all[i].captured().toLongLong()==shot) { if (first<0) first=i; last=i; }
        if (first<0) continue;
        // the base: above the first occurrence, the first directory without digits
        int cut=p.lastIndexOf('/', all[first].capturedStart()); // the separator before the component of the number
        const int fileStart=p.lastIndexOf('/')+1;
        if (all[first].capturedStart()>=fileStart) cut=fileStart-1; // only in the file name: its directory
        else {
            while (cut>0) {
                const int prev=p.lastIndexOf('/', cut-1);
                const QString name=p.mid(prev+1, cut-prev-1);
                if (!name.contains(QRegularExpression("\\d"))) break;
                cut=prev;
            }
        }
        if (cut<=0) continue;
        out[k].base=p.left(cut);
        // the pattern: the rest, escaped, with the numbers
        QString pattern;
        int pos=cut+1;
        for (int i=0; i<all.size(); i++) {
            if (all[i].capturedStart()<pos) continue;
            pattern+=QRegularExpression::escape(p.mid(pos, all[i].capturedStart()-pos)).replace("\\/","/");
            pattern+= i==last ? "(\\d+)" : "\\d+";
            pos=all[i].capturedEnd();
        }
        pattern+=QRegularExpression::escape(p.mid(pos)).replace("\\/","/");
        out[k].pattern="^"+pattern+"$";
        const QString &item = k==0 ? refItem : shotItem;
        if (item.startsWith('/')) out[k].pattern+=":"+item;
    }
    return out;
}

}

#endif
