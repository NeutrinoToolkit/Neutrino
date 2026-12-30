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
#ifndef nPhysHdf5_H_
#define nPhysHdf5_H_

#ifdef HAVE_LIBHDF5 // (FindNeutrinoDeps: HDF5 found)

// HDF5 reading/writing (nPhysImage: no Qt), for neutrino (save .h5/.hdf5), the OpenHdf5 plugin (the browser) and
// Visar (the images of a shot by their names)
// works with HDF5 1.10 (Ubuntu 24.04), 1.12 (EL9), 1.14 and 2.x

#include <string>
#include <vector>

#include "hdf5.h"
#include "nPhysImageF.h"

namespace nHdf5 {

// an HDF5 id closed when going out of scope
class Handle {
public:
    Handle() = default;
    Handle(hid_t id, herr_t (*closer)(hid_t)) : my_id(id), my_close(closer) {}
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    Handle(Handle&& o) noexcept : my_id(o.my_id), my_close(o.my_close) { o.my_id = H5I_INVALID_HID; }
    Handle& operator=(Handle&& o) noexcept { if (this != &o) { reset(); my_id = o.my_id; my_close = o.my_close; o.my_id = H5I_INVALID_HID; } return *this; }
    ~Handle() { reset(); }
    void reset() { if (my_id >= 0 && my_close) my_close(my_id); my_id = H5I_INVALID_HID; }
    operator hid_t() const { return my_id; }
    bool valid() const { return my_id >= 0; }
private:
    hid_t my_id = H5I_INVALID_HID;
    herr_t (*my_close)(hid_t) = nullptr;
};

// what can be done with a dataset
enum class Kind {
    none,       // not readable as numbers (string, compound, enum, 4D...)
    data1D,     // numbers in 1D, or 2D looking like columns of data (see isTable in nHdf5io.cc): shown as a table
    image,      // 2D numbers, or a dataset of 2D arrays (their mean)
    frames      // 3D numbers [frame][y][x]
};

struct Attribute {
    std::string name;
    std::string type;                   // e.g. "int16", "float64", "string"
    std::vector<double> numbers;        // integer and float attributes (converted by HDF5, any size)
    std::vector<std::string> strings;   // string attributes (fixed or variable length)
    std::string text() const;           // values separated by spaces
};

struct Node {
    enum Type { group, dataset, datatype, softLink, externalLink, other } type = other;
    std::string name;                   // link name
    std::string path;                   // full path in the file
    std::string typeText;               // type of the dataset (or link target)
    std::string dataText;               // dimensions, members...
    Kind kind = Kind::none;
    bool matrix = false;                // 2D numbers: both an image and a table can be opened (the kind is the default)
    std::vector<hsize_t> dims;          // dataspace dimensions (for image: [h][w], frames: [n][h][w])
    std::vector<Attribute> attributes;
    std::vector<Node> children;
};

// true if the content of a file is HDF5, whatever its extension
bool isHdf5(const std::string &fname);

// true if the file is HDF5 with a 2D image at path (e.g. "neutrino", the dataset of the files written by neutrino)
bool hasImage(const std::string &fname, const std::string &path);

// the tree of a file; false (and error) if the file cannot be opened
bool scanFile(const std::string &fname, Node &root, std::string &error);

// read a 2D dataset (or the mean of a dataset of 2D arrays) with its neutrino attributes
bool readImage(const std::string &fname, const std::string &path, physD &image, std::string &error);

// frames of a 3D dataset [n][h][w]: one frame, all the frames, or their mean (NaN skipped)
bool readFrame(const std::string &fname, const std::string &path, hsize_t frame, physD &image, std::string &error);
bool readFrames(const std::string &fname, const std::string &path, std::vector<physD> &images, std::string &error);
bool readFramesMean(const std::string &fname, const std::string &path, physD &image, std::string &error);

// a 1D or 2D dataset of numbers as a table: data row after row (row-major), with its number of columns; the
// [few][many] datasets that isTable takes as columns are transposed (the long size along the rows)
bool readTable(const std::string &fname, const std::string &path, std::vector<double> &data, size_t &columns, std::string &error);

// the strings of a dataset (fixed or variable length), e.g. /VISAR_1w/type: "reference", "shot"
bool readStringDataset(const std::string &fname, const std::string &path, std::vector<std::string> &strings, std::string &error);

// the labels of the frames of a 3D dataset [n][h][w], for who asks for a frame by its label (e.g. Visar,
// :/VISAR_1w/image[reference]): the n strings of the dataset "type" of the same group (e.g. /VISAR_1w/type:
// "reference", "shot"); empty if there is none (or not one per frame). A convention of some files (European XFEL):
// the readers don't use it by themselves
std::vector<std::string> frameLabels(const std::string &fname, const std::string &path);

// the image named as the images read here are (their name, Name): "path" (readImage), "path[n]" (readFrame) or
// "path[mean]" (readFramesMean), e.g. "/VISAR_1w/image[1]"
bool readNamed(const std::string &fname, const std::string &name, physD &image, std::string &error);

// write an image as /neutrino (float64, chunked, deflate if available) with origin, scale and names
bool writeImage(const physD &image, const std::string &fname, const std::string &version, std::string &error);

// readable name of a datatype (int16, uint8, float32, string, compound...)
std::string typeName(hid_t type);

}

#endif // HAVE_LIBHDF5

#endif
