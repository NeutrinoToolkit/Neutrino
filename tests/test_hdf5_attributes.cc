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
// the attributes of an HDF5 dataset, its groups and the file become properties of the image
#include <hdf5.h>
#include <cstdio>
#include <cstring>
#include <string>
#ifdef HAVE_LIBHDF5
#include "nPhysHdf5.h"
#endif
#include "nTest.h"
using namespace nTest;


static void attrD(hid_t loc, const char *n, std::vector<double> v) { hsize_t d=v.size(); hid_t sp=H5Screate_simple(1,&d,nullptr); hid_t a=H5Acreate2(loc,n,H5T_IEEE_F32LE,sp,H5P_DEFAULT,H5P_DEFAULT); H5Awrite(a,H5T_NATIVE_DOUBLE,v.data()); H5Aclose(a); H5Sclose(sp); }
static void attrI(hid_t loc, const char *n, int v) { hid_t sp=H5Screate(H5S_SCALAR); hid_t a=H5Acreate2(loc,n,H5T_STD_I16LE,sp,H5P_DEFAULT,H5P_DEFAULT); H5Awrite(a,H5T_NATIVE_INT,&v); H5Aclose(a); H5Sclose(sp); }
static void attrS(hid_t loc, const char *n, const std::string &v) { hid_t t=H5Tcopy(H5T_C_S1); H5Tset_size(t,v.size()); hid_t sp=H5Screate(H5S_SCALAR); hid_t a=H5Acreate2(loc,n,t,sp,H5P_DEFAULT,H5P_DEFAULT); H5Awrite(a,t,v.c_str()); H5Aclose(a); H5Sclose(sp); H5Tclose(t); }

int main() {
    const char *fn="attrs.h5";
    hid_t f=H5Fcreate(fn,H5F_ACC_TRUNC,H5P_DEFAULT,H5P_DEFAULT);
    attrS(f,"facility","LULI2000"); attrD(f,"exposure",{99}); // overridden by nearer
    hid_t g=H5Gcreate2(f,"shot",H5P_DEFAULT,H5P_DEFAULT,H5P_DEFAULT);
    attrD(g,"exposure",{50}); attrI(g,"shot_number",1234);
    hsize_t dims[2]={4,6}; hid_t sp=H5Screate_simple(2,dims,nullptr);
    hid_t ds=H5Dcreate2(g,"camera",H5T_IEEE_F64LE,sp,H5P_DEFAULT,H5P_DEFAULT,H5P_DEFAULT);
    std::vector<double> data(24); for (int i=0;i<24;i++) data[i]=i; H5Dwrite(ds,H5T_NATIVE_DOUBLE,H5S_ALL,H5S_ALL,H5P_DEFAULT,data.data());
    attrD(ds,"exposure",{0.125}); attrD(ds,"pixel_size",{6.5e-6, 7.5e-6}); attrD(ds,"poly",{1,2,3,4});
    attrS(ds,"origin","not neutrino's"); attrI(ds,"gain",-3); attrS(ds,"units","counts");
    attrD(ds,"physOrigin",{2,3});
    std::vector<double> big(1000,1.0); attrD(ds,"huge",big);
    H5Dclose(ds); H5Sclose(sp); H5Gclose(g); H5Fclose(f);

    physD img; std::string err;
    check(nHdf5::readImage(fn,"/shot/camera",img,err), "read "+err);
    auto has=[&](const char*k){ return img.prop.have(k); };
    check(has("exposure") && std::abs(img.prop["exposure"].get_d()-0.125)<1e-9, "float exposure kept, the dataset's wins: "+img.prop["exposure"].get_str());
    check(has("shot_number") && img.prop["shot_number"].get_i()==1234, "group int attribute");
    check(has("facility") && img.prop["facility"].get_str()=="LULI2000", "file string attribute");
    check(has("gain") && img.prop["gain"].get_i()==-3, "int16 attribute");
    vec2f ps=img.prop["pixel_size"]; check(has("pixel_size") && std::abs(ps.x()-6.5e-6)<1e-12 && std::abs(ps.y()-7.5e-6)<1e-12, "2 numbers as a vector");
    check(has("poly") && img.prop["poly"].get_str()=="1 2 3 4", "list as text: "+img.prop["poly"].get_str());
    check(has("hdf5_origin") && img.get_origin().x()==2 && img.get_origin().y()==3, "'origin' attribute prefixed, physOrigin applied");
    check(has("hdf5_units") && img.prop["hdf5_units"].get_str()=="counts", "'units' prefixed");
    check(!has("huge"), "1000-number attribute skipped");
    done();
}
