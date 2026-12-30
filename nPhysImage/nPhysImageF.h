/*
 *
 *	Copyright (C) 2013 Alessandro Flacco, Tommaso Vinci All Rights Reserved
 * 
 *	This file is part of nPhysImage library.
 *
 *	nPhysImage is free software: you can redistribute it and/or modify
 *	it under the terms of the GNU Lesser General Public License as published by
 *	the Free Software Foundation, either version 3 of the License, or
 *	(at your option) any later version.
 *
 *	nPhysImage is distributed in the hope that it will be useful,
 *	but WITHOUT ANY WARRANTY; without even the implied warranty of
 *	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *	GNU Lesser General Public License for more details.
 *
 *	You should have received a copy of the GNU Lesser General Public License
 *	along with neutrino.  If not, see <http://www.gnu.org/licenses/>.
 *
 *	Contact Information: 
 *	Alessandro Flacco <alessandro.flacco@polytechnique.edu>
 *	Tommaso Vinci <tommaso.vinci@polytechnique.edu>
 *
 */
// nPhysImageF.h -- template class -- former nPhysImageF

/*! \mainpage

  \section base_sec Basic stuff

  \section repr_sec Data representation and access

  \code{.cpp}

	T *Timg_buffer;
	T **Timg_matrix;
  \endcode

  \section templ_sec Template structure

 */

#pragma once
#ifndef nPhysImageF_h_
#define nPhysImageF_h_

#include <iostream>
#include <fstream>
#include <sstream>
#include <iterator>
#include <string>
#include <map>
#include <iomanip>
#include <vector>
#include <algorithm>
#include <map>
#include <typeinfo>
#include <limits>
#include <functional>
#include <array>
#include <type_traits>
#include <initializer_list>

#include <assert.h>
#include <fftw3.h>

#include <omp.h>

#include <time.h>

// conf variables from autoconf
#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "mcomplex.h"
#include "anymap.h"
#include "tools.h"

#include "string.h"

#include "bidimvec.h"


#include <gsl/gsl_math.h>
#include <atomic>

// progress counter of a long calculation, shared with the GUI thread: it counts the steps done, -1 means stopped
typedef std::atomic<int> phys_progress;

// one more step, unless stopped: returns false if stopped. It never turns -1 back into 0 (a check followed by
// an increment could, if the stop came in between)
inline bool phys_progress_step(phys_progress &p) {
    int v=p.load();
    while (v!=-1 && !p.compare_exchange_weak(v, v+1)) { }
    return v!=-1;
}

constexpr double _phys_cspeed     = 299792458.0;
constexpr double _phys_echarge    = 1.602e-19;
constexpr double _phys_emass      = 9.1e-31;
constexpr double _phys_vacuum_eps = 8.8e-12;
constexpr double _phys_avogadro   = 6.022e23;

enum phys_way { PHYS_POS, PHYS_NEG };

// non-linear (separable) axes: along each axis the world coordinate is P(p) - P(origin) + c0, P(p) = c0 + c1 p + ...
// a polynomial of the absolute pixel (scene coordinates). With the origin at 0 it is P(p) (an absolute calibration,
// e.g. a wavelength); c0 is the world value at the origin. The non-linearity is tied to the detector: moving the
// origin only shifts the values. The coefficients are the property "scale_poly_x" / "scale_poly_y" (a string,
// separated by spaces); without it the axis is linear: (p - origin) * scale.
namespace physPoly {
    inline double eval(const std::vector<double> &c, double p) {
        double v=0;
        for (size_t k=c.size(); k-- > 0;) v=v*p+c[k];
        return v;
    }
    inline double derivative(const std::vector<double> &c, double p) {
        double v=0;
        for (size_t k=c.size(); k-- > 1;) v=v*p+k*c[k];
        return v;
    }
    // Q(p) = P(a + b p): the polynomial after a change of the pixel coordinate (crop, flip, resize).
    // Its constant term is the c0 of P (the value at the origin, which follows the pixels), not Q(0)
    inline std::vector<double> compose(const std::vector<double> &c, double a, double b) {
        std::vector<double> q(c.size(),0.0), lin={a,b}, pw={1.0}; // pw = (a + b p)^k
        for (size_t k=0; k<c.size(); k++) {
            for (size_t i=0; i<pw.size() && i<q.size(); i++) q[i]+=c[k]*pw[i];
            std::vector<double> next(pw.size()+1,0.0);
            for (size_t i=0; i<pw.size(); i++) { next[i]+=pw[i]*lin[0]; next[i+1]+=pw[i]*lin[1]; }
            pw=next;
        }
        if (q.size()) q[0]=c[0];
        return q;
    }
    inline std::vector<double> parse(const std::string &str) {
        std::vector<double> c;
        std::string t=str;
        for (char &ch : t) if (ch==';' || ch==',' || ch=='\t') ch=' ';
        std::istringstream ss(t);
        ss.imbue(std::locale::classic());
        double v;
        while (ss >> v) c.push_back(v);
        return c;
    }
    inline std::string str(const std::vector<double> &c) {
        std::ostringstream ss;
        ss.imbue(std::locale::classic());
        ss.precision(15);
        for (size_t k=0; k<c.size(); k++) ss << (k ? " " : "") << c[k];
        return ss.str();
    }
}
enum phys_fft { PHYS_FORWARD, PHYS_BACKWARD };


class dException : public std::exception {
public:
	dException()
		: exception()
	{ }
	
	void set_msg(const char *descr)
	{ description = descr; }
    using std::exception::what;
    virtual const char *what()
	{ return description; }

	const char *description;
};

//! exception to be used on wanna-be deprecated functions
class phys_trashable: public std::exception
{
  virtual const char* what() const throw()
  {
	return "FATAL: function will be REMOVED";
  }
};

//! exception in case of file read problems
class phys_fileerror: public std::exception
{

public:
    phys_fileerror(std::string str = std::string("(undefined file error"))
        : msg(str)
    { }

    ~phys_fileerror() throw()
    { }

    virtual const char* what() const throw()
    { return msg.c_str(); }

private:
    std::string msg;

};

//! image source
//typedef enum phys_type_en {PHYS_FILE, PHYS_RFILE, PHYS_DYN} phys_type;

// now passing to std::string
typedef std::string phys_type;
#define PHYS_FILE "phys_file"
#define PHYS_RFILE "phys_rfile"
#define PHYS_DYN "phys_dyn"

template<class T> class nPhysImageF;

// how an image was made (nPhysImageF::setHistory): an input image of the operation, as it was then (its id, its
// short name, its source file)
struct phys_history_input {
    std::string id, name, from;
    phys_history_input(std::string i, std::string n, std::string f=std::string())
        : id(std::move(i)), name(std::move(n)), from(std::move(f)) {}
    template<class U> phys_history_input(const nPhysImageF<U> &img);
};

// a parameter of the operation, as text (the numbers with 10 digits)
struct phys_history_param {
    std::string key, value;
    phys_history_param(std::string k, std::string v) : key(std::move(k)), value(std::move(v)) {}
    phys_history_param(std::string k, const char *v) : key(std::move(k)), value(v ? v : "") {}
    template<class V, std::enable_if_t<std::is_arithmetic_v<V>, int> = 0>
    phys_history_param(std::string k, V v) : key(std::move(k)) {
        std::ostringstream ss;
        ss.precision(10);
        ss << v;
        value=ss.str();
    }
};

// phys_properties should be initialised accordingly
class phys_properties : public anymap {

public:
	phys_properties()
		: anymap()
	{
        (*this)["phys_name"] = "";
        (*this)["phys_short_name"] = "";
        (*this)["phys_from_name"] = "";
        (*this)["origin"] = vec2f(0,0);
		(*this)["scale"] = vec2f(1,1);
        (*this)["phys_orig"] = PHYS_DYN;
	}

};

template<class T>
class nPhysImageF {
public:
	//! creates empty nPhys
	nPhysImageF();
	
	//! creates named empty nPhys
	nPhysImageF(std::string, phys_type=PHYS_DYN);
	
	//! creates named nPhys, performing a DEEP copy from the passed reference
    nPhysImageF(const nPhysImageF<T> &, std::string=std::string(""));

    //! move constructor (O(1), transfers buffer ownership)
    nPhysImageF(nPhysImageF<T> &&) noexcept;

	//! creates flat, named nPhys
    nPhysImageF(unsigned int, unsigned int, T, std::string = std::string());
	
	//! named copy from buffer (to be revisited)
    nPhysImageF(T *, unsigned int, unsigned int, std::string = std::string());
	
	//! memento mori
	virtual ~nPhysImageF();

    template <class U>
    friend std::ostream& operator<<(std::ostream&, nPhysImageF<U> &phys);

    //! resize existing object. WARNING: existing data is deleted
    void resize(unsigned int new_w, unsigned int new_h) {
        if ((width != new_w) || (height != new_h)) {
            width = new_w;
            height = new_h;
            matrix_points_aligned();
        }
    }

    void resize(vec2u new_Size) { resize(new_Size.x(),new_Size.y()); }


	
	//! re-reads buffer for minimum/maximum value
    // virtual: nPhysD also resets its display cache, also when called from the physMath functions
    virtual void TscanBrightness();
	
	//! 1D get functions for row/column access
    unsigned int get_Tvector(enum phys_direction, unsigned int, unsigned int, T*, unsigned int, phys_way orient=PHYS_POS);
	
	//! 1D set functions for row/column access
    void set_Tvector(enum phys_direction, unsigned int, unsigned int, T*, unsigned int, phys_way orient=PHYS_POS);

	//! get row specialized function
    void get_Trow(unsigned int, unsigned int, std::vector<T> &);
	
	//! set row specialized function
    void set_Trow(unsigned int, unsigned int, std::vector<T> &);

	//! old ft functions (DEPRECATED!)
	nPhysImageF<mcomplex> *getFFT(int);
	//! old ft functions (DEPRECATED!)
	nPhysImageF<mcomplex> *getSingletonFFT(enum phys_direction, enum phys_fft);
	//! old ft functions (DEPRECATED!)
	void fftshift();

    //! old ft functions (DEPRECATED!)
	T get_shifted(int, int);	

	//! 2D Complex FT
	nPhysImageF<mcomplex> ft2(enum phys_fft ftdir = PHYS_FORWARD);

	//! 1D Complex FT
	nPhysImageF<mcomplex> ft1(enum phys_direction, enum phys_fft ftdir = PHYS_FORWARD);

	//! ASCII output of the buffer
    inline void writeASC(const char *);

	//! RAW dump
//	void writeRAW(const char *);

	std::string class_name ()
	{ return std::string(typeid(T).name()); }

	//! min/max point coordinates
    vec2i min_Tv, max_Tv;

	//phys_properties property; now on anymap
	//anymap property; specialized class: phys_properties
    phys_properties prop;

	// image derivation
	//nPhysImageF<T> *get_Tlast()
    //{ if (derived_pIF != nullptr) return derived_pIF->get_Tlast(); else return this; }

	//! Exceptions (should use dException)
	std::exception E_alloc, E_access, E_unsafe;

	// --------------------- image points and statistics ----------------------------
	T sum() 
    { T sumTot=0; for (unsigned int i=0; i<getSurf(); i++) if (!isnan(Timg_buffer[i])) sumTot+=Timg_buffer[i]; return sumTot; }

		//! min/max values 
	bidimvec<T> get_min_max();
	T get_min();
	T get_max();

	// ------------------------------------------------------------------------------

	// operators, internal versions; still need crossed versions
	nPhysImageF<T> operator+ (const nPhysImageF<T> &) const;
	nPhysImageF<T> operator+ (T &) const;
	nPhysImageF<T> operator- (const nPhysImageF<T> &) const;
	nPhysImageF<T> operator- (T &) const;
	nPhysImageF<T> operator* (const nPhysImageF<T> &) const;
	nPhysImageF<T> operator/ (const nPhysImageF<T> &) const;

	// copy assignment — deep copy
	nPhysImageF<T>& operator=(const nPhysImageF<T>& rhs) {
        if (this != &rhs) {
            width             = rhs.width;
            height            = rhs.height;
            prop              = rhs.prop;
            Tmaximum_value    = rhs.Tmaximum_value;
            Tminimum_value    = rhs.Tminimum_value;
            min_Tv            = rhs.min_Tv;
            max_Tv            = rhs.max_Tv;
            histogram         = rhs.histogram;
            _storage          = rhs._storage;
            _rows.resize(height);
            for (unsigned int i = 0; i < height; i++)
                _rows[i] = _storage.data() + i * width;
            Timg_buffer = _storage.empty() ? nullptr : _storage.data();
            Timg_matrix = _rows.empty()    ? nullptr : _rows.data();
        }
        return *this;
    }

    // move assignment — O(1)
    nPhysImageF<T>& operator=(nPhysImageF<T>&& rhs) noexcept {
        if (this != &rhs) {
            width             = rhs.width;
            height            = rhs.height;
            prop              = std::move(rhs.prop);
            Tmaximum_value    = rhs.Tmaximum_value;
            Tminimum_value    = rhs.Tminimum_value;
            min_Tv            = rhs.min_Tv;
            max_Tv            = rhs.max_Tv;
            histogram         = std::move(rhs.histogram);
            _storage          = std::move(rhs._storage);
            _rows             = std::move(rhs._rows);
            for (unsigned int i = 0; i < height; i++)
                _rows[i] = _storage.data() + i * width;
            Timg_buffer       = _storage.empty() ? nullptr : _storage.data();
            Timg_matrix       = _rows.empty()    ? nullptr : _rows.data();
            rhs.width = rhs.height = 0;
            rhs.Timg_buffer = nullptr;
            rhs.Timg_matrix = nullptr;
        }
        return *this;
    }


	// check for shallowness
	// the same image (each image owns its buffer): comparing the buffers made two empty images equal
	bool operator== (const nPhysImageF<T> &rhs) const
	{ return this == &rhs; }

	template <class U> operator nPhysImageF<U>  () const
	{
		DEBUG(5,"cast constructor ------------------------------------");
		nPhysImageF<U> lhs;
		lhs.resize(width, height);
#pragma omp parallel for
        for (unsigned int i=0; i<getSurf(); i++)
			lhs.Timg_buffer[i] = U(Timg_buffer[i]);	

        lhs.TscanBrightness();
		
       lhs.prop = prop;
		return lhs;
	}

	//! Returns a deep copy of the object
	nPhysImageF<T> copy() const {
		return nPhysImageF<T>(*this);
	}

    nPhysImageF<T> sub(int x, int y, unsigned int Dx, unsigned int Dy) {
        DEBUG("-----------------------------------------------");
        nPhysImageF<T> subphys(Dx, Dy, 0.);
        subphys.set_origin(get_origin()-vec2f(x,y));
        subphys.set_scale(get_scale());

        unsigned int end_w = std::min(x+Dx, getW());
        unsigned int end_h = std::min(y+Dy, getH());
        unsigned int begin_w = std::max(0,x);
        unsigned int begin_h = std::max(0,y);
        DEBUG("-----------------------------------------------");
        DEBUG("-----------------------------------------------");
        DEBUG("-----------------------------------------------");
        DEBUG("-----------------------------------------------");
        DEBUG(x << " , " << y << " : " << Dx << " x " << Dy);
        DEBUG(begin_h << " " << end_h << " " << begin_w << " " << end_w << " " << x << " " << y);
        int pad_w = std::min(0,x);
        int pad_h = std::min(0,y);
        for (unsigned int i=begin_h; i<end_h; i++) {
            std::copy(Timg_matrix[i]+begin_w, Timg_matrix[i]+end_w, subphys.Timg_matrix[i-begin_h-pad_h]-pad_w);
        }

        // std::ostringstream my_name;
        // my_name << "submatrix(" << getName() << "," << x << "," << y << "," << Dx << "," << Dy << ")";
        // subphys.setName(my_name.str());
        subphys.setFromName(getFromName());
        subphys.setHistory("submatrix", {*this}, {{"x",x}, {"y",y}, {"width",Dx}, {"height",Dy}});
        subphys.setShortName("submatrix("+getShortName()+")");
        copy_scale_poly(subphys, x, 1, y, 1); // pixel p of the crop is x+p here

        subphys.TscanBrightness();
        return subphys;
    }

    nPhysImageF<T> sub(int x, int y, unsigned int Dx, unsigned int Dy, unsigned int pad) {
        return sub(x-pad,y-pad,Dx+2*pad,Dy+2*pad);
    }


	// ! get interpolated stretched image
    nPhysImageF<T> stretch(bidimvec<unsigned int> newSize) {
        nPhysImageF<T> stretched(newSize.x(), newSize.y(), 0.);
		bidimvec<double> ratio=div_P<double>(newSize,get_size());
		DEBUG(5,"ratio" << newSize << " " << ratio);

        stretched.set_origin(mul_P(get_origin(),ratio));
        stretched.set_scale(mul_P(get_scale(),ratio));

        for (unsigned int j=0; j<stretched.getH(); j++) {
            for (unsigned int i=0; i<stretched.getW(); i++) {
				bidimvec<double> p=div_P<double>(bidimvec<double>(i,j),ratio);
                stretched.set(i,j,getPoint(p.x(),p.y()));
			}
		}
		copy_scale_poly(stretched, 0, 1/ratio.x(), 0, 1/ratio.y());
		return stretched;
	}
    nPhysImageF<T> stretch(unsigned int newW, unsigned int newH) { return stretch(bidimvec<unsigned int>(newW,newH));}

	// get rotated matrix
    nPhysImageF<T> rotated(double alphaDeg, T def_value=std::numeric_limits<T>::quiet_NaN()) {
		// double alpha=fmod(alphaDeg+360.0,360.0)/180.0* M_PI;
		// the exact cases on the angle in [0,360): -90 (the plugin range is -180..180) was interpolated
		double alphaNorm=fmod(fmod(alphaDeg,360.0)+360.0,360.0);
		double alpha=alphaNorm/180.0* M_PI;
        nPhysImageF<T> rotated;

		// if (alphaDeg==0.0) {
		if (alphaNorm==0.0) {
            rotated.resize(getW(), getH());
            for (unsigned int j=0; j<rotated.getH(); j++) {
                for (unsigned int i=0; i<rotated.getW(); i++) {
                    rotated.set(i,j,point(i,j));
				}
			}
            rotated.set_origin(get_origin());
		// } else if (alphaDeg==90.0) {
		} else if (alphaNorm==90.0) {
            rotated.resize(getH(), getW());
            for (unsigned int j=0; j<rotated.getH(); j++) {
                for (unsigned int i=0; i<rotated.getW(); i++) {
                    rotated.set(i,j,point(getW()-1-j,i));
				}
			}
            rotated.set_origin(get_origin().y(),getW()-1-get_origin().x());
		// } else if (alphaDeg==180.0) {
		} else if (alphaNorm==180.0) {
            rotated.resize(getW(), getH());
            for (unsigned int j=0; j<rotated.getH(); j++) {
                for (unsigned int i=0; i<rotated.getW(); i++) {
                    rotated.set(i,j,point(getW()-1-i,getH()-1-j));
				}
			}
            rotated.set_origin(getW()-1-get_origin().x(),getH()-1-get_origin().y());
		// } else if (alphaDeg==270.0) {
		} else if (alphaNorm==270.0) {
            rotated.resize(getH(), getW());
            for (unsigned int j=0; j<rotated.getH(); j++) {
                for (unsigned int i=0; i<rotated.getW(); i++) {
                    rotated.set(i,j,point(j,getH()-1-i));
				}
			}
            // rotated.set_origin(get_origin().y(),getH()-1-get_origin().x());
            // the source (x,y) goes to (H-1-y, x)
            rotated.set_origin(getH()-1-get_origin().y(),get_origin().x());
		} else {		
			double sina=sin(alpha);
			double cosa=cos(alpha);
            double dx1= (getH()-1.0)*sina;
            double dx2= (getW()-1.0)*cosa;
            double dy1=-(getW()-1.0)*sina;
            double dy2= (getH()-1.0)*cosa;

            rotated.resize(fabs(dx1)+fabs(dx2)+1,fabs(dy1)+fabs(dy2)+1);
            rotated.set(def_value);
			double shiftx=std::min(dx1,0.0)+std::min(dx2,0.0);
			double shifty=std::min(dy1,0.0)+std::min(dy2,0.0);
            unsigned int i=0,j=0;
#pragma omp parallel for private(i) collapse(2)
            for (j=0; j<rotated.getH(); j++) {
                for (i=0; i<rotated.getW(); i++) {
					// double ir=(i+shiftx)*cos(alpha)-(j+shifty)*sin(alpha);
					// double jr=(i+shiftx)*sin(alpha)+(j+shifty)*cos(alpha);
					double ir=(i+shiftx)*cosa-(j+shifty)*sina; // computed once above
					double jr=(i+shiftx)*sina+(j+shifty)*cosa;
                    rotated.set(i,j,getPoint(ir,jr,def_value));
				}
			}
			vec2f orig=get_origin();
			double ir=(orig.x())*cos(-alpha)-(orig.y())*sin(-alpha);
			double jr=(orig.x())*sin(-alpha)+(orig.y())*cos(-alpha);
            rotated.set_origin(ir-shiftx,jr-shifty);
		}
		//FIXME: this must be roto-translated
//		rotated.set_origin(get_origin());
        rotated.set_scale(get_scale());
		// the non-linear axes follow the content in the exact cases (any other angle: linear)
		if (alphaNorm==0.0) copy_scale_poly(rotated, 0, 1, 0, 1);
		else if (alphaNorm==90.0) copy_scale_poly(rotated, 0, 1, getW(), -1, true);   // new (i,j) = old (W-1-j, i): continuous y' = W - x
		else if (alphaNorm==180.0) copy_scale_poly(rotated, getW(), -1, getH(), -1);
		else if (alphaNorm==270.0) copy_scale_poly(rotated, getH(), -1, 0, 1, true);  // new (i,j) = old (j, H-1-i)

		// std::ostringstream my_name;
		// my_name << getName() << ".rotate(" << alphaDeg << ")";
        // rotated.setName(my_name.str());
        rotated.setFromName(getFromName());
        rotated.setHistory("rotate", {*this}, {{"angle",alphaDeg}});
        rotated.setShortName("rotated");

        rotated.TscanBrightness();
		return rotated;
	}
	
    nPhysImageF<T> fast_rotated(double alphaDeg, T def_value=std::numeric_limits<T>::quiet_NaN()) {
		double alpha=fmod(alphaDeg+360.0,360.0)/180.0* M_PI;
        nPhysImageF<T> rotated(getW(),getH(), def_value);
		// double dx_2=0.5*((double) getW());
		// double dy_2=0.5*((double) getH());
		// centre of the pixels at integer coordinates: W/2 shifted by one pixel at 180 degrees (first column NaN)
		double dx_2=0.5*((double) getW()-1.0);
		double dy_2=0.5*((double) getH()-1.0);
		double cosa=cos(alpha);
		double sina=sin(alpha);
        for (unsigned int j=0; j<getH(); j++) {
            for (unsigned int i=0; i<getW(); i++) {
				double ir=dx_2+(i-dx_2)*cosa-(j-dy_2)*sina;
				double jr=dy_2+(i-dx_2)*sina+(j-dy_2)*cosa;
                rotated.set(i,j,getPoint(ir,jr,def_value));
			}
		}
        // rotated.set_origin(get_origin());
        // the origin rotates with the image around the centre (it stayed on the same pixel)
        {
            vec2f orig=get_origin();
            double ox=orig.x()-dx_2, oy=orig.y()-dy_2;
            rotated.set_origin(dx_2+ox*cosa+oy*sina, dy_2-ox*sina+oy*cosa);
        }
        rotated.set_scale(get_scale());
		// std::ostringstream my_name;
        // my_name << "(" << getName() << ").fast_rotated(" << alphaDeg << ")";
        // rotated.setName(my_name.str());
        rotated.setFromName(getFromName());
        rotated.setHistory("fast_rotate", {*this}, {{"angle",alphaDeg}});
        rotated.setShortName("rotated");

        rotated.TscanBrightness();
		return rotated;	
	}

    // for simplicity we store it in an int which represents the power.
    // correspondence between int/power:
    // {neg,-1/(neg-2)} {-3,1/5} {-2,1/4} {-1,1/3} {0,1/2} {1,1} {2,2} {3,3} ...
    double gamma() {
        if (!prop.have("gamma")) {
            prop["gamma"]=1;
        }
        int gamma_int= prop["gamma"].get_i();
        return gamma_int < 1 ? -1.0/(gamma_int-2) : gamma_int;
    }

	// interfacing methods

	// get point (to be used for accessing data - no overload)
	// inline T getPoint(double x, double y, T nan_value=std::numeric_limits<T>::quiet_NaN()) {
    //     if (Timg_matrix != nullptr) {
	// 		if (x>=0 && y>=0) {
    //             unsigned int x1=(unsigned int)x;
    //             unsigned int y1=(unsigned int)y;
    //             if (x==x1 && y==y1) return point((unsigned int)x1,(unsigned int)y1);
    //             unsigned int x2=x1+1;
    //             unsigned int y2=y1+1;
	// 			if (x2<getW() && y2<getH()) {
	// 				T data11=Timg_matrix[y1][x1];
	// 				T data12=Timg_matrix[y1][x2];
	// 				T data21=Timg_matrix[y2][x1];
	// 				T data22=Timg_matrix[y2][x2];
	// 				return (y2-y)*((x2-x)*data11+(x-x1)*data12)+(y-y1)*((x2-x)*data21+(x-x1)*data22);
	// 			}
	// 		}
	// 	}
	// 	return nan_value;
	// }
	// bilinear interpolation, pixels at integer coordinates. On the last row/column only the other direction is
	// interpolated (it needed x+1<W even for an integer x: the last row and column were NaN); coordinates
	// within 1e-9 of a pixel are snapped to it (cos(90deg) is not 0) and a neighbour with weight 0 is not
	// used (a NaN neighbour does not spread)
	inline T getPoint(double x, double y, T nan_value=std::numeric_limits<T>::quiet_NaN()) {
        if (Timg_matrix == nullptr || getW()==0 || getH()==0) return nan_value;
        const double eps=1e-9;
        if (!(x > -eps && y > -eps && x < getW()-1+eps && y < getH()-1+eps)) return nan_value; // also NaN
        double fx1=std::floor(x), fy1=std::floor(y);
        double fx=x-fx1, fy=y-fy1;
        if (fx < eps) fx=0;
        if (fy < eps) fy=0;
        if (fx > 1-eps) { fx1+=1; fx=0; }
        if (fy > 1-eps) { fy1+=1; fy=0; }
        unsigned int x1=std::min<unsigned int>((unsigned int)std::max(fx1,0.0), getW()-1);
        unsigned int y1=std::min<unsigned int>((unsigned int)std::max(fy1,0.0), getH()-1);
        if (x1==getW()-1) fx=0;
        if (y1==getH()-1) fy=0;
        auto row=[&](unsigned int yy) -> T {
            return fx==0 ? Timg_matrix[yy][x1] : (1-fx)*Timg_matrix[yy][x1]+fx*Timg_matrix[yy][x1+1];
        };
        return fy==0 ? row(y1) : (1-fy)*row(y1)+fy*row(y1+1);
	}
	inline T getPoint(bidimvec<double> p, T nan_value=std::numeric_limits<T>::quiet_NaN()) {
		return getPoint(p.x(),p.y(),nan_value);
	}
	
	// get point (to be used for accessing data - no overload)
    inline T point(unsigned int x, unsigned int y, T nan_value=std::numeric_limits<T>::quiet_NaN()) const {
        if ((Timg_matrix != nullptr) && (x<getW()) && (y<getH()))
			return Timg_matrix[y][x];
		else
			return nan_value;
	}

    inline T point(bidimvec<int> p, T nan_value=std::numeric_limits<T>::quiet_NaN()) const {
        if ((Timg_matrix != nullptr) && (p.x()<(int)getW()) && (p.y()<(int)getH()) && (p.x()>=0) && (p.y()>=0))
			return Timg_matrix[p.y()][p.x()];
		else
			return nan_value;
	}


	// must check speed
    inline T clean_point(unsigned int x, unsigned int y, T nan_value=std::numeric_limits<T>::quiet_NaN()) {
        if ((Timg_matrix != nullptr) && (x<getW()) && (y<getH())) {
			if (std::isfinite(Timg_matrix[y][x]))
				return Timg_matrix[y][x];
			return nan_value;
		} else
			return nan_value;
	}

    inline T point(unsigned int xy) const {
        if ((Timg_matrix != nullptr) && (xy<getSurf()) )
			return Timg_buffer[xy];
		else
			return 0;
	}

    inline void set(unsigned int x, unsigned int y, T val) {
		if (Timg_matrix && (x<getW()) && (y<getH()))
			Timg_matrix[y][x] = val;
	}

    inline void set(unsigned int xy, T val) {
		if (Timg_matrix && (xy<getSurf()) )
			Timg_buffer[xy] = val;
	}

    inline void set(bidimvec<unsigned int> p, T val) {
		if (Timg_matrix && (p.x()<getW()) && (p.y()<getH()))
			Timg_matrix[p.y()][p.x()] = val;
	}

	inline void set(T val) { //! set a value allover the matrix
		DEBUG(PRINTVAR(val));
        for (unsigned int i=0; i<getSurf(); i++) {
			Timg_buffer[i]=val;
		}
		TscanBrightness();
	}

	const std::vector<double> &get_histogram()
	{
        if (getSurf() == 0) {
			histogram.resize(0);
			return histogram;
		}

		if (histogram.size() > 0)
			return histogram;


		if (Tmaximum_value == Tminimum_value)
			TscanBrightness();
		// constant image or no finite pixel: no histogram (the bin width was 0: 0/0)
		if (!std::isfinite(Tminimum_value) || !std::isfinite(Tmaximum_value) || Tmaximum_value == Tminimum_value)
			return histogram;

        unsigned int nbins = std::max<int>(getW()*getH()/10000, 100lu);
        double binw = static_cast<double>(Tmaximum_value-Tminimum_value)/(nbins-1.);
		histogram.resize(nbins);

		DEBUG(5,"histogram has "<<nbins<<" bins, bin width: "<<binw);

        for (unsigned int i=0; i<getSurf(); i++) {
            // NaN/inf skipped: their bin was static_cast<unsigned>(NaN), undefined (bin 0 here, out of the vector elsewhere)
            if (!std::isfinite(Timg_buffer[i])) continue;
            const double bin_d = floor((Timg_buffer[i]-Tminimum_value)/(binw));
            const unsigned int bin_n = static_cast<unsigned int>(std::min(std::max(bin_d, 0.0), nbins-1.));
			histogram[bin_n]++;
		}

        // the empty bins stay: removing them (as it was) shifted the histogram with respect to the values
        // histogram.erase(std::remove(histogram.begin(), histogram.end(), 0.0), histogram.end());
		
		return histogram;
	}

	double count_colors() {
		std::map<T, int> img_colors;
        for (unsigned int i=0; i<getSurf(); i++)
			img_colors[Timg_buffer[i]]++;

		return img_colors.size();
	}

    inline bidimvec<unsigned int> get_size()
    { return bidimvec<unsigned int>(width,height); }

    inline unsigned int getW() const
	{ return width; }

    inline unsigned int getH() const
	{ return height; }

    inline unsigned int getSurf() const
	{ return width*height; }

    inline vec2i getSize() {return vec2i(width,height);}

    inline unsigned int getSizeByIndex(enum phys_direction dir)
	{ if (dir==PHYS_X) return getW(); if (dir == PHYS_Y) return getH(); return 0; }

    inline bool isInside(unsigned int x, unsigned int y) {
		if ((x < getW()) && (y < getH()))
			return true;
		return false;
	}

	// getting and setting properties
	inline std::string getName()
    { return prop["phys_name"]; }
	void setName(std::string name)
    { prop["phys_name"] = name; }

	inline std::string getShortName()
    { return prop["phys_short_name"]; }
	
	inline void setShortName(std::string name)
    { prop["phys_short_name"] = name; }

	inline std::string getFromName()
    { return prop["phys_from_name"]; }
	
	inline void setFromName(std::string name)
    { prop["phys_from_name"] = name; }

    // the identity of the image: unique among the images of a Neutrino window (given by neutrino::addPhys) and kept
    // by the sessions (they save the properties). The names are labels (editable, not unique, copied by the
    // operations with the properties): to find an image again use this. Empty if the image never entered a window
    inline std::string getId() const {
        auto it=prop.find("phys_id");
        return it!=prop.end() ? it->second.get_str() : std::string();
    }

    inline void setId(std::string id)
    { prop["phys_id"] = id; }

    // how the image was made: the operation, its input images and its parameters, in the properties phys_op,
    // phys_inputs (a line "id short_name" per input, id "-" if none) and phys_params (a line "key=value" per
    // parameter), kept by the sessions. The long name is made from them, op(input, ..., key=value, ...), the inputs
    // by their short name: it no longer contains the long names of the inputs (they made it grow at every step);
    // they are found through the ids. The source file is the one of the first input (if it has one)
    void setHistory(const std::string &op, std::initializer_list<phys_history_input> inputs={},
                    std::initializer_list<phys_history_param> params={}) {
        setHistory(op, std::vector<phys_history_input>(inputs), std::vector<phys_history_param>(params));
    }
    void setHistory(const std::string &op, const std::vector<phys_history_input> &inputs,
                    const std::vector<phys_history_param> &params) {
        std::string ins, pars, name=op+"(";
        bool first=true;
        for (auto &in : inputs) {
            ins += (in.id.empty() ? std::string("-") : in.id)+" "+in.name+"\n";
            name += (first ? "" : ", ")+in.name;
            first=false;
        }
        for (auto &par : params) {
            pars += par.key+"="+par.value+"\n";
            name += (first ? "" : ", ")+par.key+"="+par.value;
            first=false;
        }
        prop["phys_op"]=op;
        prop["phys_inputs"]=ins;
        prop["phys_params"]=pars;
        setName(name+")");
        if (inputs.size() && !inputs.front().from.empty() && inputs.front().from!="(undefined)") {
            setFromName(inputs.front().from);
        }
    }

    // setHistory written by a pan for its result: complete, the pan does not replace it with its generic one
    // (nGenericPan::stampHistory: Pan(images of its combos, output=name)), it only adds the pan and its state
    void setFinalHistory(const std::string &op, const std::vector<phys_history_input> &inputs,
                         const std::vector<phys_history_param> &params) {
        setHistory(op, inputs, params);
        prop["phys_history_final"]=1;
    }
    void setFinalHistory(const std::string &op, std::initializer_list<phys_history_input> inputs={},
                         std::initializer_list<phys_history_param> params={}) {
        setHistory(op, inputs, params);
        prop["phys_history_final"]=1;
    }

    // the parts of setHistory (empty if the image has none: files, or made before)
    std::string getHistoryOp() const {
        auto it=prop.find("phys_op");
        return it!=prop.end() ? it->second.get_str() : std::string();
    }
    std::vector<phys_history_input> getHistoryInputs() const {
        std::vector<phys_history_input> ret;
        auto it=prop.find("phys_inputs");
        if (it==prop.end()) return ret;
        std::istringstream ss(it->second.get_str());
        std::string line;
        while (std::getline(ss, line)) {
            if (line.empty()) continue;
            size_t sp=line.find(' ');
            std::string id=line.substr(0, sp);
            ret.emplace_back(id=="-" ? std::string() : id, sp==std::string::npos ? std::string() : line.substr(sp+1));
        }
        return ret;
    }
    std::vector<phys_history_param> getHistoryParams() const {
        std::vector<phys_history_param> ret;
        auto it=prop.find("phys_params");
        if (it==prop.end()) return ret;
        std::istringstream ss(it->second.get_str());
        std::string line;
        while (std::getline(ss, line)) {
            size_t eq=line.find('=');
            if (eq!=std::string::npos) ret.emplace_back(line.substr(0, eq), line.substr(eq+1));
        }
        return ret;
    }

	inline vec2f get_origin()
    { return prop["origin"]; }

	inline double get_origin(enum phys_direction direction)
    { return (direction==PHYS_X ? vec2f(prop["origin"].get_str()).x() : vec2f(prop["origin"].get_str()).y()); }

	inline void set_origin(T val_x, T val_y)
    { prop["origin"] = vec2f(val_x,val_y); }
	
	inline void set_origin(vec2f val) 
    { prop["origin"] = val; }

    inline vec2f get_scale()
    { return prop["scale"]; }

	inline double get_scale(enum phys_direction direction)
    { return (direction==PHYS_X ? vec2f(prop["scale"].get_str()).x() : vec2f(prop["scale"].get_str()).y()); }

	inline void set_scale(T val_x, T val_y)
    { prop["scale"] = vec2f(val_x,val_y); }
	
	inline void set_scale(vec2f val)
    { prop["scale"] = val; }
	
	// inline vec2f to_real(vec2f val) {
	// 	vec2f oo, ss;
	//     oo = prop["origin"]; ss = prop["scale"];
	// 	return vec2f((val.x()-oo.x())*ss.x(),(val.y()-oo.y())*ss.y());
	// }
	//
	// inline vec2f to_pixel(vec2f val) {
	// 	vec2f oo, ss;
	//     oo = prop["origin"]; ss = prop["scale"];
	// 	return vec2f(val.x()/ss.x()+oo.x(),val.y()/ss.y()+oo.y());
	// }
	inline vec2f to_real(vec2f val) { return vec2f(to_world(PHYS_X,val.x()), to_world(PHYS_Y,val.y())); }
	inline vec2f to_pixel(vec2f val) { return vec2f(to_pixel(PHYS_X,val.x()), to_pixel(PHYS_Y,val.y())); }

	// the coefficients of the non-linear axis (empty: linear)
	inline std::vector<double> get_scale_poly(enum phys_direction d) const {
		auto it=prop.find(d==PHYS_X ? "scale_poly_x" : "scale_poly_y");
		return it==prop.end() ? std::vector<double>() : physPoly::parse(it->second.get_str());
	}
	inline bool has_scale_poly(enum phys_direction d) const { return get_scale_poly(d).size()>2; }

	// sets the non-linear axis. Empty: linear (the scale stays). Degree 1: linear, exactly: c1 (p - o) + c0 is the
	// scale c1 with the origin o - c0/c1. Otherwise the linear scale becomes the mean slope over the image, for the
	// code that uses get_scale (an approximation: the rulers, the mouse and the lineouts use the polynomial).
	// False (nothing changed) if it is not monotonic over the image
	bool set_scale_poly(enum phys_direction d, std::vector<double> c) {
		const char *key = d==PHYS_X ? "scale_poly_x" : "scale_poly_y";
		while (c.size()>0 && c.back()==0) c.pop_back();
		vec2f sc=get_scale();
		if (c.size()<=2) {
			if (c.size()==2 && c[1]==0) return false;
			prop.erase(key);
			if (c.size()==2) {
				vec2f o=get_origin();
				if (d==PHYS_X) { set_scale(c[1],sc.y()); set_origin(o.x()-c[0]/c[1],o.y()); }
				else { set_scale(sc.x(),c[1]); set_origin(o.x(),o.y()-c[0]/c[1]); }
			}
			return true;
		}
		const double N = d==PHYS_X ? getW() : getH();
		const double d0=physPoly::derivative(c,0);
		for (int i=0; i<=200; i++) {
			double dv=physPoly::derivative(c,N*i/200.0);
			if (dv==0 || (dv>0)!=(d0>0)) return false;
		}
		prop[key]=physPoly::str(c);
		const double mean = N>0 ? (physPoly::eval(c,N)-physPoly::eval(c,0))/N : c[1];
		if (d==PHYS_X) set_scale(mean,sc.y()); else set_scale(sc.x(),mean);
		return true;
	}

	// world coordinate of the pixel p (scene coordinates) along an axis
	inline double to_world(enum phys_direction d, double p) {
		std::vector<double> c=get_scale_poly(d);
		const double o = d==PHYS_X ? get_origin().x() : get_origin().y();
		if (c.size()>2) return physPoly::eval(c,p)-physPoly::eval(c,o)+c[0];
		const double s = d==PHYS_X ? get_scale().x() : get_scale().y();
		return (p-o)*s;
	}

	// pixel of the world coordinate w: the inverse of to_world (bisection, the axis is monotonic over the image;
	// outside it, the tangent at the border)
	inline double to_pixel(enum phys_direction d, double w) {
		std::vector<double> c=get_scale_poly(d);
		const double o = d==PHYS_X ? get_origin().x() : get_origin().y();
		if (c.size()<=2) {
			const double s = d==PHYS_X ? get_scale().x() : get_scale().y();
			return w/s+o;
		}
		const double N = d==PHYS_X ? getW() : getH();
		const double target=w+physPoly::eval(c,o)-c[0];
		double lo=0, hi=N, flo=physPoly::eval(c,lo), fhi=physPoly::eval(c,hi);
		const bool inc = fhi>flo;
		if ((inc && target<=flo) || (!inc && target>=flo)) return lo+(target-flo)/physPoly::derivative(c,lo);
		if ((inc && target>=fhi) || (!inc && target<=fhi)) return hi+(target-fhi)/physPoly::derivative(c,hi);
		for (int it=0; it<60 && hi-lo>1e-9; it++) {
			double mid=0.5*(lo+hi), fm=physPoly::eval(c,mid);
			if ((fm<target)==inc) lo=mid; else hi=mid;
		}
		return 0.5*(lo+hi);
	}

	// the non-linear axes of an image made from this one, its pixel p' = a + b p of this one (along each axis;
	// swap: x of the new image along y of this one). Continuous (scene) coordinates: a flip is W - p. Linear axes: nothing
	void copy_scale_poly(nPhysImageF<T> &to, double ax, double bx, double ay, double by, bool swap=false) {
		std::vector<double> cx=get_scale_poly(PHYS_X), cy=get_scale_poly(PHYS_Y);
		if (swap) std::swap(cx,cy);
		to.prop.erase("scale_poly_x");
		to.prop.erase("scale_poly_y");
		if (cx.size()>2) to.set_scale_poly(PHYS_X, physPoly::compose(cx,ax,bx));
		if (cy.size()>2) to.set_scale_poly(PHYS_Y, physPoly::compose(cy,ay,by));
	}

	inline phys_type getType()
    { return prop["phys_orig"]; }
	void setType(std::string orig)
    { prop["phys_orig"] = orig; }


    T *Timg_buffer  = nullptr;   // raw alias into _storage — kept for plugin ABI compatibility
    T **Timg_matrix = nullptr;   // raw alias into _rows

protected:
    std::vector<double> histogram;

private:
    void init_Tvariables();
    void matrix_points_aligned();
    unsigned int width  = 0;
    unsigned int height = 0;
    T Tmaximum_value{};
    T Tminimum_value{};
    std::vector<T>  _storage;   // owns the pixel data
    std::vector<T*> _rows;      // row-pointer index into _storage

};


template <class U>
std::ostream& operator<<(std::ostream& os, nPhysImageF<U> &phys) {
    os << "\n" << phys.getName() << "\n" << phys.getShortName() << "\nSize: " << phys.getW() << "x" << phys.getH()<< "\n";
    return os;
}


// --------------------------------------------------------------------------------------------

template<class U> phys_history_input::phys_history_input(const nPhysImageF<U> &img) : id(img.getId()) {
    auto it=img.prop.find("phys_short_name");
    if (it!=img.prop.end()) name=it->second.get_str();
    it=img.prop.find("phys_from_name");
    if (it!=img.prop.end()) from=it->second.get_str();
}

template<class T> nPhysImageF<T>::nPhysImageF() {
    init_Tvariables();
}

template<class T> nPhysImageF<T>::nPhysImageF(std::string obj_name, phys_type pp) : nPhysImageF<T>()
{
	if (pp == PHYS_FILE) {
		setFromName(obj_name);
	} else if (pp == PHYS_DYN){
		setFromName(std::string("(undefined)"));
	}
	setName(obj_name);
	setType(pp);
	std::string shortname=obj_name;
	if (pp==PHYS_FILE) {
        unsigned int last_idx = obj_name.find_last_of("\\/");
		if (std::string::npos != last_idx) {
			shortname.erase(0,last_idx + 1);
		}
	}
	DEBUG("shortname: "<<shortname);
	setShortName(shortname);
}

// deep copy constructor
template<class T>
nPhysImageF<T>::nPhysImageF(const nPhysImageF<T> &oth, std::string sName) : nPhysImageF<T>()
{
    DEBUG("copy constructor ------------------------------------");
    width          = oth.width;
    height         = oth.height;
    _storage       = oth._storage;
    _rows.resize(height);
    for (unsigned int i = 0; i < height; i++)
        _rows[i] = _storage.data() + i * width;
    Timg_buffer    = _storage.empty() ? nullptr : _storage.data();
    Timg_matrix    = _rows.empty()    ? nullptr : _rows.data();
    prop           = oth.prop;
    Tmaximum_value = oth.Tmaximum_value;
    Tminimum_value = oth.Tminimum_value;
    min_Tv         = oth.min_Tv;
    max_Tv         = oth.max_Tv;
    histogram      = oth.histogram;
    if (!sName.empty()) setShortName(sName);
    DEBUG("END copy constructor ------------------------------------");
}

// move constructor — O(1), no allocation
template<class T>
nPhysImageF<T>::nPhysImageF(nPhysImageF<T> &&oth) noexcept : nPhysImageF<T>()
{
    width          = oth.width;
    height         = oth.height;
    _storage       = std::move(oth._storage);
    _rows          = std::move(oth._rows);
    for (unsigned int i = 0; i < height; i++)
        _rows[i] = _storage.data() + i * width;
    Timg_buffer    = _storage.empty() ? nullptr : _storage.data();
    Timg_matrix    = _rows.empty()    ? nullptr : _rows.data();
    prop           = std::move(oth.prop);
    Tmaximum_value = oth.Tmaximum_value;
    Tminimum_value = oth.Tminimum_value;
    min_Tv         = oth.min_Tv;
    max_Tv         = oth.max_Tv;
    histogram      = std::move(oth.histogram);
    oth.width = oth.height = 0;
    oth.Timg_buffer = nullptr;
    oth.Timg_matrix = nullptr;
}

template<class T>
nPhysImageF<T>::nPhysImageF(unsigned int w, unsigned int h, T val, std::string obj_name) : nPhysImageF<T>()
{
	setName(obj_name);
    setShortName(obj_name);
	resize(w, h);
    for (unsigned int i=0; i<getW()*getH(); i++)
		Timg_buffer[i] = val;
    TscanBrightness();
}

template<class T>
nPhysImageF<T>::nPhysImageF(T *o_buffer, unsigned int w, unsigned int h, std::string obj_name) : nPhysImageF<T>() {
    throw phys_trashable();
    (void)o_buffer; (void)w; (void)h; (void)obj_name;
}

/*template<class T>
nPhysImageF<T>::nPhysImageF(T *o_buffer, unsigned int o_width, unsigned int o_height) {
	init_Tvariables();
	width = o_width;
	height = o_height;
	matrix_points_aligned();

	// not calling correspondent physImage constructor for matrix_points_aligned
    memcpy(Timg_buffer, o_buffer, getSurf()*sizeof(T));
	
	// rounding
}*/

template<class T>
nPhysImageF<T>::~nPhysImageF()
{
    // _storage and _rows are std::vector — freed automatically (RAII)
    DEBUG(1,"["<<static_cast<void*>(this)<<"] "<<getShortName()<<" : "<<getName()<<" destroyed");
}

// -----------------------------------------------------------------------

template<class T> void
nPhysImageF<T>::init_Tvariables()
{
    min_Tv = vec2i(-1,-1);
    max_Tv = vec2i(-1,-1);
    // width, height, Tmaximum_value, Tminimum_value, _storage, _rows,
    // Timg_buffer, Timg_matrix all initialised by default member initialisers
}


template<class T> void
nPhysImageF<T>::matrix_points_aligned()
{
    DEBUG(1,(void*) this << " allocate "<<width<<"x"<<height << " name: "<<getName() << " short: " << getShortName() << " from: " << getFromName());

    histogram.clear();
    if (getSurf() > 0) {
        _storage.resize(getSurf());
        _rows.resize(height);
        for (unsigned int i = 0; i < height; i++)
            _rows[i] = _storage.data() + i * width;
    } else {
        _storage.clear();
        _rows.clear();
    }
    Timg_buffer = _storage.empty() ? nullptr : _storage.data();
    Timg_matrix = _rows.empty()    ? nullptr : _rows.data();
}



// ----------------------- DATA ACCESS ----------------------------	

template<class T> unsigned int
nPhysImageF<T>::get_Tvector(enum phys_direction direction, unsigned int index, unsigned int offset, T *ptr, unsigned int size, phys_way orient)
{
	// copies a vector to an external buffer (useful for Abel inversion)
	// vector is taken on direction (0=x, 1=y), starting from offset and for size points

    unsigned int copy_len = size;
	if (direction == PHYS_X) {
		if (orient == PHYS_POS) {
			if ((size+offset > width)) 	// spem longam spatio brevi reseces ;-)
				copy_len = width-offset;
            for (unsigned int i=0; i<copy_len; i++)
				ptr[i] = clean_point(offset+i, index, 0.);
				//ptr[i] = Timg_matrix[index][offset+i];
				//ptr[i] = Timg_buffer[index*width+offset+i];
		} else {
			//if (((offset+1)-size < 0)) 	
			if (((offset+1) < size)) 	
				copy_len = offset+1;
            for (unsigned int i=0; i<copy_len; i++)
				ptr[i] = clean_point(offset-i, index, 0.);
				//ptr[i] = Timg_matrix[index][offset-i];
		}

	} else if (direction == PHYS_Y) {
		if (orient == PHYS_POS) {
			if ((size+offset > height))
				copy_len = height-offset;
            for (unsigned int i=0; i<copy_len; i++)
				ptr[i] = clean_point(index, offset+i, 0.);
				//ptr[i] = Timg_matrix[offset+i][index];
				//ptr[i] = Timg_buffer[(offset+i)*width+index];
		} else {
			//if (((offset+1)-size < 0)) 	
			if (((offset+1) < size)) 	
				copy_len = offset+1;
            for (unsigned int i=0; i<copy_len; i++)
				ptr[i] = clean_point(index, offset-i, 0.);
				//ptr[i] = Timg_matrix[offset-i][index];
		}
	}
	return copy_len;
}

template<class T> void
nPhysImageF<T>::set_Tvector(enum phys_direction direction, unsigned int index, unsigned int offset, T *ptr, unsigned int size, phys_way orient)
{
	// copies a vector to an external buffer (useful for Abel inversion)
	// vector is taken on direction (0=x, 1=y), starting from offset and for size points

    unsigned int copy_len = size;
	if (direction == PHYS_X) {
		if (orient == PHYS_POS) {
			if ((size+offset > width)) 	// spem longam spatio brevi reseces ;-)
				copy_len = width-offset;
            for (unsigned int i=0; i<copy_len; i++)
				Timg_matrix[index][offset+i] = ptr[i];
		} else {
			//if (((offset+1) -size < 0)) 	
			if (((offset+1) < size)) 	
				copy_len = offset+1;
            for (unsigned int i=0; i<copy_len; i++)
				Timg_matrix[index][offset-i] = ptr[i];
		}

	} else if (direction == PHYS_Y) {
		if (orient == PHYS_POS) {
			if ((size+offset > height))
				copy_len = height-offset;
            for (unsigned int i=0; i<copy_len; i++)
				Timg_matrix[offset+i][index] = ptr[i];
		} else {
			//if (((offset+1)-size < 0)) 	
			if (((offset+1) < size)) 	
				copy_len = offset+1;
            for (unsigned int i=0; i<copy_len; i++) {
				Timg_matrix[offset-i][index] = ptr[i];
			}
		}
	}
}

//! get_Trow specialization. Row copy/move can be faster for the use of bulk copy methods
//! WARNING: uses % on index and offset (for more interesting solutions)
template<class T> void
nPhysImageF<T>::get_Trow(unsigned int index, unsigned int offset, std::vector<T> &vec) {
	
	vec.resize(getW());
	
	typename std::vector<T>::iterator vitr;

	offset = offset%getW();

	vitr = std::copy(Timg_matrix[index%getH()] + offset, Timg_matrix[index%getH()] + getW(), vec.begin());
	if (offset > 0) 
		std::copy(Timg_matrix[index%getH()], Timg_matrix[index%getH()] + offset, vitr);

}

template<class T> void
nPhysImageF<T>::set_Trow(unsigned int index, unsigned int offset, std::vector<T> &vec) {

	T* optr;
	offset = offset%getW();
	
	optr = std::copy(vec.end()-offset, vec.end(), Timg_matrix[index%getH()]);
	optr = std::copy(vec.begin(), vec.end()-offset, optr);

}


template<class T> void
nPhysImageF<T>::TscanBrightness() {
    histogram.clear(); // the pixels may have changed: the cached histogram is recomputed when asked (get_histogram)
    if (getSurf()>0) {
        bool found=false;

        for (unsigned int i=0; i<getSurf(); i++) {
			if (std::isfinite(Timg_buffer[i])) {
				if (!found) {
					Tminimum_value = Timg_buffer[i];
					Tmaximum_value = Tminimum_value;
					// the first finite pixel may already be the extreme
					min_Tv = max_Tv = vec2i(i%width, i/width);
					found=true;
				} else {
					 if ((Timg_buffer[i]) > Tmaximum_value) {
                         max_Tv=vec2i(i%width, i/width);
                         Tmaximum_value = (Timg_buffer[i]);
					 } else if ((Timg_buffer[i]) < Tminimum_value) {
                         min_Tv=vec2i(i%width, i/width);
						 Tminimum_value = (Timg_buffer[i]);
					 }
				}
			}
		}
		if (!found) { // no finite pixel: don't keep the values of a previous content
			Tminimum_value = Tmaximum_value = std::numeric_limits<T>::quiet_NaN();
		}
		DEBUG(5,"[brightness scan] "<<Tminimum_value<<" -- "<<Tmaximum_value);
	}
}

// -----------------------------------------------------------  fft
//

template<class T> inline nPhysImageF<mcomplex>  
nPhysImageF<T>::ft2(enum phys_fft ftdir) {

	// 1. allocation
    fftw_complex *t = fftw_alloc_complex(getSurf());
    fftw_complex *Ft = fftw_alloc_complex(getSurf());
	
	nPhysImageF<mcomplex> ftbuf(getW(), getH(), mcomplex(0.,0.), "ftbuf");
	
	if (getSurf()>0) {
        fftw_plan plan_t = fftw_plan_dft_2d(height, width, t, Ft, (ftdir == PHYS_FORWARD ? FFTW_FORWARD : FFTW_BACKWARD), FFTW_ESTIMATE);

        // 2. data copy
#pragma omp parallel for
        for (unsigned int i = 0; i < getSurf(); i++) {
            assign_val_to_fftw_complex(Timg_buffer[i], t[i]);
        }

		
		// 3. transform
		fftw_execute(plan_t);
		
		// 4. transplant
#pragma omp parallel for
        for (unsigned int i = 0; i < getSurf(); i++) {
            ftbuf.Timg_buffer[i]=mcomplex(Ft[i][0], Ft[i][1]);
        }
		
		// 5. return
		fftw_free(t);
		fftw_free(Ft);
		fftw_destroy_plan(plan_t);
	}
	
	return ftbuf;
}

template<class T> inline nPhysImageF<mcomplex>  
nPhysImageF<T>::ft1(enum phys_direction imgdir, enum phys_fft ftdir)
{
	
	// che mi sta un po' sul culo lo switch...
	if (imgdir == PHYS_X) {
		// horizontal

		// 1. allocation
		fftw_complex *t = fftw_alloc_complex(getW());
		fftw_complex *Ft = fftw_alloc_complex(getW());
		nPhysImageF<mcomplex> ftbuf;
		ftbuf = nPhysImageF<mcomplex>(getW(), getH(), mcomplex(0.,0.));

		fftw_plan plan_t;
		
		if (ftdir == PHYS_FORWARD)
			plan_t = fftw_plan_dft_1d(getW(), t, Ft, FFTW_FORWARD, FFTW_ESTIMATE);
		else
			plan_t = fftw_plan_dft_1d(getW(), t, Ft, FFTW_BACKWARD, FFTW_ESTIMATE);

		// 2. data copy, transform and tralsplant
        for (unsigned int row_n = 0; row_n<getH(); row_n++) {
            for (unsigned int col_n = 0; col_n<getW(); col_n++)
				assign_val_to_fftw_complex(Timg_matrix[row_n][col_n], t[col_n]);
			fftw_execute(plan_t);
            for (unsigned int col_n = 0; col_n<getW(); col_n++)
				ftbuf.Timg_matrix[row_n][col_n] = mcomplex(Ft[col_n][0], Ft[col_n][1]);
			
		}

		// and don't bother to realign..

		fftw_destroy_plan(plan_t);
		fftw_free(t);
		fftw_free(Ft);

		// 5. return
		return ftbuf;

	} else {
		// vertical
	
		// 1. allocation
		fftw_complex *t = fftw_alloc_complex(getH());
		fftw_complex *Ft = fftw_alloc_complex(getH());
		nPhysImageF<mcomplex> ftbuf;
		ftbuf = nPhysImageF<mcomplex>(getW(), getH(), mcomplex(0.,0.));

		fftw_plan plan_t;
		
		if (ftdir == PHYS_FORWARD)
			plan_t = fftw_plan_dft_1d(getH(), t, Ft, FFTW_FORWARD, FFTW_ESTIMATE);
		else
			plan_t = fftw_plan_dft_1d(getH(), t, Ft, FFTW_BACKWARD, FFTW_ESTIMATE);

		// 2. data copy, transform and tralsplant
        for (unsigned int col_n = 0; col_n<getW(); col_n++) {
            for (unsigned int row_n = 0; row_n<getH(); row_n++)
				assign_val_to_fftw_complex(Timg_matrix[row_n][col_n], t[row_n]);
			fftw_execute(plan_t);
            for (unsigned int row_n = 0; row_n<getH(); row_n++)
				ftbuf.Timg_matrix[row_n][col_n] = mcomplex(Ft[row_n][0], Ft[row_n][1]);
			
		}

		// and don't bother to realign..

		fftw_destroy_plan(plan_t);
		fftw_free(t);
		fftw_free(Ft);

		// 5. return
		return ftbuf;
	}



}

// ------------------------------ deprecated functions -----------------------

template<class T> void
nPhysImageF<T>::fftshift() {

	// warning! : definitely a bad idea to back-transform a shifted spectrum
	T val;
    unsigned int hwidth = (width+1)/2;
    unsigned int hheight = (height+1)/2;
    for (unsigned int i=0; i<width/2; i++) {
        for (unsigned int j=0; j<height/2; j++) {
			val = Timg_matrix[j][i];
			Timg_matrix[j][i] = Timg_matrix[j+hheight][i+hwidth];
			Timg_matrix[j+hheight][i+hwidth] = val;
			
			val = Timg_matrix[j+hheight][i];
			Timg_matrix[j+hheight][i] = Timg_matrix[j][i+hwidth];
			Timg_matrix[j][i+hwidth] = val;
		}
	}
}

// rows of values separated by tabs, after a header of # lines with origin, scale and units (read back by
// physFormat::physDouble_txt; other programs skip it as comments, e.g. numpy.loadtxt)
template<class T> void
nPhysImageF<T>::writeASC(const char *ofilename) {
	DEBUG(5,getName() << " Short: " << getShortName() << " from: " << getFromName());
	std::ofstream ofile(ofilename);
	if (ofile.good()) {
        const vec2f o=get_origin(), s=get_scale();
        ofile << std::setprecision(17);
        ofile << "# Neutrino image " << width << "x" << height << ": " << getName() << "\n";
        ofile << "# origin " << o.x() << " " << o.y() << "\n";
        ofile << "# scale " << s.x() << " " << s.y() << "\n";
        for (const char *key : {"unitsX", "unitsY", "unitsCB"}) {
            if (prop.have(key) && !prop[key].get_str().empty()) ofile << "# " << key << " " << prop[key].get_str() << "\n";
        }
        ofile << std::setprecision(std::numeric_limits<T>::max_digits10);
        for (unsigned int i=0; i<height; i++) {
            for (unsigned int j=0; j<width; j++) {
				ofile << Timg_buffer[j+i*width] << (j+1<width ? "\t" : "\n");
            }
		}
		ofile.close();
        if (ofile.fail()) throw phys_fileerror(std::string("Cannot write ")+ofilename);
    } else {
        throw phys_fileerror(std::string("Cannot write ")+ofilename);
    }
}

// specializzazione per classe complex
template<> inline void
nPhysImageF<mcomplex>::writeASC(const char *ofilename) {
	std::ofstream r_ofile((std::string(ofilename)+".re").c_str());
	std::ofstream i_ofile((std::string(ofilename)+".im").c_str());	
	if (r_ofile.good() && i_ofile.good()) {

        for (unsigned int i=0; i<height; i++) {
            for (unsigned int j=0; j<width; j++) {
				r_ofile<<std::setprecision(8)<<Timg_buffer[j+i*width].real()<<"\t";
				i_ofile<<std::setprecision(8)<<Timg_buffer[j+i*width].imag()<<"\t";
			}
			r_ofile<<"\n";
			i_ofile<<"\n";
		}
		r_ofile.close();
		i_ofile.close();
    } else {
        throw phys_fileerror("ofstream error");
    }
}

template<class T> nPhysImageF<T>
nPhysImageF<T>::operator+ (const nPhysImageF<T> &other) const {

	if ( (width != other.width) || (height != other.height) )
		return *this;
	
	nPhysImageF<T> new_img;
	new_img.resize(width, height);

    new_img.set_origin(prop.at("origin"));
    new_img.set_scale(prop.at("scale"));
    for (const char *key : {"scale_poly_x","scale_poly_y"}) if (prop.count(key)) new_img.prop[key]=prop.at(key); // same pixels
    // new_img.setName("("+prop.at("phys_name").get_str()+")+("+other.prop.at("phys_name").get_str()+")");
    new_img.setHistory("add", {*this, other});
	new_img.setShortName("Add");
    for (unsigned int i=0; i<height*width; i++)
        new_img.Timg_buffer[i] = static_cast<T>(Timg_buffer[i]) + static_cast<T>(other.Timg_buffer[i]);
		
    return new_img;
}

template<class T> nPhysImageF<T>
nPhysImageF<T>::operator+ (T &val) const {
	
	nPhysImageF<T> new_img(*this);
	std::stringstream ss;
	ss<<val;
	
    // new_img.setName("("+prop.at("phys_name").get_str()+")+("+ss.str()+")");
    new_img.setHistory("add", {*this}, {{"value",ss.str()}});
	new_img.setShortName("Add "+ss.str());
    for (unsigned int i=0; i<getSurf(); i++)
		new_img.Timg_buffer[i] += val;
		
	return(new_img);
}

template<class T> nPhysImageF<T>
nPhysImageF<T>::operator- (const nPhysImageF<T> &other) const {

	if ( (width != other.width) || (height != other.height) )
		return *this;
	
	nPhysImageF<T> new_img;
	new_img.resize(width, height);


    new_img.set_origin(prop.at("origin"));
    new_img.set_scale(prop.at("scale"));
    for (const char *key : {"scale_poly_x","scale_poly_y"}) if (prop.count(key)) new_img.prop[key]=prop.at(key); // same pixels
    // new_img.setName("("+prop.at("phys_name").get_str()+")-("+other.prop.at("phys_name").get_str()+")");
    new_img.setHistory("subtract", {*this, other});
	new_img.setShortName("Subtract");
	
    for (unsigned int i=0; i<height*width; i++)
		new_img.Timg_buffer[i] = Timg_buffer[i] - other.Timg_buffer[i];
		
	return(new_img);
}

template<class T> nPhysImageF<T>
nPhysImageF<T>::operator- (T &val) const {
	
	nPhysImageF<T> new_img(*this);
	std::stringstream ss;
	ss<<val;
	
    // new_img.setName("("+prop.at("phys_name").get_str()+")+("+ss.str()+")");
	// new_img.setShortName("Add "+ss.str()); (it subtracts)
    new_img.setHistory("subtract", {*this}, {{"value",ss.str()}});
	new_img.setShortName("Subtract "+ss.str());
    for (unsigned int i=0; i<getSurf(); i++)
		new_img.Timg_buffer[i] -= val;
		
	return(new_img);
}

template<class T> nPhysImageF<T>
nPhysImageF<T>::operator* (const nPhysImageF<T> &other) const {

	if ( (width != other.width) || (height != other.height) )
		return *this;
	
	nPhysImageF<T> new_img;
	
    new_img.set_origin(prop.at("origin"));
    new_img.set_scale(prop.at("scale"));
    for (const char *key : {"scale_poly_x","scale_poly_y"}) if (prop.count(key)) new_img.prop[key]=prop.at(key); // same pixels
	new_img.resize(width, height);
    // new_img.setName("("+prop.at("phys_name").get_str()+")*("+other.prop.at("phys_name").get_str()+")");
    new_img.setHistory("multiply", {*this, other});
	new_img.setShortName("Multiply");

    for (unsigned int i=0; i<height*width; i++)
		new_img.Timg_buffer[i] = Timg_buffer[i] * other.Timg_buffer[i];
		
	return(new_img);
}




template<class T> nPhysImageF<T>
nPhysImageF<T>::operator/ (const nPhysImageF<T> &other) const {

	if ( (width != other.width) || (height != other.height) )
		return *this;
	
	nPhysImageF<T> new_img;
	
    new_img.set_origin(prop.at("origin"));
    new_img.set_scale(prop.at("scale"));
    for (const char *key : {"scale_poly_x","scale_poly_y"}) if (prop.count(key)) new_img.prop[key]=prop.at(key); // same pixels
    new_img.resize(width, height);
    // new_img.setName("("+prop.at("phys_name").get_str()+")/("+other.prop.at("phys_name").get_str()+")");
    new_img.setHistory("divide", {*this, other});
	new_img.setShortName("Divide");
	
    for (unsigned int i=0; i<height*width; i++)
		new_img.Timg_buffer[i] = Timg_buffer[i] / other.Timg_buffer[i];
		
	return(new_img);
}



template<class T> inline T nPhysImageF<T>::get_min() {
	return Tminimum_value;
}

template<class T> inline T nPhysImageF<T>::get_max() {
	return Tmaximum_value;
}

template<class T> inline bidimvec<T> nPhysImageF<T>::get_min_max() {
	return bidimvec<T>(get_min(),get_max());
}



using physC = nPhysImageF<mcomplex>;

using physD = nPhysImageF<double>;

using nMapD = std::map<std::string, physD >;





#endif
