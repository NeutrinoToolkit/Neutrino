/*
 *
 *    Copyright (C) 2013 Alessandro Flacco, Tommaso Vinci All Rights Reserved
 * 
 *    This file is part of nPhysImage library.
 *
 *    nPhysImage is free software: you can redistribute it and/or modndy
 *    it under the terms of the GNU Lesser General Public License as published by
 *    the Free Software Foundation, either version 3 of the License, or
 *    (at your option) any later version.
 *
 *    nPhysImage is distributed in the hope that it will be useful,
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
// functions for wavelet analysis
#include <iostream>
#include <cstring>

#include <gsl/gsl_vector.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_multifit.h>
#include <gsl/gsl_const_mksa.h>
#include <gsl/gsl_dht.h>
#include <gsl/gsl_sf_bessel.h>


#include <list>
#include <memory>

#include "nPhysImageF.h"
#include "nPhysMaths.h"
#include "mcomplex.h"
#include "bidimvec.h"

#ifndef nPhysWave_h_
#define nPhysWave_h_

namespace physWave {


enum unwrap_strategy {GOLDSTEIN, QUALITY, SIMPLE_HV, SIMPLE_VH, MIGUEL, MIGUEL_QUALITY};

class wavelet_params {
public:
    wavelet_params() :
    data(nullptr), iter(0), iter_ptr(&iter) {
        DEBUG("wavelet_params created");
    }
    
    physD *data;

	double init_angle;
	double end_angle;
	size_t n_angles;

    double init_lambda;
    double end_lambda;
    size_t n_lambdas;
    // lambda values spaced geometrically (constant relative step: the filter accepts a relative mismatch, about
    // 1/(pi damp)), otherwise linearly (the step was too coarse for the dense fringes of a wide range)
    bool log_lambda=false;

    double thick;

    double damp;



	phys_progress iter;
	phys_progress *iter_ptr;

    std::map<std::string, std::unique_ptr<physD>> olist;
};

void phys_wavelet_field_2D_morlet(wavelet_params &);

// traslation functions
void phys_wavelet_trasl_cpu(void *, phys_progress &);

// unwrap methods
void phys_phase_unwrap(nPhysImageF<double> &, nPhysImageF<double> &, enum unwrap_strategy, nPhysImageF<double>&);

// carrier subtraction
void phys_subtract_carrier (nPhysImageF<double> &, double, double);

// create a synthetic interferogram from phase and contrast (and intensity: intensity + 2 contrast cos(phase))
// nPhysImageF<double> phys_synthetic_interferogram (nPhysImageF<double> *, nPhysImageF<double> *);
nPhysImageF<double> phys_synthetic_interferogram (nPhysImageF<double> *, nPhysImageF<double> *, nPhysImageF<double> * =nullptr);

std::vector<vec2f> phys_guess_carrier(nPhysImageF<double> &, double=1.0);

// integral inversions

// numerical approach for inversion
enum inversion_algo {ABEL = 10, ABEL_HF = 20};
enum inversion_physics { ABEL_GAS, ABEL_PLASMA, ABEL_NONE };
struct abel_params_str {
	abel_params_str()
        : iimage(nullptr), symmetric(false), iter_ptr(nullptr)
	{ }

    physD *iimage;
    std::unique_ptr<physD> oimage;
//     physD rimage;
    
    std::vector<vec2i> iaxis;
	phys_direction idir;
	inversion_algo ialgo;
	inversion_physics iphysics;

    bool symmetric;
	
	phys_progress iter;
	phys_progress *iter_ptr;

    // uncertainty (the inversion is linear: f = M F on each side, the noise is propagated exactly)
    bool uncertainty=false;
    double noise_sigma=0;   // σ of the noise of the input per pixel (in the units of the input as inverted)
    double noise_blur=0;    // σ [px] of the gaussian blur applied to the input: its noise is correlated
    std::unique_ptr<physD> sigma_image; // propagated σ of the result (NaN where not inverted)
    std::unique_ptr<physD> asym_image;  // |f− − f+|/2 of the two sides at the same distance (not symmetric)
};
typedef struct abel_params_str abel_params;

// main inversion function
void phys_invert_abel(abel_params &);

// the matrix of the 1D inversion of a profile of n samples (the first on the axis): out = M in, row-major M[i*n+j]
std::vector<double> phys_abel_matrix(size_t n, inversion_algo algo);

// σ of the noise of an image along the profiles of an axis (the parts of the profiles beyond the object): the
// outer fraction of each profile, from the differences of neighbouring pixels (a smooth background cancels)
double phys_abel_border_noise(physD &image, const std::vector<vec2i> &axis, phys_direction dir, double fraction=0.1);

// inline inversion maths
inline void phys_invert_abel_1D(std::vector<double> &ivec, std::vector<double> &ovec)
{

	size_t size=ivec.size();
	// FIRST element of *ptr MUST BE on symmetry axis

	if (size==0)
		return;

	// 0. init
	std::fill(ovec.begin(), ovec.end(), 0);

	// 1. f(R) = -1/pi int_R^inf F'(y)/sqrt(y^2-R^2) dy
	// F is linear between samples, so each interval is integrated exactly (singularity at y=R included):
	// int_k^{k+1} dy/sqrt(y^2-R^2) = log(a_{k+1}/a_k) with a_k = k+sqrt(k^2-R^2)
	for (size_t R_idx=1; R_idx<size; R_idx++) {
		double a_prev = R_idx;
		double sum = 0;
		for (size_t x_idx=R_idx; x_idx+1<size; x_idx++) {
			double a_next = (x_idx+1.0)+sqrt(pow(x_idx+1.0,2)-pow(R_idx,2));
			sum += (ivec[x_idx+1]-ivec[x_idx])*log(a_next/a_prev);
			a_prev = a_next;
		}
		ovec[R_idx] = -sum/M_PI;
	}

	// 2. axis: f is even in R, parabolic extrapolation f(0)=(4f(1)-f(2))/3
	if (size>2)
		ovec[0] = (4.*ovec[1]-ovec[2])/3.;
	else if (size>1)
		ovec[0] = ovec[1];

	return;
}

// old implementation: the trapezoid correction used func_x[R0_idx-1] (always 0), the [R,R+1/2] interval
// was skipped and the half index shift was recursive (smoothing): 5-9% error on a gaussian
// inline void phys_invert_abel_1D(std::vector<double> &ivec, std::vector<double> &ovec)
// {
//
// 	size_t size=ivec.size();
// 	// FIRST element of *ptr MUST BE on symmetry axis
// // 	double integral;
// 	int size_dy = size-1;
//
// 	if (size==0)
// 		return;
//
// 	// 0. init 
// 	//memset(ovec, 0, size*sizeof(sizeof(double))); ??????
// 	std::fill(ovec.begin(), ovec.end(), 0);
//
// 	// 1. dy - mind that this shifts the function to semi-integer indexes
// 	std::vector<double> dy(size_dy), func_x(size_dy);
// 	for (int i=0; i<size_dy; i++)
// 		dy[i] = (ivec[i+1] - ivec[i]);
// 		//dy[i] = 2.*__ifg_pi*(y[i+1] - y[i]); taken care of elsewhere
//
// 	// 2. integral
// 	int R0_idx = size-1; 			// considering R=0 for the first index
// 	for (int R_idx=0; R_idx<R0_idx; R_idx++) {		// looping on function
// 		std::fill(func_x.begin(), func_x.end(), 0);
// 		for (int x_idx = (R_idx)+1; x_idx < R0_idx; x_idx++) {
// 			func_x[R_idx] = 0.5*(dy[x_idx]+dy[x_idx-1])/sqrt(pow(x_idx-0.5,2) - pow(R_idx,2));
// 			ovec[R_idx] += func_x[R_idx];
// 		}
// 		// first index is R_idx, last index is (R0_idx-2): trapezioid integral correction
//
// 		ovec[R_idx] -= 0.5*(func_x[R_idx]+func_x[R0_idx-1]);
// 		ovec[R_idx] /= -M_PI;
//
// 	}
//
// 	// shift of half index on the right
// 	double prev_p = ovec[0];
// 	for (size_t ii=1; ii<size; ii++) {
// 		ovec[ii] = .5*(prev_p+ovec[ii]);
// 		prev_p = ovec[ii];
// 	}
// 	
// 	// zero axis
// 	ovec[0] = 0;
//
// 	return;
// }



// inversion physics
void phys_apply_inversion_plasma(nPhysImageF<double> &, double, double);
void phys_apply_inversion_gas(nPhysImageF<double> &, double, double, double);
void phys_apply_inversion_protons(nPhysImageF<double> &, double, double, double, double);

}

#endif
