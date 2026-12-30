/*
 *
 *    Copyright (C) 2013 Alessandro Flacco, Tommaso Vinci All Rights Reserved
 *
 *    This file is part of nPhysImage library.
 *
 *    nPhysImage is free software: you can redistribute it and/or modify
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
#include <cstdlib>
#include "nPhysWave.h"
#include <algorithm>

#include "unwrap/unwrap.h"

/*! \addtogroup nPhysWave
 * @{
 */

// sub-step position of the maximum of the filter response, in steps of the scan from the best filter: the vertex of
// the parabola through the responses |z|^2 of the previous filter (ym), the best one (y0) and the next one (yp), on
// their log (the filter is a gaussian in frequency: the log of its response to clean fringes is a parabola).
// 0 if a response is missing (<=0: the best filter is at an end of the scan) or without a maximum; within +-0.5
// (further, a neighbour would have been the best)
static double wavelet_parabolic_offset(double ym, double y0, double yp) {
    if (ym<=0 || y0<=0 || yp<=0) return 0;
    ym=log(ym);
    y0=log(y0);
    yp=log(yp);
    double den=ym-2*y0+yp;
    if (den>=0) return 0;
    return std::clamp(0.5*(ym-yp)/den,-0.5,0.5);
}

// the lambda values of the scan: linear, or geometric (wavelet_params::log_lambda)
static bool wavelet_log_lambda(const physWave::wavelet_params &params) {
    return params.log_lambda && params.n_lambdas>1 && params.init_lambda>0 && params.end_lambda>0;
}
static std::vector<double> wavelet_lambdas(const physWave::wavelet_params &params) {
    std::vector<double> lambdas(params.n_lambdas);
    if (params.n_lambdas==1) {
        lambdas[0]=0.5*(params.end_lambda+params.init_lambda);
    } else if (wavelet_log_lambda(params)) {
        for (size_t n=0; n<params.n_lambdas; n++)
            lambdas[n] = params.init_lambda*pow(params.end_lambda/params.init_lambda, n/(double)(params.n_lambdas-1));
    } else {
        for (size_t n=0; n<params.n_lambdas; n++)
            lambdas[n] = params.init_lambda + n*(params.end_lambda-params.init_lambda)/(params.n_lambdas-1);
    }
    return lambdas;
}
// lambda of the grid value lam moved by offset steps (the parabolic refinement): a step is a ratio for a geometric scan
static double wavelet_lambda_step(const physWave::wavelet_params &params, const std::vector<double> &lambdas, double lam, double offset) {
    if (lambdas.size()<2) return lam;
    if (wavelet_log_lambda(params)) return lam*pow(lambdas.back()/lambdas.front(), offset/(lambdas.size()-1));
    return lam + offset*(lambdas.back()-lambdas.front())/(lambdas.size()-1);
}

// the FFT spreads a single NaN over the whole image: fill the non finite pixels (Laplace) on a copy of the data.
// Returns false if there is no finite pixel at all
static bool wavelet_finite_input(physD &data, physD &fdata) {
    fdata=data;
    std::vector<vec2i> holes;
    for (size_t j=0; j<data.getH(); j++) {
        for (size_t i=0; i<data.getW(); i++) {
            if (!std::isfinite(data.point(i,j))) holes.push_back(vec2i(i,j));
        }
    }
    if (holes.size()==data.getSurf()) return false;
    if (holes.size()>0) physMath::laplace_fill(fdata,holes);
    return true;
}

// half width (1/e) of the analysis window in pixels, the largest of the scan: damp*lambda across the fringes,
// thick along them
static double wavelet_window(const physWave::wavelet_params &params) {
    double lambda_max=std::max(params.init_lambda,params.end_lambda);
    return std::max(params.damp*lambda_max, params.thick);
}

// smallest size >= n with only the factors 2, 3 and 5: measured with FFTW, the cost per point is the same as for a
// power of 2 (which would need up to 2x more points per side), while a factor 7 is 1.6x slower per point
// (360 = 2^3 3^2 5 is faster than 350 = 2 5^2 7) and a large prime factor 2-3x slower
static int wavelet_fft_size(int n) {
    int best=1;
    while (best<n) best*=2;
    for (long p5=1; p5<=best; p5*=5) {
        for (long p35=p5; p35<=best; p35*=3) {
            long v=p35;
            while (v<n) v*=2;
            if (v<best) best=v;
        }
    }
    return best;
}

// the FFT is periodic: without padding the opposite borders touched. Padded by 2 windows on each side (the window
// is down to exp(-4) at the image), to a size with factors 2,3,5 (fast for FFTW, see wavelet_fft_size), filled
// with the mean of the image
static physD wavelet_pad(physD &fdata, double window, vec2i &offset) {
    const int W=fdata.getW(), H=fdata.getH();
    const int pad=(int)std::ceil(2.0*window);
    vec2i newSize(wavelet_fft_size(W+2*pad), wavelet_fft_size(H+2*pad));
    offset=vec2i((newSize.x()-W)/2, (newSize.y()-H)/2);
    const double mean=fdata.sum()/fdata.getSurf();
    physD padded(newSize.x(), newSize.y(), mean);
    padded.set_origin(fdata.get_origin()+offset);
    // (the border pixels extended along the normal and faded to the mean: for oblique fringes they make false
    // fringes in the padding, which biased the phase near the borders and even inside, 10x worse than the plain
    // mean in the tests: the step to the mean has a broad spectrum, weak at the carrier)
    // the mean outside the image
#pragma omp parallel for
    for (int j=0; j<H; j++) {
        for (int i=0; i<W; i++) {
            padded.set(i+offset.x(),j+offset.y(),fdata.point(i,j));
        }
    }
    DEBUG("wavelet padding " << W << "x" << H << " -> " << newSize.x() << "x" << newSize.y() << " (window " << window << ")");
    return padded;
}

void physWave::phys_wavelet_field_2D_morlet(wavelet_params &params)
{
    DEBUG(5,"start");


    physD fdata;
    if (params.data && (params.n_angles > 0) && (params.n_lambdas > 0) && (params.data->getSurf() != 0) && wavelet_finite_input(*params.data, fdata)) {

        params.olist.clear();

        // computed on the padded image, the results cropped back to the image at the end
        const unsigned int dx0=params.data->getW();
        const unsigned int dy0=params.data->getH();
        vec2i offset;
        fdata=wavelet_pad(fdata, wavelet_window(params), offset);
        unsigned int dx=fdata.getW();
        unsigned int dy=fdata.getH();

        unsigned int surf=dx*dy;

        std::vector<int> xx(dx), yy(dy);

        physC zz_morlet("zz_morlet");

        zz_morlet.resize(dx,dy);

        auto qmap     = std::make_unique<physD>(dx, dy, 0.0, "quality");
        auto wphase   = std::make_unique<physD>(dx, dy, 0.0, "phase_2pi");
        auto lambda   = std::make_unique<physD>(dx, dy, 0.0, "lambda");
        auto angle    = std::make_unique<physD>(dx, dy, 0.0, "angle");
        auto intensity= std::make_unique<physD>(dx, dy, 0.0, "intensity");


        std::vector<double> angles(params.n_angles), lambdas(params.n_lambdas);
        if (params.n_angles==1) {
            angles[0]=0.5*(params.end_angle+params.init_angle);
        } else {
            for (size_t nangle=0; nangle<params.n_angles; nangle++)
                angles[nangle] = params.init_angle + nangle*(params.end_angle-params.init_angle)/(params.n_angles-1);
        }
        lambdas=wavelet_lambdas(params);

        params.iter=0;
        *params.iter_ptr=0;


        fftw_complex *t = fftw_alloc_complex(surf);
        fftw_complex *Ft = fftw_alloc_complex(surf);
        fftw_complex *Ftmorlet = fftw_alloc_complex(surf);

        fftw_plan plan_fwd = fftw_plan_dft_2d(dy, dx, t, Ft, FFTW_FORWARD, FFTW_ESTIMATE);
        size_t n_filters = params.n_angles*params.n_lambdas;
        // fftw_plan plan_bwd = fftw_plan_dft_2d(dy, dx, t, Ftmorlet, FFTW_BACKWARD, n_filters >= 16 ? FFTW_MEASURE : FFTW_ESTIMATE);
        // FFTW_MEASURE chooses the algorithm by timing it, in each process: with the threads of FFTW the choice
        // changes from a run to another, and its rounding with it (1e-16..1e-8). The unwrap turns these into jumps of
        // whole fringes on some pixels: the same images and values gave different phases. FFTW_ESTIMATE is always
        // the same plan
        // (the environment variable NEUTRINO_FFTW_MEASURE gives the old choice back, e.g. to compare)
        static const bool measure = std::getenv("NEUTRINO_FFTW_MEASURE")!=nullptr;
        fftw_plan plan_bwd = fftw_plan_dft_2d(dy, dx, t, Ftmorlet, FFTW_BACKWARD, (measure && n_filters >= 16) ? FFTW_MEASURE : FFTW_ESTIMATE);

#pragma omp parallel for
        for (size_t i = 0; i < surf; i++) {
            // t[i][0] = params.data->Timg_buffer[i];
            t[i][0] = fdata.Timg_buffer[i];
            t[i][1] = 0;
        }

        fftw_execute(plan_fwd);

        double damp_norm=params.damp*M_PI;
        // Morlet admissibility: subtract kappa*exp(-(damp_norm*xr*lambda_norm)^2) so the filter is zero at zero frequency
        // (otherwise the background leaks into the fringes for small damp). Normalized to keep gain 1 at the carrier
        double kappa = damp_norm>0 ? exp(-damp_norm*damp_norm) : 0;
        double norm_adm = 1.0/(1.0-kappa*kappa);
        // the filter is a narrow gaussian around the carrier: where all its exponents are below this limit
        // |gauss| < exp(-50) = 2e-22 (well below the double precision of the peak, 1) and it is set to 0
        // without computing the three exp
        double log_negligible = -50.0 - log(norm_adm);
        double log_kappa = damp_norm>0 ? -damp_norm*damp_norm : -std::numeric_limits<double>::infinity();

        // Refinement of the lambda and angle maps (between the values of the scan).
        // The scan is a grid of filters (lambda index i, angle index j): each pixel keeps the filter of largest
        // response |z|^2, the best one (bestL, bestA). Its lambda and angle are then refined with a parabola through
        // the responses of the best filter and of its neighbours in the grid (wavelet_parabolic_offset): along lambda
        // (i-1, i+1) and along angle (j-1, j+1), separately. To fit it each pixel needs these four responses:
        // - before the best (i-1 or j-1): computed earlier in the scan. When a filter becomes the best they are
        //   copied from lastResp, the most recent response of each filter of the inner loop.
        // - after the best (i+1 or j+1): computed later. Stored when computed, if the pixel's best is still the
        //   filter just before them.
        // A new best resets the four. -1: no response (the best is at an end of the scan): no refinement there.
        // The scan is two loops, the inner one on the shorter axis (angles or lambdas), so that lastResp keeps only
        // one response per inner index: for inner index n, lastResp holds the current outer row up to n and the
        // previous outer row after n, which is enough for the two neighbours before the best.
        bool anglesInner = angles.size() <= lambdas.size();
        size_t nInner = anglesInner ? angles.size() : lambdas.size();
        size_t nOuter = anglesInner ? lambdas.size() : angles.size();
        auto innerIdx = [&](size_t il, size_t ia) { return anglesInner ? ia : il; }; // index of the filter (il, ia) in the inner loop
        std::vector<float> lastResp(nInner*surf, -1); // [inner index * surf + pixel]
        // responses of the neighbours of the best filter of each pixel
        std::vector<float> respLambdaPrev(surf, -1), respLambdaNext(surf, -1); // filters (i-1, j) and (i+1, j)
        std::vector<float> respAnglePrev(surf, -1), respAngleNext(surf, -1);   // filters (i, j-1) and (i, j+1)
        std::vector<int> bestL(surf,-1), bestA(surf,-1); // indices of the best filter of each pixel

        for (size_t o=0; o<nOuter; o++) {
            for (size_t n=0; n<nInner; n++) {
                size_t i = anglesInner ? o : n; // lambda index
                size_t j = anglesInner ? n : o; // angle index

                if (!phys_progress_step(*params.iter_ptr)) {
                    DEBUG("Aborting");
                    break;
                }
                if (params.iter_ptr!=&params.iter) params.iter++;
                DEBUG(11,(100.*params.iter)/(angles.size()*lambdas.size())<<" lam "<<lambdas[i]<<", ang "<<angles[j]);
                double angle_rad=angles[j]*_phys_deg;
                double cr = cos(angle_rad);
                double sr = sin(angle_rad);

                // double thick_norm=thickness[l]*M_PI/sqrt(pow(sr*dx,2)+pow(cr*dy,2));
                // double lambda_norm=lambdas[i]/sqrt(pow(cr*dx,2)+pow(sr*dy,2));
                // the filter is built on true spatial frequencies (cycles/px) before rotating:
                // rotating the FFT indices directly misses the carrier on non-square images (unless angle is 0 or 90)
                double thick_norm=params.thick*M_PI;
                double lambda_norm=lambdas[i];

#pragma omp parallel for
                for (unsigned int y=0;y<dy;y++) {
                    int yy=(y+(dy+1)/2)%dy-(dy+1)/2;
                    double fy = yy/(double)dy;
                    for (unsigned int x=0;x<dx;x++) {
                        size_t k=(size_t)y*dx+x;
                        int xx=(x+(dx+1)/2)%dx-(dx+1)/2;
                        double fx = xx/(double)dx;
                        double xr = fx*cr - fy*sr; //rotate
                        double yr = fx*sr + fy*cr;

                        double e_x = -pow(damp_norm*(xr*lambda_norm-1.0), 2.);
                        double e_y = -pow(yr*thick_norm, 2.);
                        double e_k = -pow(damp_norm*xr*lambda_norm, 2.); // admissibility term

                        double gauss = 0;
                        // |gauss| <= norm_adm*max(exp(e_x),kappa*exp(e_k))*exp(e_y)
                        if (e_y > log_negligible && (e_x > log_negligible || e_k+log_kappa > log_negligible)) {
                            gauss = norm_adm*(exp(e_x)-kappa*exp(e_k))*exp(e_y);
                        }

                        t[k][0]=Ft[k][0]*gauss;
                        t[k][1]=Ft[k][1]*gauss;
                    }
                }

                fftw_execute(plan_bwd);

                // decision: the best filter of each pixel, and the responses of its neighbours
#pragma omp parallel for
                for (size_t k=0; k<surf; k++) {
                    double resp=pow(Ftmorlet[k][0],2)+pow(Ftmorlet[k][1],2);
                    // this filter is the neighbour after the best one (computed after it)
                    if (bestA[k]==(int)j && bestL[k]+1==(int)i) respLambdaNext[k]=resp;
                    if (bestL[k]==(int)i && bestA[k]+1==(int)j) respAngleNext[k]=resp;
                    if (resp > qmap->Timg_buffer[k]) { // a new best filter
                        qmap->Timg_buffer[k] = resp;
                        wphase->Timg_buffer[k] = atan2(Ftmorlet[k][1], Ftmorlet[k][0]);
                        lambda->Timg_buffer[k] = lambdas[i];
                        angle->Timg_buffer[k] = angles[j];
                        bestL[k]=i;
                        bestA[k]=j;
                        // its neighbours before it (already computed), the ones after it are still to come
                        respLambdaPrev[k] = i>0 ? lastResp[innerIdx(i-1,j)*surf+k] : -1;
                        respAnglePrev[k]  = j>0 ? lastResp[innerIdx(i,j-1)*surf+k] : -1;
                        respLambdaNext[k] = -1;
                        respAngleNext[k]  = -1;
                    }
                    lastResp[n*surf+k]=resp;
                }

            }
            //! todo: this is awful: add exception?
            if ((*params.iter_ptr)==-1) {
                DEBUG("aborting");
                break;
            }
        }

        fftw_free(t);
        fftw_free(Ft);
        fftw_free(Ftmorlet);
        fftw_destroy_plan(plan_fwd);
        fftw_destroy_plan(plan_bwd);

        if ((*params.iter_ptr)!=-1) {

            double dAngle = angles.size()>1 ? (angles.back()-angles.front())/(angles.size()-1) : 0;

#pragma omp parallel for
            // for (size_t k=0; k<params.data->getSurf(); k++) {
            for (size_t k=0; k<surf; k++) { // padded
                // refinement: the maximum of the parabola through the best filter and its neighbours, in steps of the
                // scan (within +-0.5; 0 at the ends of the scan). A step of lambda is a ratio for a geometric scan
                const double offsetLambda=wavelet_parabolic_offset(respLambdaPrev[k], qmap->Timg_buffer[k], respLambdaNext[k]);
                const double offsetAngle =wavelet_parabolic_offset(respAnglePrev[k],  qmap->Timg_buffer[k], respAngleNext[k]);
                lambda->Timg_buffer[k] = wavelet_lambda_step(params, lambdas, lambda->Timg_buffer[k], offsetLambda);
                angle->Timg_buffer[k] += dAngle*offsetAngle;
                qmap->Timg_buffer[k]=sqrt(qmap->Timg_buffer[k])/surf;
                // intensity->Timg_buffer[k] = params.data->Timg_buffer[k] - 2.0 * qmap->Timg_buffer[k]*cos(wphase->Timg_buffer[k]);
                intensity->Timg_buffer[k] = fdata.Timg_buffer[k] - 2.0 * qmap->Timg_buffer[k]*cos(wphase->Timg_buffer[k]); // NaN would spread in the blur
                wphase->Timg_buffer[k]/=2*M_PI;
            }

            // the subtraction leaves ~1% of the fringes (phase and contrast errors): the blur cleans them and the
            // noise. sigma = smallest lambda/2 (the carrier of lambda_min damped to < 1%): a larger sigma (e.g.
            // lambda_max/2) is no better than blurring the data itself and smooths the real structure of the intensity
            physMath::phys_fast_gaussian_blur(*intensity,std::min(params.init_lambda,params.end_lambda)/2.0);

            // fringe visibility (Imax-Imin)/(Imax+Imin)
            auto visibility = std::make_unique<physD>(dx, dy, 0.0, "visibility");
#pragma omp parallel for
            for (size_t k=0; k<surf; k++) {
                visibility->Timg_buffer[k] = intensity->Timg_buffer[k]>0 ? 2.0*qmap->Timg_buffer[k]/intensity->Timg_buffer[k] : std::numeric_limits<double>::quiet_NaN();
            }

            params.olist["visibility"] = std::move(visibility);
            params.olist["phase_2pi"] = std::move(wphase);
            params.olist["contrast"]  = std::move(qmap);
            params.olist["lambda"]    = std::move(lambda);
            params.olist["angle"]     = std::move(angle);
            params.olist["intensity"] = std::move(intensity);

            for(auto itr = params.olist.begin(); itr != params.olist.end(); ++itr) {
                *itr->second=itr->second->sub(offset.x(), offset.y(), dx0, dy0); // back to the image (without padding)
                itr->second->TscanBrightness();
                itr->second->set_origin(params.data->get_origin());
                itr->second->set_scale(params.data->get_scale());
                itr->second->setFromName(params.data->getFromName());
                // itr->second->setName(itr->first+ " "+params.data->getName());
                itr->second->setHistory("wavelet", {*params.data},
                    {{"output",itr->first}, {"lambda_min",params.init_lambda}, {"lambda_max",params.end_lambda},
                     {"lambdas",params.n_lambdas}, {"log_lambda",params.log_lambda ? "true" : "false"},
                     {"angle_min",params.init_angle}, {"angle_max",params.end_angle}, {"angles",params.n_angles},
                     {"thick",params.thick}, {"damp",params.damp}});
                itr->second->setShortName(itr->first);
#pragma omp parallel for
                for (size_t k=0; k<params.data->getSurf(); k++) {
                    if(!std::isfinite(params.data->Timg_buffer[k])){
                        itr->second->Timg_buffer[k]   = std::numeric_limits<double>::quiet_NaN();
                    }
                }
            }
        }

    }
    DEBUG("Out of here");
}

// ---------------------- thread transport functions ------------------------

void physWave::phys_wavelet_trasl_cpu(void *params, phys_progress &iter) {
    DEBUG("Enter here");
    ((wavelet_params *)params)->iter_ptr = &iter;
    physWave::phys_wavelet_field_2D_morlet(*((wavelet_params *)params));
}


// unwrap methods
void physWave::phys_phase_unwrap(physD &wphase, physD &quality, enum unwrap_strategy strategy, physD &uphase)
{
    uphase.resize(wphase.getW(), wphase.getH());
    if (wphase.getSurf()) {
        uphase.set_origin(wphase.get_origin());
        uphase.set_scale(wphase.get_scale());
        // uphase.setName("Unwrap "+wphase.getName());
        uphase.setFromName(wphase.getFromName());
        static const char *strategyNames[]={"goldstein","quality","simple_hv","simple_vh","miguel","miguel_quality"};
        const int st=static_cast<int>(strategy);
        uphase.setHistory("unwrap", {wphase, quality}, {{"method", st>=0 && st<6 ? strategyNames[st] : "?"}});

        switch (strategy) {
            case SIMPLE_HV : // rows, then the columns starting from the unwrapped first row
                unwrap::simple_h(wphase, uphase);
                unwrap::simple_v(wphase, uphase, true);
                break;

            case SIMPLE_VH :
                unwrap::simple_v(wphase, uphase);
                unwrap::simple_h(wphase, uphase, true);
                break;

            case GOLDSTEIN : // quality: order of the flood fill, <=0 are cuts (barrier)
                unwrap::goldstein(wphase, uphase, quality);
                break;

            case QUALITY :
                unwrap::quality(wphase, uphase, quality);
                break;

            case MIGUEL :
                unwrap::miguel(wphase, uphase);
                break;

            case MIGUEL_QUALITY :
                unwrap::miguel_quality(wphase, uphase, quality);
                break;

        }
        DEBUG("here");
        uphase.TscanBrightness();
    }
}

// the wavelet model is data = intensity + 2 contrast cos(phase): with the intensity it rebuilds the data,
// without it the fringes are drawn on a background 2 contrast
physD physWave::phys_synthetic_interferogram (physD *phase_over_2pi, physD *quality, physD *intensity){
    physD synthetic;
    if (phase_over_2pi && quality) {
        if (phase_over_2pi->getW()==quality->getW() && phase_over_2pi->getH()==quality->getH()) {
            if (intensity && (intensity->getW()!=phase_over_2pi->getW() || intensity->getH()!=phase_over_2pi->getH())) intensity=nullptr;
            synthetic.resize(phase_over_2pi->getW(),phase_over_2pi->getH());
#pragma omp parallel for
            for (size_t ii=0; ii<phase_over_2pi->getSurf(); ii++) {
                // synthetic.set(ii,M_PI*quality->point(ii)*(1.0+cos(phase_over_2pi->point(ii)*2*M_PI)));
                double fringes=2.0*quality->point(ii)*cos(phase_over_2pi->point(ii)*2*M_PI);
                synthetic.set(ii, (intensity ? intensity->point(ii) : 2.0*quality->point(ii)) + fringes);
            }
            synthetic.prop=phase_over_2pi->prop;
            // synthetic.setName("synthetic("+phase_over_2pi->getName()+","+quality->getName()+")");
            std::vector<phys_history_input> inputs={*phase_over_2pi, *quality};
            if (intensity) inputs.emplace_back(*intensity);
            synthetic.setHistory("synthetic", inputs, {});
            synthetic.setShortName("synthetic");
            synthetic.TscanBrightness();
        }
    }
    return synthetic;
}

void
physWave::phys_subtract_carrier(physD &iphys, double alpha, double lambda)
{
    double kx = cos(alpha*_phys_deg)/lambda;
    double ky = -sin(alpha*_phys_deg)/lambda;

#pragma omp parallel for collapse(2)
    for (size_t ii=0; ii<iphys.getW(); ii++) {
        for (size_t jj=0; jj<iphys.getH(); jj++) {
            iphys.Timg_matrix[jj][ii] -= ii*kx + jj*ky;
        }
    }
    iphys.TscanBrightness();
}

vec2f lambda_angle (int imax, int jmax, int dx, int dy) {
    mcomplex freq(imax/((double)dx),jmax/((double)dy));
    return vec2f(1.0/freq.mod(),fmod(freq.arg()*180.0/M_PI,180.0));
}

//! this function returns the carrier vec2f(angle[deg],interfringe[px])
std::vector<vec2f>
physWave::phys_guess_carrier(physD &phys, double weight)
{
    std::vector<vec2f> retlist;
    size_t dx=phys.getW();
    size_t dy=phys.getH();

    int imax=0,jmax=0;

    if (dx!=0 && dy!=0) {
        fftw_complex *myData=fftw_alloc_complex(dy*(dx/2+1));
        fftw_plan plan=fftw_plan_dft_r2c_2d(dy,dx, phys.Timg_buffer, myData, FFTW_ESTIMATE);
        fftw_execute(plan);

        double valmax=0.0;
        std::vector<std::pair<vec2f,double>> my_vec;

        for (long unsigned int i=0; i<dx/2+1; i++) {
            for (long unsigned int j=0; j<dy; j++) {
                int j1=(dy/2+1)-(j+dy/2+1)%dy;
                double r=sqrt(i*i+j1*j1);
                int k=i+j*(dx/2+1);
                double val=pow(r,weight)*vec2f(myData[k][0],myData[k][1]).mod();
                if (val>valmax && (i>0||j>0)) {
                    valmax=val;
                    imax=i;
                    jmax=j1;
                    DEBUG(">>>" << i << " " << j << " " << j1 << " " << k << "  =  " << valmax);
                    my_vec.clear();
                    for (long unsigned int ii=i-1;ii<=i+1;ii++) {
                        DEBUG("here"<< j-1 << " " << j+1);
                        for (long unsigned int jj=j-1;jj<=j+1;jj++) {
                            DEBUG("here2");
                            int iiclean=(ii+dx/2+1)%(dx/2+1);
                            int jjclean=(jj+dy)%(dy);
                            int j1clean=(dy/2+1)-(jjclean+dy/2+1)%dy;
                            int kk=k=iiclean+jjclean*(dx/2+1);
                            double rclean=sqrt(iiclean*iiclean+j1clean*j1clean);
                            vec2f my_l_a=lambda_angle(iiclean,j1clean,dx,dy);
                            double my_weight=pow(rclean,weight)*vec2f(myData[kk][0],myData[kk][1]).mod();
                            DEBUG(my_l_a << " " << my_weight);
                            my_vec.emplace_back(my_l_a, my_weight);
                        }
                    }
                }
            }
        }
        DEBUG(dx << " " << dy << " " << dx/2+1 << " " << dy/2+1);
        vec2f a_l_mean(0,0);
        double sum_weights=0;
        for (auto &a: my_vec) {
            a_l_mean += a.first*a.second;
            sum_weights += a.second;
        }
        a_l_mean/=sum_weights;
        DEBUG(a_l_mean);

        fftw_free(myData);
        fftw_destroy_plan(plan);
    }

    if (imax!=0 || jmax!=0) {
        vec2f retCarrier=lambda_angle(imax,jmax,dx,dy);
        vec2f carr_m10=lambda_angle(imax-1,jmax,dx,dy);
        vec2f carr_p10=lambda_angle(imax+1,jmax,dx,dy);
        vec2f carr_0m1=lambda_angle(imax,jmax-1,dx,dy);
        vec2f carr_0p1=lambda_angle(imax,jmax+1,dx,dy);
        std::stringstream ss;
        ss << "carrier:" << retCarrier << "; i-" << carr_m10 << " i+" << carr_p10 << "; j-" << carr_0m1 << " j+" << carr_0p1 << std::endl;
        DEBUG("-------------------------");
        DEBUG(ss.str());
        DEBUG("-------------------------");
        retlist.push_back(retCarrier);
        retlist.push_back(carr_m10);
        retlist.push_back(carr_p10);
        retlist.push_back(carr_0m1);
        retlist.push_back(carr_0p1);
    }

    return retlist;
}

// --------------------------------------------------------------------- integral inversions --

void
physWave::phys_apply_inversion_gas(physD &invimage, double probe_wl, double res, double molar_refr)
{
    // TODO: accendere candelina al dio dei define che rendono il codice leggibile come 'sta ceppa di cazzo
    //double kappa = M_2_PI/probe_wl;
    double kappa = 2*M_PI/probe_wl;
    //double mult = _phys_avogadro / (3*kappa*kappa*molar_refr);
    double mult = _phys_avogadro / (3*molar_refr);
    for (size_t ii=0; ii<invimage.getSurf(); ii++) {
        double the_point = invimage.point(ii)/res;
        //invimage.set(ii, - mult * (the_point*the_point+2*kappa*the_point));
        invimage.set(ii, mult*(pow(the_point/kappa + 1,2.)-1) );
    }
    invimage.prop["unitsCB"]="m-3";
    invimage.TscanBrightness();
}

void
physWave::phys_apply_inversion_plasma(physD &invimage, double probe_wl, double res)
{
    double kappa = 2*M_PI/probe_wl; // unit: 1/m
    double mult = _phys_emass*_phys_vacuum_eps*_phys_cspeed*_phys_cspeed/(_phys_echarge*_phys_echarge); // unit: 1/m
    DEBUG(5,"resolution: "<< res << ", probe: " << probe_wl << ", mult: " << mult);
    for (size_t ii=0; ii<invimage.getSurf(); ii++) {
        double the_point = invimage.point(ii)/res;
//        invimage.set(ii, - mult * (the_point*the_point+2*kappa*the_point));
        invimage.set(ii, - mult * 2*kappa*the_point);
    }
    invimage.prop["unitsCB"]="m-3";
    invimage.TscanBrightness();
}

void
physWave::phys_apply_inversion_protons(physD &invimage, double energy, double res, double distance, double magnification)
{
    double mult = (2.0*_phys_vacuum_eps*magnification*energy)/(distance*res);
    physMath::phys_multiply(invimage,mult);
    invimage.set_scale(res*1e2,res*1e2);
    invimage.prop["unitsX"]="cm";
    invimage.prop["unitsY"]="cm";
    invimage.prop["unitsCB"]="C m-3";
}


//! General function for Abel inversion
// inversion of the two profiles of one axis point (each starts on the axis and goes to the image border, padded
// with its last value); symmetric: the average of the two sides over the length both have, written on both sides.
// With a noise table (uncertainty): the propagated σ in sigma_image and, not symmetric, |f− − f+|/2 in asym_image
template <class F, class N>
static void phys_invert_abel_point(physWave::abel_params &params, size_t ii, enum phys_direction sym_idx, enum phys_direction inv_idx,
                                   std::vector<double> &neg_buffer, std::vector<double> &pos_buffer, std::vector<double> &out_buffer, F invert_1D,
                                   const N *noise=nullptr)
{
    size_t integral_size = neg_buffer.size();
    unsigned int axe_point[2] = { (unsigned int) params.iaxis[ii].x(), (unsigned int) params.iaxis[ii].y() };

    size_t neg_len = params.iimage->get_Tvector(inv_idx, axe_point[sym_idx], axe_point[inv_idx], &neg_buffer[0], integral_size, PHYS_NEG);
    size_t pos_len = params.iimage->get_Tvector(inv_idx, axe_point[sym_idx], axe_point[inv_idx], &pos_buffer[0], integral_size, PHYS_POS);

    std::vector<double> sig;
    auto writeSigma=[&](size_t len, double factor, phys_way way) {
        sig.resize(integral_size);
        for (size_t j=0; j<integral_size; j++) sig[j]=sqrt(std::max(0.0, factor*noise->var(j, len)));
        params.sigma_image->set_Tvector(inv_idx, axe_point[sym_idx], axe_point[inv_idx], &sig[0], integral_size, way);
    };

    if (params.symmetric) {
        size_t len = std::min(neg_len, pos_len);
        for (size_t j=0; j<len; j++)
            neg_buffer[j] = 0.5*(neg_buffer[j]+pos_buffer[j]);
        for (size_t j=len; j<integral_size; j++)
            neg_buffer[j] = neg_buffer[len-1];	// boundary normalization
        invert_1D(neg_buffer, out_buffer);
        params.oimage->set_Tvector(inv_idx, axe_point[sym_idx], axe_point[inv_idx], &out_buffer[0], integral_size, PHYS_NEG);
        params.oimage->set_Tvector(inv_idx, axe_point[sym_idx], axe_point[inv_idx], &out_buffer[0], integral_size, PHYS_POS);
        if (noise) { // the average of the two sides: ½ (var + covariance of the sides)
            sig.resize(integral_size);
            for (size_t j=0; j<integral_size; j++)
                sig[j]=sqrt(std::max(0.0, 0.5*(noise->var(j, len)+noise->var_in*noise->crossSides(j, len, j, len))));
            params.sigma_image->set_Tvector(inv_idx, axe_point[sym_idx], axe_point[inv_idx], &sig[0], integral_size, PHYS_NEG);
            params.sigma_image->set_Tvector(inv_idx, axe_point[sym_idx], axe_point[inv_idx], &sig[0], integral_size, PHYS_POS);
        }
        return;
    }

    for (size_t j=neg_len; j<integral_size; j++)
        neg_buffer[j] = neg_buffer[neg_len-1];	// boundary normalization
    invert_1D(neg_buffer, out_buffer);
    double axis_val = 0.5*out_buffer[0];
    params.oimage->set_Tvector(inv_idx, axe_point[sym_idx], axe_point[inv_idx], &out_buffer[0], integral_size, PHYS_NEG);
    std::vector<double> neg_out;
    if (noise) neg_out=out_buffer;

    for (size_t j=pos_len; j<integral_size; j++)
        pos_buffer[j] = pos_buffer[pos_len-1];	// boundary normalization
    invert_1D(pos_buffer, out_buffer);
    axis_val += 0.5*out_buffer[0];
    params.oimage->set_Tvector(inv_idx, axe_point[sym_idx], axe_point[inv_idx], &out_buffer[0], integral_size, PHYS_POS);

    // set on axis value
    params.oimage->set(params.iaxis[ii].x(), params.iaxis[ii].y(), axis_val);

    if (noise) {
        writeSigma(neg_len, 1.0, PHYS_NEG);
        writeSigma(pos_len, 1.0, PHYS_POS);
        // on the axis the average of the two sides
        params.sigma_image->set(params.iaxis[ii].x(), params.iaxis[ii].y(),
                                0.5*sqrt(std::max(0.0, noise->var(0, neg_len)+noise->var(0, pos_len)+2*noise->var_in*noise->crossSides(0, neg_len, 0, pos_len))));
        // the two sides at the same distance, where both are measured
        const size_t both=std::min(neg_len, pos_len);
        std::vector<double> asym(integral_size, std::numeric_limits<double>::quiet_NaN());
        for (size_t j=0; j<both; j++) asym[j]=0.5*std::abs(neg_out[j]-out_buffer[j]);
        params.asym_image->set_Tvector(inv_idx, axe_point[sym_idx], axe_point[inv_idx], &asym[0], integral_size, PHYS_NEG);
        params.asym_image->set_Tvector(inv_idx, axe_point[sym_idx], axe_point[inv_idx], &asym[0], integral_size, PHYS_POS);
    }
}

// Hankel-Fourier Abel inversion: f(r) = 1/(2π) ∫_0^∞ F̂(q) J0(q r) q dq, with F̂(q) = 2 ∫_0^∞ F(y) cos(q y) dy
// (F even). The profile (n samples, the first on the axis) is padded with its last value to m = pad (n-1) + 1
// samples: the DCT-I of size m (FFTW REDFT00, trapezoid rule of F̂) gives F̂ on q_k = π k/(m-1). Without the
// padding the q step π/(n-1) is too coarse for a profile not much narrower than the window (2% error for a
// gaussian of σ = n/5, 0.1% with pad 4); the padding costs nothing to the result, F' = 0 beyond the border.
// The Hankel sum (trapezoid in q) is a product by the table lut[j m + k] = w_k Δq²/(2π) k J0(q_k j), Δq = π/(m-1).
namespace {
struct abelHF_table {
    size_t n=0, m=0;
    std::vector<double> lut;
    fftw_plan plan=nullptr;

    explicit abelHF_table(size_t size) : n(size) {
        if (n<2) return;
        // pad 4, less for very large profiles to keep the table (n m doubles) within 256 MB
        size_t pad = std::clamp<size_t>((size_t(1)<<25)/(n*n), 1, 4);
        m = pad*(n-1)+1;
        lut.resize(n*m);
        const double dq = M_PI/(m-1);
        const double norm = dq*dq/(2*M_PI);
#pragma omp parallel for
        for (size_t j=0; j<n; j++) {
            for (size_t k=0; k<m; k++) {
                double w = (k==m-1) ? 0.5 : 1.0;
                lut[j*m+k] = w*norm*k*gsl_sf_bessel_J0(dq*k*j);
            }
        }
        // planned once (not thread safe), executed by all the threads on their own buffers
        double *in = fftw_alloc_real(m), *out = fftw_alloc_real(m);
        plan = fftw_plan_r2r_1d(m, in, out, FFTW_REDFT00, FFTW_ESTIMATE);
        fftw_free(in);
        fftw_free(out);
    }
    ~abelHF_table() { if (plan) fftw_destroy_plan(plan); }

    // the matrix of invert (n x n, row-major): out_j = sum_k lut[j,k] spec_k, spec = REDFT00(buf), buf = in padded
    // with in[n-1]. REDFT00: spec_k = sum_i w_i buf_i cos(pi i k/(m-1)), w = 1 at the ends, 2 inside. So the
    // coefficient of buf_i is w_i sum_k r_k cos(pi i k/(m-1)) with r_k = lut[j,k] (r_0 = 0): from the REDFT00 of r,
    // h_i = r_0 + (-1)^i r_{m-1} + 2 sum_{0<k<m-1} r_k cos(...), sum_k r_k cos(...) = (h_i + r_0 + (-1)^i r_{m-1})/2.
    // The padding adds the coefficients of buf_i, i >= n-1, to in[n-1]
    std::vector<double> matrix() const {
        std::vector<double> M(n*n, 0.0);
        if (n<2) return M;
#pragma omp parallel
        {
            double *r = fftw_alloc_real(m), *hh = fftw_alloc_real(m);
#pragma omp for
            for (size_t j=0; j<n; j++) {
                r[0]=0;
                for (size_t k=1; k<m; k++) r[k]=lut[j*m+k];
                const double r0=r[0], rl=r[m-1];
                fftw_execute_r2r(plan, r, hh);
                double tail=0;
                for (size_t i=0; i<m; i++) {
                    const double sign=(i%2) ? -1.0 : 1.0;
                    const double w=(i==0 || i==m-1) ? 1.0 : 2.0;
                    const double c=w*0.5*(hh[i]+r0+sign*rl);
                    if (i<n-1) M[j*n+i]=c; else tail+=c;
                }
                M[j*n+n-1]=tail;
            }
            fftw_free(r);
            fftw_free(hh);
        }
        return M;
    }
    abelHF_table(const abelHF_table&) = delete;
    abelHF_table& operator=(const abelHF_table&) = delete;

    // in, out: n samples; buf, spec: m samples from fftw_alloc_real (same alignment as the plan)
    void invert(const std::vector<double> &in, std::vector<double> &out, double *buf, double *spec) const {
        std::fill(out.begin(), out.end(), 0.0);
        if (n<2) return;
        std::copy(in.begin(), in.begin()+n, buf);
        std::fill(buf+n, buf+m, in[n-1]);
        fftw_execute_r2r(plan, buf, spec);
        for (size_t j=0; j<n; j++) {
            const double *row = &lut[j*m];
            double sum = 0;
            for (size_t k=1; k<m; k++)
                sum += row[k]*spec[k];
            out[j] = sum;
        }
    }
};
// the matrix of phys_invert_abel_1D (n x n, row-major): f(R) = -1/pi sum_x (F[x+1]-F[x]) c_{R,x}, x >= R,
// c_{R,x} = log(a_{x+1}/a_x); the axis (4 f(1) - f(2))/3
std::vector<double> abel_plain_matrix(size_t n) {
    std::vector<double> M(n*n, 0.0);
#pragma omp parallel for
    for (size_t R=1; R<n; R++) {
        double a_prev=R;
        for (size_t x=R; x+1<n; x++) {
            const double a_next=(x+1.0)+sqrt(pow(x+1.0,2)-pow(R,2));
            const double c=log(a_next/a_prev)/M_PI;
            M[R*n+x+1]-=c;
            M[R*n+x]+=c;
            a_prev=a_next;
        }
    }
    for (size_t j=0; j<n; j++) {
        if (n>2) M[j]=(4.*M[n+j]-M[2*n+j])/3.;
        else if (n>1) M[j]=M[n+j];
    }
    return M;
}

// the variance of the inverted profile for the noise of the input: white noise of σ per pixel, or blurred by a
// gaussian of σ_b (separable): its covariance along the profile is σ² c ρ(d), with g the normalised gaussian,
// c = sum g² (the other direction) and ρ(d) = sum_y g(y) g(y+d). A side of measured length len is padded with its
// last value (the same noise): with L = len-1, a_j = M_ij (j < L), a_L = S_i(L) = sum_{j>=L} M_ij and
// var_i = σ² c (V_i(L) + 2 a_L sum_{d>=1} M_i,L-d ρ(d) + a_L² ρ(0)), V_i(L) = sum_{j,k<L} M_ij M_ik ρ(j-k), built
// incrementally in L (ρ is short): O(n² w) once, O(w) for each pixel of a profile
// The two sides of an axis point share the axis pixel and, blurred, their noise is correlated near the axis: sample
// j of one side and k of the other are j+k apart. The covariance of the results of the two sides is
// var_in sum_{j+k<=w} a_j a'_k ρ(j+k) (E, for sides longer than the blur), used for the symmetric average
// (covariance of the averaged samples ½(C(j-k)+C(j+k))) and for the axis value (the average of the two sides)
struct abel_noise_table {
    size_t N=0;
    std::vector<double> M, S, V, rho, E;
    double var_in=0;

    abel_noise_table(std::vector<double> &&matrix, size_t n, double sigma, double blur) : N(n), M(std::move(matrix)) {
        if (blur>0.05) {
            const int W=(int)std::ceil(4*blur);
            std::vector<double> g(2*W+1);
            double sum=0;
            for (int x=-W; x<=W; x++) sum+=(g[x+W]=exp(-0.5*x*x/(blur*blur)));
            double c=0;
            for (auto &v : g) { v/=sum; c+=v*v; }
            rho.assign(2*W+1, 0.0);
            for (int d=0; d<=2*W; d++)
                for (int y=0; y+d<=2*W; y++) rho[d]+=g[y]*g[y+d];
            var_in=sigma*sigma*c;
        } else {
            rho={1.0};
            var_in=sigma*sigma;
        }
        const size_t w=rho.size()-1;
        S.assign(N*N, 0.0);
        V.assign(N*N, 0.0);
#pragma omp parallel for
        for (size_t i=0; i<N; i++) {
            const double *m=&M[i*N];
            double acc=0;
            for (size_t k=N; k-- > 0; ) { acc+=m[k]; S[i*N+k]=acc; }
            double v=0;
            for (size_t L=0; L<N; L++) {
                V[i*N+L]=v; // sum over j,k < L
                double cross=0;
                for (size_t d=1; d<=w && d<=L; d++) cross+=m[L-d]*rho[d];
                v+=2*m[L]*cross+m[L]*m[L]*rho[0];
            }
        }
        E.assign(N, 0.0);
        for (size_t i=0; i<N; i++) E[i]=crossSides(i, N, i, N, true);
    }

    // a_j of row i for a side of measured length len: M_ij before the last sample, the padding folded on it
    double coef(size_t i, size_t len, size_t j) const {
        const size_t L=std::min(len,N)-1;
        return j<L ? M[i*N+j] : (j==L ? S[i*N+L] : 0.0);
    }

    // covariance (without var_in) of sample i of one side (length len) and sample k of the other (length len2)
    double crossSides(size_t i, size_t len, size_t k, size_t len2, bool build=false) const {
        const size_t w=rho.size()-1;
        if (!build && i==k && len>w+1 && len2>w+1) return E[i];
        double sum=0;
        for (size_t s=0; s<=w; s++) {
            for (size_t j=0; j<=s; j++) sum+=coef(i,len,j)*coef(k,len2,s-j)*rho[s];
        }
        return sum;
    }

    // variance of sample i of the inverted side of measured length len (len >= 1)
    double var(size_t i, size_t len) const {
        const size_t L=std::min(len,N)-1;
        const double *m=&M[i*N];
        const double a=S[i*N+L];
        double cross=0;
        for (size_t d=1; d<rho.size() && d<=L; d++) cross+=m[L-d]*rho[d];
        return var_in*(V[i*N+L]+2*a*cross+a*a*rho[0]);
    }
};

} // namespace

std::vector<double> physWave::phys_abel_matrix(size_t n, inversion_algo algo) {
    if (algo==ABEL_HF) {
        const abelHF_table table(n);
        return table.matrix();
    }
    return abel_plain_matrix(n);
}

double physWave::phys_abel_border_noise(physD &image, const std::vector<vec2i> &axis, phys_direction dir, double fraction) {
    const phys_direction sym_idx = dir==PHYS_Y ? PHYS_Y : PHYS_X;
    const phys_direction inv_idx = dir==PHYS_Y ? PHYS_X : PHYS_Y;
    const size_t size=image.getSizeByIndex(inv_idx);
    std::vector<double> buf(size);
    double sum=0;
    size_t count=0;
    for (auto &p : axis) {
        unsigned int axe[2]={(unsigned int)p.x(), (unsigned int)p.y()};
        for (phys_way way : {PHYS_NEG, PHYS_POS}) {
            const size_t len=image.get_Tvector(inv_idx, axe[sym_idx], axe[inv_idx], &buf[0], size, way);
            const size_t k=std::min(len, std::max<size_t>(5, size_t(fraction*len)));
            for (size_t j=len-k; j+1<len; j++) {
                const double d=buf[j+1]-buf[j];
                if (std::isfinite(d)) { sum+=d*d; count++; }
            }
        }
    }
    return count ? sqrt(0.5*sum/count) : 0.0;
}

void physWave::phys_invert_abel(abel_params &params)
{

    if (params.iimage->getSurf() == 0) {
        return;
    }

    params.oimage = std::make_unique<physD>(params.iimage->getW(), params.iimage->getH(), 0.0, "Inverted");
    params.oimage->set_origin(params.iimage->get_origin());
    params.oimage->set_scale(params.iimage->get_scale());

    // 1. set direction indexes
    enum phys_direction sym_idx, inv_idx;
    switch (params.idir) {
        case PHYS_Y:
            sym_idx = PHYS_Y; // y
            inv_idx = PHYS_X; // x
            break;

        case PHYS_X:
        default:
            sym_idx = PHYS_X; // x
            inv_idx = PHYS_Y; // y
            break;
    }

    size_t integral_size = params.iimage->getSizeByIndex(inv_idx);

    params.sigma_image.reset();
    params.asym_image.reset();
    // the noise table: n² doubles three times (S, V and M), limited to profiles of 4096 samples (400 MB)
    const bool uncertainty = params.uncertainty && integral_size>=2 && integral_size<=4096;
    if (uncertainty) {
        const double nan=std::numeric_limits<double>::quiet_NaN();
        params.sigma_image = std::make_unique<physD>(params.iimage->getW(), params.iimage->getH(), nan, "sigma");
        params.sigma_image->set_origin(params.iimage->get_origin());
        params.sigma_image->set_scale(params.iimage->get_scale());
        if (!params.symmetric) {
            params.asym_image = std::make_unique<physD>(params.iimage->getW(), params.iimage->getH(), nan, "asymmetry");
            params.asym_image->set_origin(params.iimage->get_origin());
            params.asym_image->set_scale(params.iimage->get_scale());
        }
    }
    std::unique_ptr<abel_noise_table> noise;
    if (uncertainty) {
        noise = std::make_unique<abel_noise_table>(phys_abel_matrix(integral_size, params.ialgo), integral_size, params.noise_sigma, params.noise_blur);
    }

    *params.iter_ptr = 0;
    // 2. switch on algo

    if (params.ialgo == ABEL) {
        DEBUG(1, "Plain ABEL inversion" << (params.symmetric ? " (symmetric)" : ""));
#pragma omp parallel for shared (params)
        for (size_t ii = 0; ii<params.iaxis.size(); ii++) {
            if (phys_progress_step(*params.iter_ptr)) {
                std::vector<double> neg_buffer(integral_size), pos_buffer(integral_size), out_buffer(integral_size);
                phys_invert_abel_point(params, ii, sym_idx, inv_idx, neg_buffer, pos_buffer, out_buffer,
                                       [](std::vector<double> &in, std::vector<double> &out) { phys_invert_abel_1D(in, out); },
                                       noise.get());
            }
        }

        // params.oimage->setName(std::string("ABEL ")+params.oimage->getName());
        params.oimage->setHistory("abel", {*params.oimage}, {{"symmetric",params.symmetric ? "true" : "false"}});
        params.oimage->setShortName("ABEL");

    } else if (params.ialgo == ABEL_HF) {

        DEBUG(1, "Hankel-Fourier implementation of ABEL inversion" << (params.symmetric ? " (symmetric)" : ""));
        const abelHF_table table(integral_size);

#pragma omp parallel shared (params)
        {
            std::vector<double> neg_buffer(integral_size), pos_buffer(integral_size), out_buffer(integral_size);
            double *buf = fftw_alloc_real(std::max<size_t>(table.m,1));
            double *spec = fftw_alloc_real(std::max<size_t>(table.m,1));

#pragma omp for
            for (size_t ii = 0; ii<params.iaxis.size(); ii++) {
                if (phys_progress_step(*params.iter_ptr)) {
                    phys_invert_abel_point(params, ii, sym_idx, inv_idx, neg_buffer, pos_buffer, out_buffer,
                                           [&](std::vector<double> &in, std::vector<double> &out) {
                                               table.invert(in, out, buf, spec);
                                           }, noise.get());
                }
            }

            fftw_free(buf);
            fftw_free(spec);
        }

        // params.oimage->setName(std::string("ABEL-HF ")+params.oimage->getName());
        params.oimage->setHistory("abel_hf", {*params.oimage}, {{"symmetric",params.symmetric ? "true" : "false"}});
        params.oimage->setShortName("ABEL-HF");
    } else {
        DEBUG(1, "Unknown inversion type: "<<(int)params.ialgo);
    }

    params.oimage->TscanBrightness();
    if (params.sigma_image) params.sigma_image->TscanBrightness();
    if (params.asym_image) params.asym_image->TscanBrightness();

    DEBUG(params.iter_ptr->load());
}



/*!
 * @}
 */
