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
// the uncertainty of the Abel inversions: the matrix is the inversion, the propagated σ matches a Monte Carlo, the noise at the border
#include <cstdio>
#include <cmath>
#include <random>
#include "nPhysWave.h"
#include "nPhysMaths.h"
#include "nTest.h"
using namespace nTest;
using namespace physWave;

// image W x H, horizontal axis at row ya for all columns
static void run(abel_params &p, physD &img, int ya, inversion_algo algo, bool sym, double sigma, double blur) {
    p.iimage=&img; p.iaxis.clear();
    for (size_t x=0;x<img.getW();x++) p.iaxis.push_back(vec2i(x,ya));
    p.idir=PHYS_X; p.ialgo=algo; p.iphysics=ABEL_NONE; p.symmetric=sym;
    p.iter_ptr=&p.iter;
    p.uncertainty=true; p.noise_sigma=sigma; p.noise_blur=blur;
    phys_invert_abel(p);
}

int main() {
    std::mt19937 gen(1); std::normal_distribution<double> nd(0,1);
    // 1. the matrix reproduces the inversion (profiles of exactly n: no padding)
    for (auto algo : {ABEL, ABEL_HF}) {
        const int n=40; physD img(3, 2*n-1, 0.0, "t");
        for (size_t i=0;i<img.getSurf();i++) img.set(i, nd(gen)+5);
        abel_params p; run(p, img, n-1, algo, false, 1, 0);
        const int N=img.getH(); // the sides are padded to the size of the image
        auto M=phys_abel_matrix(N, algo);
        double maxd=0;
        for (int i=1;i<n;i++) { // pos side of column 1 (the axis pixel is the average of the sides)
            double f=0; for (int j=0;j<N;j++) f+=M[i*N+j]*img.point(1,n-1+std::min(j,n-1));
            maxd=std::max(maxd, std::abs(f-p.oimage->point(1,n-1+i)));
        }
        check(maxd<1e-9, std::string(algo==ABEL?"Abel":"Abel-HF")+": M F = inversion, max diff "+std::to_string(maxd));
    }
    // 2. Monte Carlo: pure noise, many columns; std of the result over columns vs the propagated sigma
    for (auto algo : {ABEL, ABEL_HF}) for (double blur : {0.0, 2.0}) for (bool sym : {false, true}) {
        const int W=4000, H=121, ya=40; // neg side 41 samples, pos side 81: padding on the short side
        physD img(W,H,0.0,"noise");
        for (size_t i=0;i<img.getSurf();i++) img.set(i, 0.7*nd(gen));
        if (blur>0) physMath::phys_fast_gaussian_blur(img, blur);
        abel_params p; run(p, img, ya, algo, sym, 0.7, blur);
        double worst=1; std::string where;
        for (int y : {ya-30, ya-20, ya-5, ya-1, ya, ya+1, ya+5, ya+20, ya+60}) {
            if (sym && std::abs(y-ya)>=40) continue; // beyond the shorter side: no average
            double s=0, s2=0; for (int x=0;x<W;x++) { double v=p.oimage->point(x,y); s+=v; s2+=v*v; }
            double sd=sqrt(s2/W-(s/W)*(s/W));
            double pred=p.sigma_image->point(W/2,y);
            double r=sd/pred; if (std::abs(r-1)>std::abs(worst-1)) { worst=r; where="y-ya="+std::to_string(y-ya)+" mc="+std::to_string(sd)+" pred="+std::to_string(pred); }
        }
        check(std::abs(worst-1)<0.07, std::string(algo==ABEL?"Abel":"Abel-HF")+" blur "+std::to_string(blur)+(sym?" symmetric":"")+": MC/predicted worst "+std::to_string(worst)+" ("+where+")");
    }
    // 3. border noise estimate on a smooth object plus white noise
    {
        const int W=300, H=201, ya=100; physD img(W,H,0.0,"obj");
        for (int y=0;y<H;y++) for (int x=0;x<W;x++) { double r=std::abs(y-ya); img.set(x,y, (r<50?2*sqrt(2500-r*r):0) + 0.3*x/W + 0.25*nd(gen)); }
        std::vector<vec2i> ax; for (int x=0;x<W;x++) ax.push_back(vec2i(x,ya));
        double s=phys_abel_border_noise(img, ax, PHYS_X);
        check(std::abs(s/0.25-1)<0.05, "border noise "+std::to_string(s)+" for 0.25");
    }
    done();
}
