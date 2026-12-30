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
#include "nPhysFormats.h"
#ifdef HAVE_LIBHDF5
#include "nPhysHdf5.h"
#endif
#include <memory>
#include "NaNStream.h"
#include "bidimvec.h"
#include "nPhysMaths.h"
#include <time.h>
#include <zlib.h>
#include <regex>

#ifdef HAVE_LIBCFITSIO
#include "fitsio.h"
#endif

#define CHUNK 0x4000
#define windowBits 15
#define ENABLE_ZLIB_GZIP 32
#define GZIP_ENCODING 16

physFormat::physDouble_txt::physDouble_txt(const char *ifilename)
    : physD(std::string(ifilename), PHYS_FILE)
{
    // rows of numbers separated by spaces or tabs; lines starting with # are comments, except the header written
    // by writeASC (origin, scale, units). The number of columns is the one of the first row (missing values are 0)
    std::ifstream ifile(ifilename);
    if (!ifile.good()) throw phys_fileerror(std::string("Cannot open ")+ifilename);
    std::vector<std::vector<double>> rows;
    std::string tline;
    bool has_origin=false, has_scale=false;
    vec2f origin(0,0), scale(1,1);
    std::map<std::string,std::string> units;
    while (getline(ifile, tline)) {
        if (!tline.empty() && tline.back()=='\r') tline.pop_back(); // Windows line ends
        size_t first=tline.find_first_not_of(" \t");
        if (first==std::string::npos) continue; // blank
        if (tline[first]=='#') {
            std::stringstream hs(tline.substr(first+1));
            std::string key;
            hs >> key;
            double x, y;
            if (key=="origin" && (hs >> x >> y)) { origin=vec2f(x,y); has_origin=true; }
            else if (key=="scale" && (hs >> x >> y)) { scale=vec2f(x,y); has_scale=true; }
            else if (key=="unitsX" || key=="unitsY" || key=="unitsCB") {
                std::string val;
                getline(hs >> std::ws, val);
                units[key]=val;
            }
            continue;
        }
        std::stringstream sline(tline);
        std::string word;
        std::vector<double> row;
        while (sline >> word) row.push_back(strtod(word.c_str(),nullptr));
        rows.push_back(std::move(row));
    }
    const size_t ncols=rows.empty() ? 0 : rows.front().size();
    DEBUG(5,"file has "<<rows.size()<<" lines and "<<ncols<<" cols");
    resize(ncols, rows.size());
    for (size_t r=0; r<rows.size(); r++) {
        for (size_t c=0; c<ncols && c<rows[r].size(); c++) {
            set(c, r, rows[r][c]);
        }
    }
    if (has_origin) set_origin(origin);
    if (has_scale) set_scale(scale);
    for (auto &u : units) prop[u.first]=u.second;
    TscanBrightness();
}


physFormat::physDouble_asc::physDouble_asc(const char *ifilename)
    : physD(std::string(ifilename), PHYS_FILE)
{
    std::ifstream ifile(ifilename);
    // 1. get image statistics
    std::string tline;
    int nlines = 0, ncols = 0;
    while (getline (ifile, tline))
        nlines++;
    ifile.clear();
    ifile.seekg(0,std::ios::beg);

    getline (ifile, tline);
    std::stringstream ss(tline);

    while ((ss.tellg() < (int) ss.str().length()) && (ss.tellg() > -1)) {
        double readv;
        char ch;
        ss>>readv>>ch;
        ncols++;
    }

    DEBUG(5,"file has "<<nlines<<" lines and "<<ncols<<" cols");

    resize(ncols, nlines);

    // 2. read and save five
    ifile.clear();
    ifile.seekg(0, std::ios::beg);
    int row = 0, col = 0;
    char ch;
    while (getline(ifile, tline)) {
        std::stringstream sline(tline);
        while ((sline.tellg() < (int) sline.str().length()) && (sline.tellg() > -1)) {
            sline >> Timg_buffer[row*getW()+col] >> ch;
            col++;
        }
        col = 0;
        row++;
    }
    TscanBrightness();
}

physFormat::physInt_sif::physInt_sif(std::string ifilename)
    : nPhysImageF<int>(ifilename, PHYS_FILE)
{
    // Andor camera .sif file

    std::string temp_string;
    std::stringstream ss;
    int skiplines=0;

    std::ifstream ifile(ifilename.c_str(), std::ios::in | std::ios::binary);
    getline(ifile, temp_string);
    if ( temp_string.substr(0,5)!=std::string("Andor")) {
        WARNING("Does not start with Andor "<<ifilename);
        return;
    }

    // matrix informations on line 5
    for (size_t i=0; i<3; i++) {
        getline(ifile, temp_string);
        ss.str(""); ss.clear(); ss << std::setw(2) << std::setfill('0') << skiplines++;
        prop["sif-a-"+ss.str()]=temp_string;
    }
    getline(ifile, temp_string);
    ss.str(""); ss.clear(); ss << std::setw(2) << std::setfill('0') << skiplines++;
    prop["sif-b-"+ss.str()]=temp_string;

    int w, h;
    ss.str(temp_string);
    ss >> w;
    ss >> h;
    resize(w, h);

    getline(ifile, temp_string);
    ss.str(""); ss.clear(); ss << std::setw(2) << std::setfill('0') << skiplines++;
    prop["sif-c-"+ss.str()]=temp_string;

    getline(ifile, temp_string);
    ss.str(temp_string);

    int binary_header=0,useless=0;
    ss >> useless >> binary_header;
    DEBUG("unused value " << useless);
    std::vector<char> buf(binary_header);
    ifile.read(&buf[0], buf.size());


    /*
     * brought to you by some braindead @Andor's!
     *
     * 1. look for "Pixel number" (the first occurrence)
     * 2. look for a line with *a single* number on it (no indent)
     * 3. read the value and jump by the amount of lines!
     *
     * (thank you, Andor, thank you, I love this!)
     */

    temp_string.clear();
    std::string control_string="Pixel number";
    DEBUG(control_string.size());
    while ((!ifile.eof()) && (temp_string.substr(0,control_string.size()) != control_string)) {
        getline(ifile, temp_string);
        ss.str(""); ss.clear(); ss << std::setw(2) << std::setfill('0') << skiplines++;
        prop["sif-d-"+ss.str()]=temp_string;
    }

    temp_string.clear();
    unsigned int magic_number = 0; // usually 3 (lol)
    while (!ifile.eof()) {
        long int test_position = ifile.tellg();
        getline(ifile, temp_string);

        if (temp_string.size() > 10000) {
            temp_string.clear();
            ifile.seekg(test_position);
            WARNING("breaking sif loop");
            DEBUG("to praise the hindi god of love Kamadeva");
            break;
        }
        std::istringstream iss(temp_string);

        ss.str(""); ss.clear(); ss << std::setw(2) << std::setfill('0') << skiplines++;
        prop["sif-e-"+ss.str()]=temp_string;

        DEBUG(ss.str() << " " << temp_string.size());

        // most readable ever
        if ( !(iss >> std::noskipws >> magic_number).fail() && iss.eof() ) {
            prop["sif-magic_number"]=(int)magic_number;
            break;
        }
    }

    DEBUG("We are at byte "<< ifile.tellg());

    // jump magic lines
    DEBUG(5, "jump "<<magic_number<<" lines for the glory of Ra");
    for (size_t i=0; i<magic_number; i++) {
        getline(ifile, temp_string);
        std::istringstream iss(temp_string);
        ss.str(""); ss.clear(); ss << std::setw(2) << std::setfill('0') << skiplines++;
        prop["sif-f-"+ss.str()]=temp_string;
    }

    // consistency check

    int init_matrix = ifile.tellg();
    ifile.seekg(0, ifile.end);
    long int datacheck = (long int) ifile.tellg()-init_matrix-getSurf()*sizeof(float);

    if (ifile.eof() || ifile.fail()) {
        throw phys_fileerror("SIF: header parsing reached end of file "+ifilename);
    }

    if (datacheck < 0) {
        std::stringstream oss;
        oss<<ifilename << "\nFailed consistency check before SIF matrix read\n";
        oss<<"init_matrix: "<<init_matrix<<"\n";
        oss<<"end_file: "<<ifile.tellg()<<"\n";
        oss<<"matrix surface: "<<getSurf()<<"\n";
        oss<<"matrix size: "<<getSurf()*sizeof(float)<<"\n";

        //        property.dumper(std::cerr);

        throw phys_fileerror(oss.str());

    } else {
        // get data
        ifile.seekg(init_matrix);
        DEBUG(5,"size : "<<getW()<< " x " <<getH() << " + " << ifile.tellg() );
        ss.str(""); ss.clear();
        ss << getW()<< " x " <<getH() << " +" << init_matrix << " bytes";
        prop["sif-header"]=ss.str();
        std::vector<float> readb(getSurf());

        ifile.read((char*)(&readb[0]),getSurf()*sizeof(float));
        DEBUG(ifile.gcount());
        ifile.close();
        for (size_t i=0; i<getSurf(); i++) set(i,(int) readb[i]);

        TscanBrightness();
        DEBUG(get_min() << " " << get_max());

    }

}

physFormat::physShort_b16::physShort_b16(const char *ifilename)
    : nPhysImageF<short>(std::string(ifilename), PHYS_FILE)
{

    char *ptr = new char[3], tempch;
    char *readb=nullptr;
    char revision;

    int header_size=0; // cambia con la revision del file


    std::ifstream ifile(ifilename, std::ios::in | std::ios::binary);
    assert(ifile);

    ifile.read(ptr,3);

    //if ( string(ptr) != string("PCO") ) {
    if ( strncmp(ptr,"PCO",3) != 0 ) {
        WARNING("not a PCO file ["<<ptr<<"]");
        return;
    }

    // alla camWare succhiano i cazzi
    ifile.seekg(0x05,std::ios::beg);
    ifile.read(&revision,1);
    if (revision=='a') header_size=384;
    else if (revision=='b') header_size=512;


    // bpp (idiozia del formato: e' un carattere a 0x09)
    // altra idiozia: non capisco la specificazione di bpp in revision a: fisso a 2
    int bpp = 0;
    if (revision=='b') {
        ifile.seekg(0x09,std::ios::beg);
        ifile.read(&tempch,1);
        bpp = (int)tempch;
    } else if (revision=='a') bpp=2;

    int w, h;

    // width
    ifile.seekg(0x0c,std::ios::beg);
    ifile.read((char *)&w,4);


    // height
    ifile.seekg(0x10,std::ios::beg);
    ifile.read((char *)&h,4);

    resize(w, h);


    DEBUG(5,"width: "<<getW());
    DEBUG(5,"height: "<<getH());


    ifile.seekg(header_size,std::ios::beg);
    assert (readb = new char [w*bpp]);
    if (readb) {
        for (int i=0; i<h; i++) {
            memset(readb,0,w*bpp);
            ifile.read(readb,w*bpp);
            memcpy(Timg_matrix[i], readb, w*sizeof(short));
        }
    }
    ifile.close();
    delete [] readb;
    delete [] ptr;
}



std::string splitHamamatsuComments(std::string line) {
    std::string res;
    const char *mystart=line.c_str();
    bool instring{false};
    for (const char* p=mystart; *p; p++) {
        if (*p=='"')
            instring = !instring;
        else if (*p==',' && !instring) {
            res+=std::string(mystart,p-mystart)+"\n";
            mystart=p+1;
        }
    }
    res+=std::string(mystart);
    return res;
}

physFormat::physDouble_img::physDouble_img(std::string ifilename)
    : physD(ifilename, PHYS_FILE) {

    unsigned short buffer;
    std::ifstream ifile(ifilename.c_str(), std::ios::in | std::ios::binary);
    
    int my_width=0;
    int my_height=0;
    int skipbyte=0;
    int kind=-1;
    
    bool endian=false;
    
    ifile.read((char *)&buffer,sizeof(unsigned short));

    if (std::string((char *)&buffer,sizeof(unsigned short)) == "IM") { // Hamamatsu
        ifile.read((char *)&buffer,sizeof(unsigned short));
        skipbyte=buffer;
        ifile.read((char *)&buffer,sizeof(unsigned short));
        my_width=buffer;
        ifile.read((char *)&buffer,sizeof(unsigned short));
        my_height=buffer;
        
        for (int i=0;i<2;i++) {
            ifile.read((char *)&buffer,sizeof(unsigned short));
            DEBUG(">>>>>>>>>>> " <<  i << " " << buffer);
            if (buffer != 0)
                throw phys_fileerror("This file is detected as Hamamatsu ut it cannot be opened, please contact developpers");
        }

        ifile.read((char *)&buffer,sizeof(unsigned short));
        kind=buffer;
        
        for (int i=0;i<25;i++) {
            ifile.read((char *)&buffer,sizeof(unsigned short));
            DEBUG(i << " " << buffer);
            if (buffer != 0)
                throw phys_fileerror("This file is detected as Hamamatsu ut it cannot be opened, please contact developpers");
        }

        std::string buffer2;
        buffer2.resize(skipbyte);
        ifile.read((char *)&buffer2[0],skipbyte);
        
        buffer2.erase(std::remove(buffer2.begin(), buffer2.end(), '\t'), buffer2.end());
        buffer2.erase(std::remove(buffer2.begin(), buffer2.end(), '\r'), buffer2.end());
        prop["Hamamatsu"]=std::string(buffer2);

        std::vector<std::string> strings;

        std::string::size_type pos = 0;
        std::string::size_type prev = 0;
        while ((pos = buffer2.find("\n", prev)) != std::string::npos) {
            strings.push_back(buffer2.substr(prev, pos - prev));
            prev = pos + 1;
        }
        DEBUG(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>");
        DEBUG(buffer2);
        DEBUG(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>");
        strings.push_back(buffer2.substr(prev));
        for(unsigned int i=0; i<strings.size(); i++) {

            std::stringstream ss;
            ss << std::setw(log10(strings.size())+1) << std::setfill('0') << i;

            DEBUG( ss.str() << " <> " << strings[i]);
//            prop["Hamamatsu_"+ss.str()]=strings[i];

            std::regex my_regex(".*\\[(.*?)\\],(.*?)");

            std::smatch m;
            if(regex_match(strings[i],m,my_regex) &&m.size()==3) {
                DEBUG(m[0]);
                DEBUG(m[1]);
                DEBUG(m[2]);
                std::string res = splitHamamatsuComments(m[2]);
                prop["Hamamatsu_"+ss.str()+"_"+std::string(m[1])]=res;
            } else {
                prop["Hamamatsu_"+ss.str()]=strings[i];
            }
        }
        DEBUG(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>");
        
        switch (kind) {
            case 2: // unsigned short int
                kind=2;
                break;
            case 3: // unsigned int
                kind=4;
                break;
            default:
                break;
        }
        
    } else if (buffer == 512) { // ARP blue ccd camera w optic fibers...
        ifile.read((char *)&buffer,sizeof(unsigned short));
        if (buffer==7) {
            ifile.read((char *)&buffer,sizeof(unsigned short));
            skipbyte=buffer;
            ifile.seekg(skipbyte,std::ios_base::beg);
            ifile.read((char *)&buffer,sizeof(unsigned short));
            my_width=buffer;
            ifile.read((char *)&buffer,sizeof(unsigned short));
            my_height=buffer;
            kind=2;
            ifile.read((char *)&buffer,sizeof(unsigned short));
        }
    } else { // LIL images
        ifile.seekg(std::ios_base::beg);
        std::vector<unsigned int>lil_header (4);
        ifile.read((char *)&lil_header[0],lil_header.size()*sizeof(unsigned int));
        if (lil_header[0]==2 && lil_header[3]==1) {
            // lil_header[0] = dimension of the matrix
            // lil_header[3] = kind of data (1=unisgned short, 2=long, 3= float, 4=double)
            my_width=lil_header[1];
            my_height=lil_header[2];
            kind=2;
        }
    }
    
    if (kind!=-1) {
        DEBUG("->>>>>>>>>>>>");
        DEBUG("->>>>>>>>>>>>" << this <<  " " <<  my_width <<  " " << my_height);
        resize(my_width, my_height);
        skipbyte=ifile.tellg();
        ifile.close();
        prop["kind"]=kind;
        prop["skip bytes"]=skipbyte;

        phys_open_RAW(this,kind,skipbyte,endian);
    }
    DEBUG("exit physDouble_img");
}

physFormat::physUint_imd::physUint_imd(std::string ifilename)
    : physD(ifilename, PHYS_FILE)
{
    // Optronics luli

    unsigned short buffer_header;
    std::vector<std::string> exts = {"imd", "IMD"};
    std::string ifilenamebase=ifilename;
    ifilenamebase.resize(ifilenamebase.size()-3);

    for (auto &ext : exts) {
        ifilename=ifilenamebase+ext;
        DEBUG(ifilename.substr(ifilename.size()-3,3));
        std::ifstream ifile(ifilename.c_str(), std::ios::in | std::ios::binary);
        if (ifile) {
            unsigned short w=0;
            unsigned short h=0;

            ifile.read((char *)&buffer_header,sizeof(unsigned short));
            prop["imd-version"]=buffer_header;
            ifile.read((char *)&buffer_header,sizeof(unsigned short));
            w=buffer_header;
            ifile.read((char *)&buffer_header,sizeof(unsigned short));
            h=buffer_header;

            DEBUG(sizeof(unsigned short) << " " << prop["imd-version"] << " " << w << " " << h);

            resize(w, h);
            std::vector<unsigned int> buf(w*h);
            ifile.read((char *)(&buf[0]),sizeof(unsigned int)*w*h);
#pragma omp parallel for
            for (size_t ii=0; ii<w*h; ii++) {
                set(ii, buf[ii]/1000.);
            }

            ifile.close();

            std::vector<std::string> extensions = {"imi", "IMI"};
            for (auto &ext : extensions) {
                ifilenamebase = ifilenamebase+ext;
                std::ifstream ifileimg(ifilenamebase.c_str(), std::ios::in);
                if (ifileimg) {
                    std::string comment(""),temp_line;
                    while (!ifileimg.eof()) {
                        getline(ifileimg, temp_line);
                        comment.append(temp_line);
                    }
                    ifileimg.close();
                    prop["imi-info"]=comment;
                    break;
                }
            }
            TscanBrightness();
            break;
        }
    }
}


// dump out for state save
void physFormat::phys_dump_binary(physD *my_phys, const char *fname) {
    std::ofstream ofile(fname, std::ios::out | std::ios::binary);
    physFormat::phys_dump_binary(my_phys,ofile);
}

void physFormat::phys_dump_binary(physD *my_phys, std::ofstream &ofile) {
    binary_block block=phys_compress_binary(my_phys);
    phys_write_binary(my_phys, block, ofile);
}

// gzip of the image data (thread safe)
physFormat::binary_block physFormat::phys_compress_binary(physD *my_phys) {
    binary_block block;
    if (my_phys == nullptr) {
        throw phys_fileerror("ERROR compressing binary dump data");
    }
    size_t raw_size=my_phys->getSurf()*sizeof(double);
    if (raw_size > (size_t) std::numeric_limits<int>::max()) {
        throw phys_fileerror("ERROR image too big for the binary dump");
    }

    z_stream strm;
    strm.zalloc = Z_NULL;
    strm.zfree  = Z_NULL;
    strm.opaque = Z_NULL;
    int status=deflateInit2 (&strm, Z_DEFAULT_COMPRESSION, Z_DEFLATED, windowBits | GZIP_ENCODING, 8, Z_DEFAULT_STRATEGY);
    if (status != Z_OK) {
        throw phys_fileerror("Zlib deflateInit2 failed");
    }

    // deflateBound: the output can be bigger than the input if the data do not compress
    size_t bound=deflateBound(&strm, raw_size);
    block.data.reset(new unsigned char[bound]); // not zero initialized

    strm.next_in = (unsigned char *) my_phys->Timg_buffer;
    strm.avail_in = raw_size;
    strm.next_out = block.data.get();
    strm.avail_out = bound;
    status= deflate (& strm, Z_FINISH);
    block.size = bound - strm.avail_out;
    deflateEnd (& strm);

    if (status != Z_STREAM_END) {
        // a truncated stream would be written without noticing
        throw phys_fileerror("Zlib deflate did not complete");
    }
    DEBUG(5,"compressed " << raw_size << " -> " << block.size);
    return block;
}

// properties, size and compressed data (in file order)
void physFormat::phys_write_binary(physD *my_phys, const binary_block &block, std::ofstream &ofile) {
    if (ofile.fail() || my_phys == nullptr || block.data == nullptr) {
        throw phys_fileerror("ERROR writing binary dump data");
    }
    my_phys->prop.dumper(ofile);

    int oo = my_phys->getW();
    ofile.write((const char *)&oo, sizeof(int));
    oo = my_phys->getH();
    ofile.write((const char *)&oo, sizeof(int));
    int writtendata = block.size;
    ofile.write((const char *)&writtendata, sizeof (int));
    ofile.write((const char *)block.data.get(), block.size);
    ofile<<"\n";
    if (ofile.fail()) {
        throw phys_fileerror("ERROR writing binary dump data (disk full?)");
    }
}

// old implementation
// void physFormat::phys_dump_binary(physD *my_phys, std::ofstream &ofile) {
//
//     if (!ofile.fail() && my_phys != nullptr) {
//
//         //int pos = ofile.tellg();
//         //int written_data = 0;
//
//         //ofile<<my_phys->property<<"\n";
//         my_phys->prop.dumper(ofile);
//
//         DEBUG("Starting binary dump...");
//
//
//         //ofile<<my_phys->getW()<<"\n";
//         //ofile<<my_phys->getH()<<"\n";
//
//         // Compress data using zlib
//         int buffer_size=my_phys->getSurf()*sizeof(double);
//         std::vector<unsigned char> out(buffer_size);
//         z_stream strm;
//
//         strm.zalloc = Z_NULL;
//         strm.zfree  = Z_NULL;
//         strm.opaque = Z_NULL;
//         int status;
//         status=deflateInit2 (&strm, Z_DEFAULT_COMPRESSION, Z_DEFLATED, windowBits | GZIP_ENCODING, 8, Z_DEFAULT_STRATEGY);
//         if (status < 0) {
//             // .alex. -- questa non compila (e non sono sicuro sia a causa di anymap)
//             WARNING("Zlib a bad status of " << status);
//             exit (EXIT_FAILURE);
//         }
//
//         strm.next_in = (unsigned char *) my_phys->Timg_buffer;
//         strm.avail_in = my_phys->getSurf()*sizeof(double);
//         strm.avail_out = buffer_size;
//         strm.next_out = &out[0];
//         status= deflate (& strm, Z_FINISH);
//
//         if (status < 0) {
//             WARNING("Zlib a bad status of " << status);
//             exit (EXIT_FAILURE);
//         }
//         int writtendata = buffer_size - strm.avail_out;
//
//         deflateEnd (& strm);
//         DEBUG(5,"writtendata " << writtendata);
//
//         int oo = my_phys->getW();
//         ofile.write((const char *)&oo, sizeof(int));
//         oo = my_phys->getH();
//         ofile.write((const char *)&oo, sizeof(int));
//
//         ofile.write((const char *)&writtendata, sizeof (int));
//         ofile.write((const char *)(&out[0]), sizeof (char)*writtendata);
//         DEBUG("Binary dump finished");
//
//         //	ofile.write((const char *)my_phys->Timg_buffer, my_phys->getSurf()*sizeof(double));
//         ofile<<"\n"<<std::flush;
//
//         //written_data = ofile.tellg()-pos;
//     } else {
//         throw phys_fileerror("ERROR writing binary dump data");
//     }
// }

void physFormat::phys_dump_ascii(physD *my_phys, std::ofstream &ofile)
{	

    if (ofile.good() && my_phys != nullptr) {

        std::stringstream ss;
        my_phys->prop.dumper(ss);
        std::string str = ss.str(), str2;

        size_t pos=0;
        while((pos = str.find("\n", pos)) != std::string::npos)
        {
            str.insert(pos+1, "# ");
            pos += 1;
        }
        str.insert(0, "# ");

        ofile<<str<<"\n";

        for (size_t i=0; i<my_phys->getH(); i++) {
            for (size_t j=0; j<my_phys->getW()-1; j++)
                ofile<<std::setprecision(8)<<my_phys->getPoint(j,i)<<"\t";
            ofile<<std::setprecision(8)<<my_phys->getPoint(my_phys->getW()-1,i)<<"\n";
        }

    } else {
        throw phys_fileerror("ERROR writing ASCII data");
    }

}

#ifdef HAVE_LIBTIFF

#define TIFFTAG_PHYSPROP  34595
#define TIFFTAG_NEUTRINO  34594

static const TIFFFieldInfo xtiffFieldInfo[] = {
    { TIFFTAG_PHYSPROP,  TIFF_VARIABLE, TIFF_VARIABLE, TIFF_ASCII,  FIELD_CUSTOM, 0, 0, const_cast<char*>("Neutrino") },
    { TIFFTAG_NEUTRINO,  TIFF_VARIABLE, TIFF_VARIABLE, TIFF_ASCII,  FIELD_CUSTOM, 0, 0, const_cast<char*>("Neutrino") }
};

static TIFFExtendProc parent_extender = nullptr;  // In case we want a chain of extensions

static void registerCustomTIFFTags(TIFF *tif)
{
    /* Install the extended Tag field info */
    TIFFMergeFieldInfo(tif, xtiffFieldInfo, sizeof(xtiffFieldInfo)/sizeof(xtiffFieldInfo[0]));
    if (parent_extender) (*parent_extender)(tif);
}

static void augment_libtiff_with_custom_tags() {
    static bool first_time = true;
    if (!first_time) return;
    first_time = false;
    DEBUG("Registering tiff neutrino extension");
    parent_extender = TIFFSetTagExtender(registerCustomTIFFTags);
}
#endif

std::vector <physD> physFormat::phys_open_tiff(std::string ifilename, bool separate_rgb) {
    std::vector <physD> vecReturn;
#ifdef HAVE_LIBTIFF
    TIFFErrorHandler oldhandler = TIFFSetWarningHandler(nullptr);
    augment_libtiff_with_custom_tags();
    TIFF* tif = TIFFOpen(ifilename.c_str(), "r");
    if (tif) {
        DEBUG("Opened");
        unsigned short config;

        do {
            DEBUG(vecReturn.size());
            TIFFGetField(tif, TIFFTAG_PLANARCONFIG, &config);
            if (config==PLANARCONFIG_CONTIG ) {
                phys_properties tiff_prop;


                unsigned short samples=1, compression, format, fillorder, units=0;
                TIFFGetField(tif, TIFFTAG_SAMPLESPERPIXEL, &samples);
                tiff_prop["Tiff_samples"]=samples;

                unsigned int count;
                long *MD_FileTag = nullptr ;
                if (TIFFGetField(tif, 33445, &count, &MD_FileTag)){
                    if (count==1) {
                        tiff_prop["TIFF_MD_FileTag"] = static_cast<int>(MD_FileTag[0]);
                        DEBUG("MD_FileTag " << MD_FileTag[0]);
                    }
                }
                uint32_t *MD_ScalePixel=nullptr;
                if (TIFFGetField(tif, 33446, &count, &MD_ScalePixel)){
                    if (count==1) {
                        tiff_prop["TIFF_MD_ScalePixel"] = vec2i(MD_ScalePixel[0],MD_ScalePixel[1]);

                        DEBUG("MD_ScalePixel " << count << " " << MD_ScalePixel << " " << MD_ScalePixel[0]<< " " << MD_ScalePixel[1] << " " << MD_ScalePixel[0]/MD_ScalePixel[1]);
                        if (MD_ScalePixel[0] > 4294967295 || MD_ScalePixel[1] > 4294967295) {
                            DEBUG("CHANGING numerator or denominator");
                            double my_scalefactor = 4294967295 / std::max(MD_ScalePixel[0], MD_ScalePixel[1]);
                            MD_ScalePixel[0] = round(MD_ScalePixel[0] * my_scalefactor);
                            MD_ScalePixel[1] = round(MD_ScalePixel[1] * my_scalefactor);

                        }
                        DEBUG("MD_ScalePixel " << count << " " << MD_ScalePixel << " " << MD_ScalePixel[0]<< " " << MD_ScalePixel[1] << " " << MD_ScalePixel[0]/MD_ScalePixel[1]);
                    }
                }
                const unsigned short *colortable=nullptr;
                if (TIFFGetField(tif, 33447, &count, &colortable)) {
                    if (count>1) {
                        tiff_prop["TIFF_MD_ColorTable"] = vec2f(colortable[1],colortable[count-2]);
                    }
                    DEBUG(colortable[1] << " " << colortable[count-2]);
                }
                const char *strdata=nullptr;
                if (TIFFGetField(tif, 33448, &count, &strdata)) {
                    tiff_prop["TIFF_MD_LabName"] = std::string(strdata);
                    DEBUG("33448 " << count << " " << strlen(strdata) << " " << std::string(strdata));
                }
                if (TIFFGetField(tif, 33450, &count, &strdata)) {
                    tiff_prop["TIFF_MD_PrepDate"] = std::string(strdata);
                    DEBUG(count << " " << std::string(strdata));
                }
                if (TIFFGetField(tif, 33451, &count, &strdata)) {
                    tiff_prop["TIFF_MD_PrepTime"] = std::string(strdata);
                    DEBUG(count << " " << std::string(strdata));
                }
                if (TIFFGetField(tif, 33452, &count, &strdata)) {
                    tiff_prop["TIFF_MD_FileUnits"] = std::string(strdata);
                    DEBUG(count << " " << std::string(strdata));
                }

                TIFFGetField(tif, TIFFTAG_COMPRESSION, &compression);

                if (!TIFFGetField(tif, TIFFTAG_SAMPLEFORMAT, &format)) {
                    format=SAMPLEFORMAT_UINT;
                }
                std::map<unsigned short, std::string> mapping = { {1, "1 UINT"}, {2, "2 INT"}, {3, "3 IEEEFP"}, {4, "4 VOID"}, {5, "5 COMPLEXINT"}, {6, "6 COMPLEXIEEEFP"}};
                tiff_prop["TIFF_SAMPLEFORMAT"] = mapping[format];

                TIFFGetField(tif, TIFFTAG_FILLORDER, &fillorder);

                float resx=1.0, resy=1.0;
                TIFFGetField(tif, TIFFTAG_XRESOLUTION, &resx);
                tiff_prop["TIFF_resx"]=resx;
                tiff_prop["TIFF_resy"]=resx;
                TIFFGetField(tif, TIFFTAG_YRESOLUTION, &resy);
                if (resx!=0.0 && resy!=0.0) {
                    tiff_prop["scale"]=vec2f(1.0/resx,1.0/resy);
                }
                DEBUG("Resolution " << resx << " " << resy);
                TIFFGetField(tif, TIFFTAG_RESOLUTIONUNIT, &units);
                switch (units) {
                case 1:
                    tiff_prop["unitsX"]=tiff_prop["unitsY"]="";
                    break;
                case 2:
                    tiff_prop["unitsX"]=tiff_prop["unitsY"]="in";
                    break;
                case 3:
                    tiff_prop["unitsX"]=tiff_prop["unitsY"]="cm";
                    break;
                }
                if (TIFFGetField(tif, 33449, &count, &strdata)) {
                    DEBUG("reading gel attributes");
                    std::string res_str(strdata);
                    tiff_prop["TIFF_MD_SampleInfo"] = res_str;

                    std::regex my_regex(R"(Latitude=(\d+)[\s|\S]*PMT=(\d+)V)");
                    std::smatch my_match;
                    if(std::regex_search(res_str,my_match,my_regex)) {
                        for (long unsigned int ii=0;ii<my_match.size();ii++) {
                            DEBUG( "tiff regex2 " << ii << " " << my_match.str(ii));
                        }
                        if (my_match.size()==3) {
                            tiff_prop["gel_R"] = 10000/resx;
                            tiff_prop["gel_L"]=std::stoi(my_match.str(1));
                            tiff_prop["gel_V"]=std::stoi(my_match.str(2));
                        }
                    }
                }

                float posx=0.0, posy=0.0;
                TIFFGetField(tif, TIFFTAG_XPOSITION, &posx);
                TIFFGetField(tif, TIFFTAG_YPOSITION, &posy);
                tiff_prop["tiff_origin"]=vec2f(posx,posy);

                DEBUG("COMPRESSION_NONE " << compression << " " << COMPRESSION_NONE);
                DEBUG("PLANARCONFIG_CONTIG " << config << " " << PLANARCONFIG_CONTIG);
                DEBUG("FORMAT " << format);
                DEBUG("FILLORDER " << fillorder);
                DEBUG("SAMPLES " << samples);
                DEBUG("UNITS " << units);
                unsigned short extra;
                TIFFGetField(tif, TIFFTAG_EXTRASAMPLES, &extra);
                if (extra!=0) {
                    tiff_prop["Tiff_extra_samples"]=extra;
                }
                const char *soft=nullptr;
                if (TIFFGetField(tif, TIFFTAG_SOFTWARE, &soft)) {
                    tiff_prop["TIFF_Software"]=std::string(soft);
                    DEBUG("TIFFTAG_SOFTWARE " << soft);
                }
                const char *copyright=nullptr;
                if (TIFFGetField(tif, TIFFTAG_COPYRIGHT, &copyright)) {
                    tiff_prop["TIFF_copyright"]=std::string(copyright);
                    DEBUG("TIFFTAG_COPYRIGHT " << copyright);
                }
                const char *docname=nullptr;
                if (TIFFGetField(tif, TIFFTAG_DOCUMENTNAME, &docname)) {
                    tiff_prop["TIFF_docname"]=std::string(docname);
                    tiff_prop["phys_name"]=docname;
                    DEBUG(docname);
                }
                const char *neu_prop=nullptr;
                // the properties of an image saved by Neutrino: origin, scale and units are restored from these
                bool has_neu_prop=false;
                phys_properties neu_saved;
                if (TIFFGetField(tif, TIFFTAG_PHYSPROP, &neu_prop)) {
                    std::string str_desc=std::string(neu_prop);
                    DEBUG(str_desc.size() << "\n" << str_desc);
                    std::stringstream ss(str_desc);
                    tiff_prop.loader(ss);
                    std::stringstream ss2(str_desc);
                    neu_saved.loader(ss2);
                    has_neu_prop=true;
                }
                char *comment=nullptr;
                if (TIFFGetField(tif, TIFFTAG_NEUTRINO, &comment)) {
                    tiff_prop["neutrino"]=std::string(comment);
                    DEBUG(std::string(comment));
                }
                char *desc=nullptr;
                if (TIFFGetField(tif, TIFFTAG_IMAGEDESCRIPTION, &desc)) {
                    std::string str_desc(desc);
                    tiff_prop["TIFF_description"]=str_desc;
                    DEBUG(str_desc.size() << "\n" << str_desc);
                    std::stringstream ss(str_desc);
                    vec2f display_range(0,0);
                    std::string my_line;
                    while (!(ss  >> my_line).fail()) {
                        auto index = my_line.find('=');
                        std::pair<std::string,std::string> keyVal;
                        if (index != std::string::npos) {
                            // Split around ':' character
                            std::string left=my_line.substr(0,index);
                            std::string right=my_line.substr(index+1);
                            if (left=="ImageJ") {
                                tiff_prop["ImageJ-version"]=right;
                            } else if (left=="min") {
                                std::stringstream rightss(right);
                                double val=0;
                                rightss >> val;
                                display_range.set_first(val);
                            } else if (left=="max") {
                                std::stringstream rightss(right);
                                double val=0;
                                rightss >> val;
                                display_range.set_second(val);
                            }
                        }
                    }
                    if (display_range != vec2f(0,0)) {
                        tiff_prop["display_range"] =display_range;
                    }
                }
                unsigned short bytesperpixel=0;
                TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &bytesperpixel);
                bytesperpixel/=8;
                unsigned int w=0, h=0;
                TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
                TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
                DEBUG("Width " << w << " Height " << h << " BYTESperPIXEL " << bytesperpixel);

                if (w*h>0 && bytesperpixel>0 ) {
                    tsize_t scanlineSize=TIFFScanlineSize(tif);
                    tdata_t buf = _TIFFmalloc(scanlineSize);
                    DEBUG("Buf allocated " << scanlineSize);
                    physD my_phys(w,h,0.0,"");
                    DEBUG("here");

                    for (int k=0;k<samples;k++) {
                        // std::stringstream ss(ifilename); (the stream starts with the file name and << writes over
                        // its beginning: the document name "ab" gave "ab" + the path without its first 2 characters)
                        std::stringstream ss;
                        if(docname) {
                            ss << std::string(docname);
                        } else {
                            ss << ifilename;
                            if (vecReturn.size()>0) {
                                ss << " " << vecReturn.size();
                            }
                        }
                        if (separate_rgb) {
                            ss << " c" << samples;
                        }
                        my_phys.setName(ss.str());
                        for (auto &pro : tiff_prop) {
                            my_phys.prop["n_"+pro.first] = pro.second;
                            DEBUG("n_"+pro.first << " : " << pro.second);
                        }
                        my_phys.setType(PHYS_FILE);
                        my_phys.set_scale(1.0/resx,1.0/resy);
                        if (has_neu_prop) {
                            my_phys.set_origin(neu_saved["origin"]);
                            my_phys.set_scale(neu_saved["scale"]);
                            for (const char *key : {"unitsX", "unitsY", "unitsCB"}) {
                                if (neu_saved.have(key)) my_phys.prop[key]=neu_saved[key];
                            }
                        }
                        // the non-linear axes saved by Neutrino (all the properties are in TIFFTAG_PHYSPROP)
                        if (tiff_prop.count("scale_poly_x")) my_phys.set_scale_poly(PHYS_X, physPoly::parse(tiff_prop["scale_poly_x"].get_str()));
                        if (tiff_prop.count("scale_poly_y")) my_phys.set_scale_poly(PHYS_Y, physPoly::parse(tiff_prop["scale_poly_y"].get_str()));


                        DEBUG("here");
                        for (unsigned int j = 0; j < h; j++) {
                            TIFFReadScanline(tif, buf, j);
                            for (unsigned int i=0; i<w; i++) {
                                double val=0;
                                if (bytesperpixel == sizeof(char)) {
                                    if (format==SAMPLEFORMAT_UINT) {
                                        val+=((unsigned char*)buf)[i*samples+k];
                                    } else if (format==SAMPLEFORMAT_INT) {
                                        val+=((char*)buf)[i*samples+k];
                                    }
                                } else if (bytesperpixel == sizeof(short)) {
                                    if (format==SAMPLEFORMAT_UINT) {
                                        val+=((unsigned short*)buf)[i*samples+k];
                                    } else if (format==SAMPLEFORMAT_INT) {
                                        val+=((short*)buf)[i*samples+k];
                                    }
                                } else if (bytesperpixel == sizeof(int)) {
                                    if (format==SAMPLEFORMAT_UINT) {
                                        val+=((unsigned int*)buf)[i*samples+k];
                                    } else if (format==SAMPLEFORMAT_INT) {
                                        val+=((int*)buf)[i*samples+k];
                                    } else if (format==SAMPLEFORMAT_IEEEFP) {
                                        val+=((float*)buf)[i*samples+k];
                                    }
                                } else if (bytesperpixel == sizeof(double)) {
                                    if (format==SAMPLEFORMAT_UINT) {
                                        val+=((long unsigned int*)buf)[i*samples+k];
                                    } else if (format==SAMPLEFORMAT_INT) {
                                        val+=((long int*)buf)[i*samples+k];
                                    } else if (format==SAMPLEFORMAT_IEEEFP) {
                                        val+=((double*)buf)[i*samples+k];
                                    }
                                }
                                my_phys.set(i,j,my_phys.point(i,j)+val);
                            }
                        }
                        if (tiff_prop.have("gel_V") && tiff_prop.have("gel_L") && tiff_prop.have("gel_R") && tiff_prop.have("TIFF_MD_FileTag")){
                            DEBUG("here we are");
                            physMath::phys_flip_ud(my_phys);
                            DEBUG(tiff_prop["gel_R"].get_d() << " " << tiff_prop["gel_L"].get_i());
                            DEBUG(tiff_prop["gel_R"] << " " << tiff_prop["gel_L"]);
                            double D=pow(pow(2,8*bytesperpixel)-1,2);
                            double S=pow(10,-15.845+6.861*0.4343*log(tiff_prop["gel_V"].get_i()));
                            double a=(pow(tiff_prop["gel_R"].get_d(),2)/10000)*(4000/S)*pow(10,tiff_prop["gel_L"].get_i()/2.)/D;

                            DEBUG(D << " " << S << " " << a);

                            if (tiff_prop["TIFF_MD_FileTag"].get_i()==2) {
                                physMath::phys_square(my_phys);
                            }
                            physMath::phys_multiply(my_phys,a);
                            my_phys.prop["unitsCB"] = "PSL";
                        }
                        my_phys.TscanBrightness();
                        if (separate_rgb) {
                            vecReturn.push_back(my_phys);
                        }
                    }
                    if (!separate_rgb && samples>0) {
                        phys_properties prop_save=my_phys.prop;
                        physMath::phys_divide(my_phys,samples);
                        my_phys.prop=prop_save;
                        vecReturn.push_back(my_phys);
                    }
                    _TIFFfree(buf);
                } else {
                    std::stringstream ss("TIFFTAG_PLANARCONFIG: ");
                    ss << config << " not supported";
                    throw phys_fileerror(ss.str());
                }

            }
        } while (TIFFReadDirectory(tif)==1);
        TIFFClose(tif);
    } else {
        throw phys_fileerror("TIFF: contact Neutrino developers");
    }
    TIFFSetWarningHandler(oldhandler);
#else
    throw phys_fileerror("Neutrino was compiled without TIFF support");
#endif

    return vecReturn;
}

#ifdef HAVE_LIBTIFF
void physFormat::phys_write_one_tiff(physD *my_phys, TIFF* tif, uint16_t compression) {
    TIFFSetWarningHandler(nullptr);
    TIFFSetField(tif, TIFFTAG_SUBFILETYPE, 0);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, 1);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField(tif, TIFFTAG_COMPRESSION, compression);
    TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_IEEEFP);
    TIFFSetField(tif, TIFFTAG_DOCUMENTNAME, my_phys->getName().c_str());
    std::stringstream prop_ss;
    my_phys->prop.dumper(prop_ss);
    std::string description=prop_ss.str();

    std::replace( description.begin(), description.end(), '\0', ' ');

    DEBUG(description);

    TIFFSetField(tif, TIFFTAG_PHYSPROP, description.c_str());
    TIFFSetField(tif, TIFFTAG_SOFTWARE, "Neutrino");
    TIFFSetField(tif, TIFFTAG_COPYRIGHT, "http://web.luli.polytchnique.fr/neutrino");

    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, my_phys->getW());
    TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, my_phys->getH());
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, my_phys->getH());
    float scalex=my_phys->get_scale().x();
    TIFFSetField(tif, TIFFTAG_XRESOLUTION, 1.0/scalex);
    float scaley=my_phys->get_scale().y();
    TIFFSetField(tif, TIFFTAG_YRESOLUTION, 1.0/scaley);
    // the origin (it can be negative: no TIFFTAG_XPOSITION, which is unsigned) and the exact scale are in
    // TIFFTAG_PHYSPROP, read back by phys_open_tiff
    // the values as double: float kept only 7 digits (e.g. counts above 2^24)
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 8*sizeof(double));
    DEBUG("tiff " << TIFFScanlineSize(tif) << " " << my_phys->getW() <<  " " << my_phys->getH());
    unsigned char *buf = (unsigned char *) _TIFFmalloc(TIFFScanlineSize(tif));
    for (size_t j = 0; j < my_phys->getH(); j++) {
        for (size_t i=0; i<my_phys->getW(); i++) {
            ((double*)buf)[i]=my_phys->point(i,j) ;
        }
        if (TIFFWriteScanline(tif, buf, j, 0)<0) {
            _TIFFfree(buf);
            throw phys_fileerror("Problem writing tiff");
        }
    }
    _TIFFfree(buf);
}
#endif

void physFormat::phys_write_tiff(physD *my_phys, std::string ofilename) {
#ifdef HAVE_LIBTIFF
    augment_libtiff_with_custom_tags();
    TIFF* tif = TIFFOpen(ofilename.c_str(), "w");
    uint16_t compression = COMPRESSION_LZW;

// hack: in case of tiff with 2 "f" ant the end, we save without compression
    if (ofilename.size() >= 2 && ofilename.substr(ofilename.size() - 2, 2) == "ff") {
        compression = COMPRESSION_NONE;
    }

    if (tif && my_phys) {
        physFormat::phys_write_one_tiff(my_phys, tif, compression);
    } else {
        throw phys_fileerror("Problem writing tiff");
    }
    TIFFClose(tif);
#else
    throw phys_fileerror("Neutrino was not compiled with tiff support");
#endif
}

void physFormat::phys_write_tiff(std::vector <physD *> vecPhys, std::string ofilename) {
#ifdef HAVE_LIBTIFF
    augment_libtiff_with_custom_tags();
    TIFF* tif = TIFFOpen(ofilename.c_str(), "w");
    uint16_t compression = COMPRESSION_LZW;

    // hack: in case of tiff with 2 "f" ant the end, we save without compression
    if (ofilename.size() >= 2 && ofilename.substr(ofilename.size() - 2, 2) == "ff") {
        compression = COMPRESSION_NONE;
    }
    if (tif) {
        for (unsigned int i=0; i<vecPhys.size(); i++) {
            phys_write_one_tiff(vecPhys[i], tif, compression);
            if(TIFFWriteDirectory(tif)==0) {
                throw phys_fileerror("Problem writing multiple images in same tiff file");
            }
        }
    } else {
        throw phys_fileerror("Problem writing tiff");
    }
    TIFFClose(tif);
#else
    throw phys_fileerror("Neutrino was not compiled with tiff support");
#endif
}


std::vector <physD> physFormat::phys_open_spe(std::string ifilename) {
    std::vector <physD> vecReturn;

    std::ifstream ifile(ifilename.c_str(), std::ios::in);
    std::string header;
    header.resize(4100);
    ifile.read((char *)&header[0],header.size());
    unsigned short type= *((unsigned short *) &header[108]);

    unsigned short height= *((unsigned short *) &header[656]);
    unsigned short width= *((unsigned short *) &header[42]);
    unsigned short noscan= *((unsigned short *) &header[34]);
    unsigned int NumFrames= *((unsigned int *) &header[1446]);

    if (noscan == 65535) {
        int lnoscan = *((int *) &header[664]);
        if (lnoscan != -1) NumFrames = lnoscan / height;
    } else {
        NumFrames = noscan / height;
    }

    DEBUG(type << " " << height  << " " << width << " " << noscan << " " << NumFrames);

    for (unsigned int nf=0;nf<NumFrames;nf++) {
        physD phys(width,height,0.0);
        phys.prop["spe-frame"]=vec2f(nf,NumFrames);
        switch (type) {
            case 0: {
                    phys.prop["spe-type"]="float";
                    std::vector<float> buffer(width*height);
                    ifile.read((char*) &buffer[0],width*height*sizeof(float));
                    for (unsigned int i=0; i<phys.getSurf(); i++) {
                        phys.set(i,buffer[i]);
                    }
                    break;
                }
            case 1: {
                    phys.prop["spe-type"]="int";
                    std::vector<int> buffer(width*height);
                    DEBUG(sizeof(long));
                    ifile.read((char*) &buffer[0],width*height*sizeof(int));
                    for (unsigned int i=0; i<phys.getSurf(); i++) {
                        phys.set(i,buffer[i]);
                    }
                    break;
                }
            case 2: {
                    phys.prop["spe-type"]="short";
                    std::vector<short> buffer(width*height);
                    ifile.read((char*) &buffer[0],width*height*sizeof(short));
                    for (unsigned int i=0; i<phys.getSurf(); i++) {
                        phys.set(i,buffer[i]);
                    }
                    break;
                }
            case 3: {
                    phys.prop["spe-type"]="unsigned short";
                    std::vector<unsigned short> buffer(width*height);
                    ifile.read((char*) &buffer[0],width*height*sizeof(unsigned short));
                    for (unsigned int i=0; i<phys.getSurf(); i++) {
                        phys.set(i,buffer[i]);
                    }
                    break;
                }
            default:
                break;
        }

        phys.TscanBrightness();
        vecReturn.push_back(phys);
    }

    ifile.close();
    return vecReturn;
}

std::vector <physD> physFormat::phys_open_pcoraw(std::string ifilename) {
    std::vector <physD> vecReturn;
    throw phys_fileerror("Neutrino has not yet implemented PCO read");

    //    std::ifstream ifile(ifilename.c_str(), std::ios::in);
    //    string header(2,' ');
    //    ifile.read((char *)&header[0],header.size());
    //    DEBUG("HERE >" << header << "<");
    //    if (header == "II") {
    //        DEBUG("HERE");
    //    } else {
    //        throw phys_fileerror("Neutrino has problem reading PCO " + header);
    //    }

    //    ifile.close();
    return vecReturn;
}

std::vector <physD> physFormat::phys_open_inf(std::string ifilename) {
    std::vector <physD> imagelist;
    std::ifstream ifile(ifilename.c_str(), std::ios::in);
    if (ifile) {
        std::string ifilenameimg=ifilename;
        ifilenameimg.replace(ifilenameimg.size()-3,3,"img");
        //        ifilenameimg.resize(ifilenameimg.size()-3);
        //        ifilenameimg = ifilenameimg+"img";

        std::ifstream imgstream(ifilenameimg);
        if (imgstream.good()) {
            DEBUG(">>>>>>>>>>>>>>>>>>>" <<ifilenameimg);
            std::string line;
            getline(ifile,line);
            if (line.compare(std::string("BAS_IMAGE_FILE"))!=0) {
                throw phys_fileerror("File does not start with BAS_IMAGE_FILE");
                return imagelist;
            }
            getline(ifile,line); //this is the basename
            DEBUG("basename: " << line);
            getline(ifile,line); //this we don't know what it is
            DEBUG("unknown : " << line);
            getline(ifile,line);
            double resx=atof(line.c_str());
            getline(ifile,line);
            double resy=atof(line.c_str());
            getline(ifile,line);
            int bit=atoi(line.c_str());
            getline(ifile,line);
            int w=atoi(line.c_str());
            getline(ifile,line);
            int h=atoi(line.c_str());
            physD linearized(w,h,0.0,ifilename);
            linearized.setType(PHYS_FILE);
            physD original(w,h,0.0,ifilenameimg.c_str());
            original.setType(PHYS_FILE);
            original.setFromName(ifilenameimg); // (read by phys_open_RAW)
            original.setShortName("original");

            switch (bit) {
                case 8:
                    phys_open_RAW(&original,0,0,true);
                    break;
                case 16:
                default:
                    phys_open_RAW(&original,2,0,true);
                    break;
            }

            linearized.prop["inf-resx"] = resx;
            linearized.prop["inf-resy"] = resy;
            linearized.set_scale(resx/10000.,resy/10000.);
            linearized.prop["unitsX"] = "cm";
            linearized.prop["unitsY"] = "cm";
            linearized.prop["unitsCB"] = "PSL";

            getline(ifile,line);
            double sensitivity=atof(line.c_str());
            linearized.prop["inf-sensitivity"] = sensitivity;
            getline(ifile,line);
            double latitude=atof(line.c_str());
            linearized.prop["inf-latitude"] = latitude;
            getline(ifile,line);
            linearized.prop["inf-date"] = line;
            getline(ifile,line);
            linearized.prop["inf-number"] = line;
            getline(ifile,line); //empty line
            getline(ifile,line);
            linearized.prop["inf-scanner"] = line;

            getline(ifile,line); //empty line
            getline(ifile,line);
            if (line.compare(std::string("*** more info ***"))==0) {
                getline(ifile,line);
                int nprop=atoi(line.c_str());
                std::string ss;
                for (int i=0;i<nprop;i++) {
                    getline(ifile,line); //empty line
                    ss += line + "\n" ;
                }
                DEBUG(ss);
                linearized.prop["inf-more-info"] = ss;
            }
            double bitVal=pow(2,bit)-1;
            double sens=4000.0/sensitivity;
            double res2=(resx*resy)/10000.0;
#pragma omp parallel for
            for (size_t i=0;i<original.getSurf();i++) {
                if (original.point(i) != 0) {
                    linearized.set(i, res2 * sens * exp(M_LN10*latitude*(original.point(i)/bitVal-0.5)));
//                    double a=pow(1/(pow(2,bit)-1),2)*(resx/100)*(resy/100)*(4000/sensitivity)*pow(10,latitude/2.0);
//                    DEBUG("a = " << a);
                } else {
                    linearized.set(i,0.0);
                }
            }
            physMath::phys_flip_lr(linearized);
            linearized.TscanBrightness();
            imagelist.push_back(linearized);
#ifdef __phys_debug
            original.TscanBrightness();
            imagelist.push_back(original);
#endif
        }
        ifile.close();
    }

    return imagelist;
}

bool physFormat::fits_check_error (int status) {
#ifdef HAVE_LIBCFITSIO
    if (status) {
        char status_char[FLEN_STATUS], errmsg_char[FLEN_ERRMSG];

        fits_get_errstatus(status, status_char);  /* get the error description */

        std::stringstream ss;
        ss << "FITSIO status = " << status << " " << std::string(status_char) << std::endl;
        while ( fits_read_errmsg(errmsg_char) ) {
            ss << std::string(errmsg_char) << std::endl;
        }
        throw phys_fileerror(ss.str());
        return true;
    }
#endif
    return false;
}

void physFormat::phys_write_fits(physD *phys, const char * fname, float compression) {
#ifdef HAVE_LIBCFITSIO
    fitsfile *fptr;       /* pointer to the FITS file, defined in fitsio.h */
    int status=0;

    fits_create_file(&fptr, fname, &status);
    if (physFormat::fits_check_error(status)) return;

    fits_set_compression_type(fptr, GZIP_1, &status);
    if (physFormat::fits_check_error(status)) return;

    int ndim=2;
    long ndimLong[2]={(long)phys->getW(), (long)phys->getH()};
    fits_set_tile_dim(fptr,ndim,ndimLong,&status);
    if (physFormat::fits_check_error(status)) return;

    fits_set_quantize_level(fptr, 0.0, &status);
    if (physFormat::fits_check_error(status)) return;

    long naxes[2]; naxes[0]= phys->getW(); naxes[1] =phys->getH();

    fits_create_img(fptr,  DOUBLE_IMG, 2, naxes, &status);
    if (physFormat::fits_check_error(status)) return;

    double orig_x=phys->get_origin().x();
    fits_update_key(fptr, TDOUBLE, "ORIGIN_X", &orig_x, "nPhysImage origin x", &status);
    if (physFormat::fits_check_error(status)) return;

    double orig_y=phys->get_origin().y();
    fits_update_key(fptr, TDOUBLE, "ORIGIN_Y", &orig_y, "nPhysImage origin y", &status);
    if (physFormat::fits_check_error(status)) return;
    
    double scale_x=phys->get_scale().x();
    fits_update_key(fptr, TDOUBLE, "SCALE_X", &scale_x, "nPhysImage scale x", &status);
    if (physFormat::fits_check_error(status)) return;

    double scale_y=phys->get_scale().y();
    fits_update_key(fptr, TDOUBLE, "SCALE_Y", &scale_y, "nPhysImage scale y", &status);
    if (physFormat::fits_check_error(status)) return;

    std::string name=phys->getName();
    fits_update_key_longstr(fptr, "NAME", &name[0], "nPhysImage name", &status);
    if (physFormat::fits_check_error(status)) return;

    // write actual data
    fits_write_img(fptr, TDOUBLE, 1, phys->getSurf(), phys->Timg_buffer, &status);
    if (physFormat::fits_check_error(status)) return;

    fits_close_file(fptr, &status);
    if (physFormat::fits_check_error(status)) return;

#else
    throw phys_fileerror("Neutrino compiled without FITS support");
#endif
}

std::vector <physD> physFormat::phys_open_fits(std::string ifilename) {
    std::vector<physD> retVec;
#ifdef HAVE_LIBCFITSIO
    fitsfile *fptr;
    char card[FLEN_CARD];
    int status = 0, ii;

    fits_open_file(&fptr, ifilename.c_str(), READONLY, &status);
    if (physFormat::fits_check_error(status)) return retVec;
    // closed on every way out, also when fits_check_error throws
    std::unique_ptr<fitsfile, void(*)(fitsfile*)> fileCloser(fptr, [](fitsfile *f) { int st=0; fits_close_file(f, &st); });
    int bitpix;
    int anaxis;

    fits_is_compressed_image(fptr, &status);
    if (physFormat::fits_check_error(status)) return retVec;
    DEBUG("fits compressed " << status);
    
    int hdupos=0;
    fits_get_hdu_num(fptr, &hdupos);
    if (physFormat::fits_check_error(status)) return retVec;

    DEBUG("fits_get_hdu_num " << hdupos);

    for (; !status; hdupos++)  {
        DEBUG(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>");

        physD phys(ifilename,PHYS_FILE);

        DEBUG(phys.getShortName());
        int hdutype;
        fits_get_hdu_type(fptr, &hdutype, &status);
        if (physFormat::fits_check_error(status)) return retVec;

        DEBUG("fits_get_hdu_type " << hdutype);

        // tables (e.g. the catalogues of MUSE source files) are not images: the image calls fail on them
        if (hdutype != IMAGE_HDU) {
            fits_movrel_hdu(fptr, 1, nullptr, &status);
            if (status == END_OF_FILE) {
                status=0;
                break;
            }
            if (physFormat::fits_check_error(status)) return retVec;
            continue;
        }

        // name of the extension, if any (files with many images)
        {
            char extname[FLEN_VALUE];
            int st=0;
            if (fits_read_key_str(fptr, "EXTNAME", extname, nullptr, &st)==0 && extname[0]) {
                phys.setShortName(extname);
            }
            fits_clear_errmsg();
        }
        
        
        // 		if (hdutype == IMAGE_HDU) {
        // 			long naxes[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
        // 			for (ii = 0; ii < 9; ii++)
        // 				naxes[ii] = 1;
        // 			  int naxis = 0;
        // 			fits_get_img_param(fptr, 9, &bitpix, &naxis, naxes, &status);
        //
        // 			long totpix = naxes[0] * naxes[1] * naxes[2] * naxes[3] * naxes[4] * naxes[5] * naxes[6] * naxes[7] * naxes[8];
        // // 			DEBUG("totpix " << totpix);
        // 		}
        
        fits_get_img_type(fptr,&bitpix,&status);
        DEBUG(5,"fits_get_img_type " << bitpix);
        
        fits_get_img_dim(fptr,&anaxis,&status);
        DEBUG(5,"fits_get_img_dim " << anaxis);
        vec2f orig=phys.get_origin();
        vec2f scale=phys.get_scale();
        
        int nkeys;
        fits_get_hdrspace(fptr, &nkeys, nullptr, &status);
        DEBUG(5,"nkeys " << nkeys);

        for (ii = 1; ii <= nkeys; ii++)  {
            fits_read_record(fptr, ii, card, &status);
            if (physFormat::fits_check_error(status)) return retVec;

            std::string cardStr=std::string(card);
            DEBUG("key " << ii << " : "  << cardStr);
            // 			transform(cardStr.begin(), cardStr.end(), cardStr.begin(), ::tolower);
            if (fits_get_keyclass(card)==TYP_USER_KEY) {
                std::string ctrl="ORIGIN_X";
                if (cardStr.compare(0,ctrl.length(),ctrl)==0) {
                    char dtype;
                    fits_get_keytype(card, &dtype, &status);
                    if (dtype=='F') {
                        double val;
                        fits_read_key_dbl(fptr, ctrl.c_str(), &val, nullptr, &status );
                        orig.set_first(val);
                    }
                }
                ctrl="ORIGIN_Y";
                if (cardStr.compare(0,ctrl.length(),ctrl)==0) {
                    char dtype;
                    fits_get_keytype(card, &dtype, &status);
                    if (dtype=='F') {
                        double val;
                        fits_read_key_dbl(fptr, ctrl.c_str(), &val, nullptr, &status );
                        orig.set_second(val);
                    }
                }
                ctrl="SCALE_X";
                if (cardStr.compare(0,ctrl.length(),ctrl)==0) {
                    char dtype;
                    fits_get_keytype(card, &dtype, &status);
                    if (dtype=='F') {
                        double val;
                        fits_read_key_dbl(fptr, ctrl.c_str(), &val, nullptr, &status );
                        scale.set_first(val);
                    }
                }
                ctrl="SCALE_Y";
                if (cardStr.compare(0,ctrl.length(),ctrl)==0) {
                    char dtype;
                    fits_get_keytype(card, &dtype, &status);
                    if (dtype=='F') {
                        double val;
                        fits_read_key_dbl(fptr, ctrl.c_str(), &val, nullptr, &status );
                        scale.set_second(val);
                    }
                }
            } else {
                std::stringstream ss; ss << std::setw(log10(nkeys)+1) << std::setfill('0') << ii;
                phys.prop["fits-"+ss.str()]=card;
            }
        }
        phys.set_origin(orig);
        phys.set_scale(scale);
        // 		property.dumper(std::cerr);
        
        DEBUG("here");

        std::vector<long> axissize(anaxis,0),fpixel(anaxis,1);

        fits_get_img_size(fptr,anaxis,&axissize[0],&status);
        if (physFormat::fits_check_error(status)) return retVec;

        long totalsize=1;
        for(int i=0; i<anaxis; i++) {
            totalsize*=axissize[i];
        }
        DEBUG("totalsize " << totalsize);

        if (anaxis==2) {
            phys.resize(axissize[0],axissize[1]);
            
            fits_read_pix(fptr, TDOUBLE, &fpixel[0], totalsize, nullptr, (void *)phys.Timg_buffer, nullptr, &status);
            if (physFormat::fits_check_error(status)) return retVec;

            phys.TscanBrightness();
        }

        if (phys.getSurf()) {
            retVec.push_back(phys);
        }

        fits_movrel_hdu(fptr, 1, nullptr, &status);  /* try to move to next HDU */

        if (status == END_OF_FILE) {
            status=0;
            break;
        }

        if (physFormat::fits_check_error(status)) {
            return retVec;
        }
    }
    // fits_close_file(fptr, &status);
    // physFormat::fits_check_error(status);
#endif
    DEBUG("out of here");
    return retVec;
}

std::vector <physD> physFormat::phys_resurrect_binary(std::string fname) {

    std::vector <physD> imagelist;
    std::ifstream ifile(fname.c_str(), std::ios::in | std::ios::binary);
    int ret;
    while(ifile.peek()!=-1) {

        physD datamatrix;
        DEBUG("here");

        ret=physFormat::phys_resurrect_binary(datamatrix,ifile);
        if (ret>=0 && datamatrix.getSurf()>0) {
            imagelist.push_back(datamatrix);
        }

    }
    ifile.close();
    return imagelist;
}

int
physFormat::phys_resurrect_binary(physD& my_phys, std::ifstream &ifile) {
    binary_block block;
    int ret=phys_read_binary(my_phys, ifile, block);
    if (ret<0) return ret;
    phys_inflate_binary(my_phys, block);
    return 0;
}

// properties, size and compressed data (in file order); allocates the image
int physFormat::phys_read_binary(physD& my_phys, std::ifstream &ifile, binary_block &block) {

    if (ifile.fail() || ifile.eof()) {
        throw phys_fileerror("istream error");
        return -1;
    }

    my_phys.prop.loader(ifile);

#ifdef __phys_debug
    my_phys.prop.dumper(std::cerr);
#endif

    // w/h/size binary read
    int my_w, my_h, buffer_size;
    ifile.read((char *)&my_w, sizeof(int));
    ifile.read((char *)&my_h, sizeof(int));
    ifile.read((char *)&buffer_size, sizeof(int));

    DEBUG("w: "<<my_w);
    DEBUG("h: "<<my_h);
    DEBUG("s: "<<buffer_size);

    if (ifile.fail() || my_w<=0 || my_h<=0 || buffer_size<=0) return -1;
    // incompressible data can be (slightly) bigger than the raw image
    size_t raw_size=(size_t)my_w*my_h*sizeof(double);
    if ((size_t)buffer_size > compressBound(raw_size)+64) return -1; // this should not happend

    block.data.reset(new unsigned char[buffer_size]);
    block.size=buffer_size;
    ifile.read((char*)block.data.get(), buffer_size);
    if (ifile.fail()) return -1;

    std::string line;
    getline(ifile,line);

    my_phys.resize(my_w,my_h);
    return 0;
}

// gunzip into the image allocated by phys_read_binary (thread safe)
void physFormat::phys_inflate_binary(physD& my_phys, const binary_block &block) {
    z_stream strm;

    strm.zalloc = Z_NULL;
    strm.zfree  = Z_NULL;
    strm.opaque = Z_NULL;
    int status = inflateInit2 (&strm,windowBits | GZIP_ENCODING);
    if (status < 0) {
        std::ostringstream oss;
        oss << "Zlib inflateInit2 : got a bad status of " << status;
        throw phys_fileerror(oss.str());
    }

    strm.next_in = block.data.get();
    strm.avail_in = block.size;
    strm.next_out = (unsigned char *)my_phys.Timg_buffer;
    strm.avail_out = my_phys.getSurf()*sizeof(double);
    status = inflate (&strm, Z_SYNC_FLUSH);
    inflateEnd (& strm);
    if (status < 0) {
        std::ostringstream oss;
        oss << "Zlib inflate : got a bad status of " << status;
        throw phys_fileerror(oss.str());
    }
    if (status != Z_STREAM_END) {
        // older versions could write a truncated stream: keep what is there
        WARNING("Zlib inflate: incomplete data for " << my_phys.getName());
    }

    my_phys.setType(PHYS_FILE);
    my_phys.TscanBrightness();
}

// old implementation
// int
// physFormat::phys_resurrect_binary(physD& my_phys, std::ifstream &ifile) {
//
//     if (ifile.fail() || ifile.eof()) {
//         throw phys_fileerror("istream error");
//         return -1;
//     }
//
//     my_phys.prop.loader(ifile);
//
// #ifdef __phys_debug
//     my_phys.prop.dumper(std::cerr);
// #endif
//
//     // w/h/size binary read
//     int my_w, my_h, buffer_size;
//     ifile.read((char *)&my_w, sizeof(int));
//     ifile.read((char *)&my_h, sizeof(int));
//     ifile.read((char *)&buffer_size, sizeof(int));
//
//     DEBUG("w: "<<my_w);
//     DEBUG("h: "<<my_h);
//     DEBUG("s: "<<buffer_size);
//
//     if (buffer_size>(int) (my_w*my_h*sizeof(double))) return -1; // this should not happend
//
//     my_phys.resize(my_w,my_h);
//     std::vector<unsigned char> in(buffer_size);
//     ifile.read((char*)&in[0], buffer_size);
//
//
//     z_stream strm;
//
//     strm.zalloc = Z_NULL;
//     strm.zfree  = Z_NULL;
//     strm.opaque = Z_NULL;
//     int status;
//     status = inflateInit2 (&strm,windowBits | GZIP_ENCODING);
//     if (status < 0) {
//         std::ostringstream oss;
//         oss << "Zlib inflateInit2 : got a bad status of " << status;
//         throw phys_fileerror(oss.str());
//         return (EXIT_FAILURE);
//     }
//
//     strm.next_in = &in[0];
//     strm.avail_in = buffer_size;
//     strm.next_out = (unsigned char *)my_phys.Timg_buffer;
//     strm.avail_out = my_phys.getSurf()*sizeof(double);
//     status = inflate (&strm, Z_SYNC_FLUSH);
//     if (status < 0) {
//         std::ostringstream oss;
//         oss << "Zlib inflate : got a bad status of " << status;
//         throw phys_fileerror(oss.str());
//         return (EXIT_FAILURE);
//     }
//     inflateEnd (& strm);
//
//     my_phys.setType(PHYS_FILE);
//
//     //	ifile.read((char *)my_phys.Timg_buffer, my_phys.getSurf()*sizeof(double));
//     my_phys.TscanBrightness();
//
//     std::string line;
//     getline(ifile,line);
//
//     DEBUG(line);
//     return 0;
// }

void physFormat::phys_open_RAW(physD * my_phys, int kind, int skipbyte, bool endian){
    // std::ifstream ifile(my_phys->getName().c_str(), std::ios::in | std::ios::binary);
    // the file is the source of the image (the long name is a label); the name for the callers that don't set it
    std::string fname=my_phys->getFromName();
    if (fname.empty() || fname=="(undefined)") fname=my_phys->getName();
    std::ifstream ifile(fname.c_str(), std::ios::in | std::ios::binary);
    if (!ifile.fail()) {
        my_phys->prop["raw-skip"]=skipbyte;
        my_phys->prop["raw-endian"]= endian? 1:0;
        my_phys->prop["raw-kind"]= endian? 1:0;

        if (my_phys!=nullptr && my_phys->getSurf()>0) {

            ifile.seekg(skipbyte);
            if (ifile.fail() || ifile.eof()) throw phys_fileerror("Not enough space on file");
            int bpp=0;

            DEBUG (my_phys->getSurf());
            switch (kind) {
                case 0: bpp=sizeof(unsigned char);      my_phys->prop["raw-kind"]= "unsigned char";     break;
                case 1: bpp=sizeof(signed char);        my_phys->prop["raw-kind"]= "signed char";       break;
                case 2: bpp=sizeof(unsigned short);     my_phys->prop["raw-kind"]= "unsigned short";    break;
                case 3: bpp=sizeof(signed short);       my_phys->prop["raw-kind"]= "signed short";      break;
                case 4: bpp=sizeof(unsigned int);       my_phys->prop["raw-kind"]= "unsigned int";      break;
                case 5: bpp=sizeof(signed int);         my_phys->prop["raw-kind"]= "signed int";        break;
                case 6: bpp=sizeof(float);              my_phys->prop["raw-kind"]= "float";             break;
                case 7: bpp=sizeof(double);             my_phys->prop["raw-kind"]= "double";            break;
                default: kind=-1;
            }

            if (kind!=-1) {

                std::vector<char> buffer(bpp*my_phys->getSurf());
                ifile.read(&buffer[0], buffer.size());
                ifile.close();
                for (unsigned int i=0;i<my_phys->getSurf();i++) {
                    switch (kind) {
                        case 0: {
                                unsigned char buf = *((unsigned char*)(&buffer[i*bpp]));
                                my_phys->set(i,endian ? swap_endian<unsigned char>(buf) : buf);
                                break;
                            }
                        case 1: {
                                signed char buf = *((signed char*)(&buffer[i*bpp]));
                                my_phys->set(i,endian ? swap_endian<signed char>(buf) : buf);
                                break;
                            }
                        case 2: {
                                unsigned short buf = *((unsigned short*)(&buffer[i*bpp]));
                                my_phys->set(i,endian ? swap_endian<unsigned short>(buf) : buf);
                                break;
                            }
                        case 3: {
                                signed short buf = *((signed short*)(&buffer[i*bpp]));
                                my_phys->set(i,endian ? swap_endian<signed short>(buf) : buf);
                                break;
                            }
                        case 4: {
                                unsigned int buf = *((unsigned int*)(&buffer[i*bpp]));
                                my_phys->set(i,endian ? swap_endian<unsigned int>(buf) : buf);
                                break;
                            }
                        case 5: {
                                signed int buf = *((signed int*)(&buffer[i*bpp]));
                                my_phys->set(i,endian ? swap_endian<signed int>(buf) : buf);
                                break;
                            }
                        case 6: {
                                float buf = *((float*)(&buffer[i*bpp]));
                                my_phys->set(i,endian ? swap_endian<float>(buf) : buf);
                                break;
                            }
                        case 7: {
                                double buf = *((double*)(&buffer[i*bpp]));
                                my_phys->set(i,endian ? swap_endian<double>(buf) : buf);
                                break;
                            }
                    }
                }

                my_phys->TscanBrightness();
            } else {
                throw phys_fileerror("Unknown kind of data");
            }
        } else {
            throw phys_fileerror("Empty size");
        }
    } else {
        my_phys->resize(0,0);
        throw phys_fileerror("Can't open file "+fname);
    }
    DEBUG("exit phys_open_RAW");
}
//! open HDF4 file (works for: Omega LLR  visar images)
std::vector <physD> physFormat::phys_open_HDF4(std::string fname) {
    std::vector <physD> imagelist;
    DEBUG("HERE");
#if defined(HAVE_LIBMFHDF) || defined(HAVE_LIBMFHDFDLL)
    DEBUG("HERE2");
    int32 sd_id, sds_id, n_datasets, n_file_attrs, index,status ;
    int32 dim_sizes[3];
    int32 rank, num_type, attributes;
    int32 i;

    char name[64];

    physD background;
    /* Open the file and initiate the SD interface. */
    sd_id = SDstart(fname.c_str(), DFACC_READ);
    if (sd_id != FAIL) {
        /* Determine the contents of the file. */
        SDfileinfo(sd_id, &n_datasets, &n_file_attrs);
        DEBUG(5,"datasets " << n_datasets);
        for (index = 0; index < n_datasets; index++) {
            DEBUG(5,"Image number " << index);
            sds_id = SDselect(sd_id, index);
            SDgetinfo(sds_id, name, &rank, dim_sizes, &num_type, &attributes);
            DEBUG(5,"	  rank " << rank << " attributes " << attributes << " : " << num_type);
            for (i=0;i<rank;i++) {
                DEBUG(5,"	  " << i << " = " << dim_sizes[i]);
            }

            int surf=1;
            std::vector<int32> start(rank);
            std::vector<int32> edges(rank);
            for (i=0;i<rank;i++) {
                surf*=dim_sizes[i];
                start[i]=0;
                edges[i]=dim_sizes[i];
            }
            std::vector<char> data;
            switch (num_type) {
                case DFNT_CHAR:
                case DFNT_UCHAR:
                case DFNT_INT8:
                case DFNT_UINT8:
                    data.resize(surf*sizeof(char));
                    break;
                case DFNT_FLOAT32:
                    data.resize(surf*sizeof(float));
                    break;
                case DFNT_FLOAT64:
                    data.resize(surf*sizeof(double));
                    break;
                case DFNT_INT16:
                case DFNT_UINT16:
                    data.resize(surf*sizeof(short));
                    break;
                case DFNT_INT32:
                case DFNT_UINT32:
                    data.resize(surf*sizeof(int));
                    break;
            }

            if (data.size()>0) {
                status=SDreaddata(sds_id,start.data(),nullptr,edges.data(),(VOIDP)&data[0]);
                if (status!=FAIL && rank>1) {
                    int numMat=(rank==2?1:dim_sizes[0]);
                    if (dim_sizes[rank-1]*dim_sizes[rank-2]>0) {
                        DEBUG(5,"	  num mat " << numMat << " " << dim_sizes[rank-1]<< " x " << dim_sizes[rank-2]);
                        for (i=0;i<numMat;i++) {
                            DEBUG(5,"	  mat " << i);
                            physD phys(dim_sizes[rank-1],dim_sizes[rank-2],0.0,"hdf4");
                            for (size_t k=0;k<phys.getSurf();k++) {
                                switch (num_type) {
                                    case DFNT_CHAR :
                                        phys.set(k,((char *)&data[0])[k+i*dim_sizes[1]*dim_sizes[2]]);
                                        break;
                                    case DFNT_UCHAR:
                                        phys.set(k,((unsigned char *)&data[0])[k+i*dim_sizes[1]*dim_sizes[2]]);
                                        break;
                                    case DFNT_INT8:
                                        phys.set(k,(int)((char *)&data[0])[k+i*dim_sizes[1]*dim_sizes[2]]);
                                        break;
                                    case DFNT_UINT8:
                                        phys.set(k,(int)((unsigned char *)&data[0])[k+i*dim_sizes[1]*dim_sizes[2]]);
                                        break;
                                    case DFNT_FLOAT32:
                                        phys.set(k,(float) ((float *)&data[0])[k+i*dim_sizes[1]*dim_sizes[2]]);
                                        break;
                                    case DFNT_FLOAT64:
                                        phys.set(k,((double *)&data[0])[k+i*dim_sizes[1]*dim_sizes[2]]);
                                        break;
                                    case DFNT_INT16:
                                        phys.set(k,((short *)&data[0])[k+i*dim_sizes[1]*dim_sizes[2]]);
                                        break;
                                    case DFNT_UINT16:
                                        phys.set(k,((unsigned short *)&data[0])[k+i*dim_sizes[1]*dim_sizes[2]]);
                                        break;
                                    case DFNT_INT32:
                                        phys.set(k,((int *)&data[0])[k+i*dim_sizes[1]*dim_sizes[2]]);
                                        break;
                                    case DFNT_UINT32:
                                        phys.set(k,((unsigned int *)&data[0])[k+i*dim_sizes[1]*dim_sizes[2]]);
                                        break;
                                }
                            }
                            double origin[2];
                            int attr_origin=SDfindattr(sds_id, "physOrigin");
                            if (attr_origin!=-1) {
                                if (SDreadattr(sds_id,attr_origin,origin)==0) phys.set_origin(origin[0],origin[1]);
                            }
                            double scale[2];
                            int attr_scale=SDfindattr(sds_id, "physScale");
                            if (attr_scale!=-1) {
                                if (SDreadattr(sds_id,attr_scale,scale)==0) phys.set_scale(scale[0],scale[1]);
                            }
                            if (i==1 && background.getSurf()==0) {
                                background=phys;
                            } else {
                                imagelist.push_back(phys);
                            }
                        }

                    }
                }
            }

            SDendaccess(sds_id);
        }

        if (background.getSurf() > 0 ) {
            for (auto& it : imagelist) {
                it = it -background;
            }
        }

        /* Terminate access to the SD interface and close the file. */
        SDend(sd_id);
    }
#endif
    return imagelist;
}


void physFormat::phys_write_HDF4(physD *phys, const char* fname) {
#if defined(HAVE_LIBMFHDF) || defined(HAVE_LIBMFHDFDLL)
    if (phys) {
        intn istat=0;
        int32 sd_id = SDstart(fname, DFACC_CREATE);
        if (sd_id != FAIL) {
            int32 start[2] ={0,0};
            int32 dimsizes[2] = {static_cast<int32>(phys->getH()), static_cast<int32>(phys->getW())};
            int32 sds_id=SDcreate(sd_id, phys->getName().c_str(), DFNT_FLOAT64, 2, dimsizes);
            comp_info c_info;
            c_info.deflate.level=6;
            istat+=SDsetcompress(sds_id, COMP_CODE_DEFLATE, &c_info);
            istat+=SDwritedata(sds_id, start, nullptr, dimsizes, (VOIDP)phys->Timg_buffer);
            double data[2] ={phys->get_origin().x(), phys->get_origin().y()};
            istat+=SDsetattr(sds_id, "physOrigin", DFNT_FLOAT64, 2, data);
            double scale[2] = {phys->get_scale().x(), phys->get_scale().y()};
            istat+=SDsetattr(sds_id, "physScale", DFNT_FLOAT64, 2, scale);
            istat+=SDendaccess(sds_id);
            istat += SDend(sd_id);
        }

        if (istat!=0) {
            std::stringstream oss;
            oss<<"Error writing Hdf4 file: " << istat;
            throw phys_fileerror(oss.str());
        }
    }
#else
    WARNING("phys_write_HDF4: was not compiled with hdf4 enabled");
#endif
}

int inflate(FILE *source, FILE *dest)
{
    int ret;
    unsigned have;
    z_stream strm;
    std::vector<unsigned char> in(CHUNK), out(CHUNK);
    
    /* allocate inflate state */
    strm.zalloc = Z_NULL;
    strm.zfree = Z_NULL;
    strm.opaque = Z_NULL;
    strm.avail_in = 0;
    strm.next_in = Z_NULL;
    ret = inflateInit2 (&strm,windowBits | GZIP_ENCODING);
    if (ret != Z_OK)
        return ret;
    
    /* decompress until deflate stream ends or end of file */
    do {
        strm.avail_in = fread(&in[0], 1, CHUNK, source);
        if (ferror(source)) {
            (void)inflateEnd(&strm);
            return Z_ERRNO;
        }
        if (strm.avail_in == 0)
            break;
        strm.next_in = &in[0];
        
        /* run inflate() on input until output buffer not full */
        do {
            strm.avail_out = CHUNK;
            strm.next_out = &out[0];
            ret = inflate(&strm, Z_NO_FLUSH);
            assert(ret != Z_STREAM_ERROR);  /* state not clobbered */
            switch (ret) {
                case Z_NEED_DICT:
                    ret = Z_DATA_ERROR;     /* and fall through */
                    break;
                case Z_DATA_ERROR:
                case Z_MEM_ERROR:
                    (void)inflateEnd(&strm);
                    return ret;
            }
            have = CHUNK - strm.avail_out;
            if (fwrite(&out[0], 1, have, dest) != have || ferror(dest)) {
                (void)inflateEnd(&strm);
                return Z_ERRNO;
            }
        } while (strm.avail_out == 0);
        
        /* done when inflate() says it's done */
    } while (ret != Z_STREAM_END);
    
    /* clean up and return */
    (void)inflateEnd(&strm);
    return ret == Z_STREAM_END ? Z_OK : Z_DATA_ERROR;
}

std::string physFormat::gunzip (std::string filezipped) {

    std::string fileunzipped=filezipped;
    size_t last_idx = filezipped.find_last_of(".");
    
    if (std::string::npos == last_idx) return std::string();
    
    fileunzipped.erase(last_idx,filezipped.size());
    
    DEBUG(fileunzipped);
    
    FILE *filein;
    filein = fopen(filezipped.c_str(),"rb");
    if (filein == nullptr) return std::string();
    
    FILE *fileout;
    fileout = fopen(fileunzipped.c_str(),"wb");
    if (fileout == nullptr) return std::string();
    
    if (inflate(filein, fileout) != Z_OK ) {
        unlink(fileunzipped.c_str());
        return std::string();
    }
    fclose(filein);
    fclose(fileout);
    return fileunzipped;
}

std::vector <physD> physFormat::phys_open_shimadzu(std::string fname) {
    std::vector <physD> retPhys;

    unsigned int w=400;
    unsigned int h=250;
    unsigned int z=256;

    std::ifstream ifile(fname.c_str(), std::ios::in | std::ios::binary);

    std::streampos fsize = ifile.tellg();
    ifile.seekg( 0, std::ios::end );
    fsize = ifile.tellg() - fsize;

    unsigned int skip = static_cast<unsigned int>(fsize)-sizeof(unsigned short)*h*w*z;
    ifile.seekg(skip);

    std::vector<unsigned short> buffer(w*h);
    for (unsigned int i=0;i<z;i++){
        physD iimage(400,200,0.0,std::to_string(i));
        ifile.read((char *)&buffer[0],buffer.size()*sizeof(unsigned short));
#pragma omp parallel for
        for (unsigned int ii=0; ii<iimage.getSurf(); ii++)
            iimage.set(ii, buffer[ii]);
        retPhys.push_back(iimage);
    }
    return retPhys;
}

std::vector <physD> physFormat::phys_open(std::string fname, bool separate_rgb) {
    std::vector <physD> retPhys;
    size_t last_idx=0;

    std::string ext=fname;
    last_idx = fname.find_last_of(".");
    if (std::string::npos != last_idx) {
        ext.erase(0,last_idx + 1);
    }

    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

    DEBUG(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> " << fname << " " << ext);


    std::string name=fname;
    last_idx = fname.find_last_of("\\/");
    if (std::string::npos != last_idx) {
        name.erase(0,last_idx + 1);
    }

    DEBUG(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> " << name << " " << ext);

    if (ext=="txt") {
        retPhys.push_back(physDouble_txt(fname.c_str()));
#ifdef HAVE_LIBHDF5
    } else if (ext=="h5" || ext=="hdf5") {
        // the image written by neutrino (the dataset "neutrino"), nothing for other HDF5 files
        physD image;
        std::string error;
        if (nHdf5::hasImage(fname, "neutrino")) {
            if (!nHdf5::readImage(fname, "neutrino", image, error)) throw phys_fileerror(error);
            retPhys.push_back(std::move(image));
        }
#endif
    } else if (ext.substr(0,3)=="tif"|| ext=="gel") {
        retPhys=physFormat::phys_open_tiff(fname, separate_rgb);
    } else if (ext=="spe") {
        retPhys=physFormat::phys_open_spe(fname);
    } else if (ext=="dat") {
        // Shimadzu HPV raw data (256 frames of 400x250 16-bit), otherwise text (as written by Neutrino)
        std::ifstream probe(fname, std::ios::binary | std::ios::ate);
        const std::streamoff shimadzu_size=static_cast<std::streamoff>(sizeof(unsigned short))*400*250*256;
        if (probe.good() && probe.tellg()>=shimadzu_size) {
            retPhys=physFormat::phys_open_shimadzu(fname);
        } else {
            retPhys.push_back(physDouble_txt(fname.c_str()));
        }
    } else if (ext=="pcoraw") {
        retPhys=physFormat::phys_open_pcoraw(fname);
    } else if (ext=="inf") {
        retPhys=physFormat::phys_open_inf(fname);
    } else if (ext=="sif") {
        retPhys.push_back(physFormat::physInt_sif(fname.c_str()));
    } else if (ext=="b16") {
        retPhys.push_back(physFormat::physShort_b16(fname.c_str()));
    } else if (ext=="img") {
        DEBUG("++++++++++ calling physDouble_img");
        retPhys.push_back(physFormat::physDouble_img(fname));
        DEBUG("++++++++++ end calling physDouble_img");
    } else if (ext=="imd" || ext=="imi") {
        retPhys.push_back(physFormat::physUint_imd(fname.c_str()));
    } else if (ext.substr(0,3)=="fit") {
        retPhys=physFormat::phys_open_fits(fname);
    } else if (ext=="hdf") {
        retPhys=physFormat::phys_open_HDF4(fname);
    } else if (ext=="neu") {
        retPhys=physFormat::phys_resurrect_binary(fname);
    } else if (ext=="gz") {
        std::string filenameunzipped = physFormat::gunzip(fname);
        if ((!filenameunzipped.empty()) && (filenameunzipped!=fname)) {
            std::vector <physD> imagelist=physFormat::phys_open(filenameunzipped);
            unlink(filenameunzipped.c_str());
            for (auto& it : imagelist) {
                it.setName("");
                it.setShortName("");
            }
            retPhys.insert(retPhys.end(), imagelist.begin(), imagelist.end());
        }
        DEBUG(filenameunzipped);
    }
    
    for (size_t i=0;i<retPhys.size();i++) {

        std::ostringstream ss;
        if (retPhys.size()>1) {
            ss << i << " ";
        }

        DEBUG( "<" << retPhys[i].getName() << "> <" <<  retPhys[i].getShortName() << ">");

        // if Name and ShortName are set, don't change them
        if (retPhys[i].getName().empty())
            retPhys[i].setName(ss.str()+fname);

        if (retPhys[i].getShortName().empty())
            retPhys[i].setShortName(ss.str()+name);

        DEBUG( "<" << retPhys[i].getName() << "> <" <<  retPhys[i].getShortName() << ">");

        if (retPhys[i].getFromName().empty())
            retPhys[i].setFromName(fname);

        retPhys[i].setType(PHYS_FILE);
    }
    DEBUG("<<<<<<<<<<<<<<<<<<<<");
    return retPhys;
}

bool physFormat::phys_can_open(std::string fname) {
    const size_t dot = fname.find_last_of('.');
    if (dot == std::string::npos) return false;
    std::string ext = fname.substr(dot + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

    if (ext == "hdf") {
        // HDF4: an HDF5 file can have the same extension
        char magic[4] = {0, 0, 0, 0};
        std::ifstream ifile(fname.c_str(), std::ios::in | std::ios::binary);
        ifile.read(magic, 4);
        if (!ifile || std::string(magic, 4) != "\x0e\x03\x13\x01") return false;
    }
#ifdef HAVE_LIBCFITSIO
    if (ext.substr(0,3) == "fit") {
        // phys_open_fits reads the 2D images (not the cubes nor the tables)
        fitsfile *fptr = nullptr;
        int status = 0;
        bool found = false;
        if (!fits_open_file(&fptr, fname.c_str(), READONLY, &status)) {
            while (!status && !found) {
                int hdutype = 0, naxis = 0;
                fits_get_hdu_type(fptr, &hdutype, &status);
                if (hdutype == IMAGE_HDU) fits_get_img_dim(fptr, &naxis, &status);
                found = !status && naxis == 2;
                if (!found) fits_movrel_hdu(fptr, 1, nullptr, &status); // END_OF_FILE after the last one
            }
            status = 0;
            fits_close_file(fptr, &status);
        }
        fits_clear_errmsg();
        return found;
    }
#endif
#ifdef HAVE_LIBHDF5
    // an HDF5 file is an image for neutrino if written by it (the dataset "neutrino"); the others are trees of data
    // (the plugin OpenHDF5 shows them)
    if (ext == "h5" || ext == "hdf5") return nHdf5::hasImage(fname, "neutrino");
#endif
    if (ext.substr(0,3) == "tif") ext = "tif";
    const std::vector<std::string> formats = phys_image_open_formats();
    return std::find(formats.begin(), formats.end(), ext) != formats.end();
}

std::vector<std::string> physFormat::phys_image_open_formats() {

    std::vector<std::string> retval=phys_image_save_formats();

    retval.insert(retval.end(), {"spe", "pcoraw", "inf", "sif", "b16", "img", "imd", "imi", "gz", "dat"});

    return retval;
}

std::vector<std::string> physFormat::phys_image_save_formats() {

    std::vector<std::string> retval={"neu", "txt"};

#ifdef HAVE_LIBTIFF
    retval.push_back("tif");
    retval.push_back("tiff");
    retval.push_back("gel");
#endif
#ifdef HAVE_LIBCFITSIO
    retval.push_back("fits");
#endif
#if defined(HAVE_LIBMFHDF) || defined(HAVE_LIBMFHDFDLL)
    retval.push_back("hdf");
#endif
#ifdef HAVE_LIBHDF5
    retval.push_back("h5");
    retval.push_back("hdf5");
#endif

    return retval;
}
