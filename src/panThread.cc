#include <string>
#include <iostream>
#include "panThread.h"
#include "nPhysD.h"

#include <QMessageBox>
#include <QApplication>

panThread::panThread() : 
    n_iter(-1),
    failed(false),
    params(nullptr),
    calculation_function(nullptr)
{
    DEBUG("creator");
}

void panThread::setThread(void *iparams, void (*ifunc)(void *, phys_progress &)) {
    DEBUG(">>>>>>>>>>>>>>> Setting thread param:" << iparams << " func:" << ifunc);
    params = iparams;
    calculation_function = ifunc;
    failed = false;
    err_message.clear();
}

void panThread::run() {
    if (calculation_function==nullptr) {
        WARNING("Problems getting calculation_function");
        return;
    }
    DEBUG("[nGenericPan] pan thread running...");
    try {
        (*calculation_function)(params, n_iter);
    } catch (std::exception &e) {
        err_message=QString::fromStdString(e.what());
        failed=true;
        n_iter=-1;
    } catch (...) {
        err_message=tr("Unknown error in the calculation");
        failed=true;
        n_iter=-1;
    }
    DEBUG("[nGenericPan] pan thread finished");
}

void panThread::stop() {
    DEBUG("[nGenericPan] pan thread killed");
    // only the flag: the calculation checks it at its next step (params and function are still in use)
    n_iter = -1;
}
