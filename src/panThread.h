#include <QtCore>
#include "nPhysImageF.h"

#ifndef panThread_H_
#define panThread_H_

class panThread : public QThread {
    Q_OBJECT
public:
	panThread();
    ~panThread(){}
	
    void setThread(void *iparams, void (*ifunc)(void *, phys_progress &));
    void run();
	void stop();
    
    // steps done, read by the GUI thread for the progress bar; -1: stopped (by the user or by an error)
    phys_progress n_iter;
    // the calculation threw: err_message is its message (n_iter is -1 too, the callers don't chain on the results)
    bool failed;
    QString err_message;

private:
    void *params;
    void (*calculation_function)(void *, phys_progress &);

};
#endif
