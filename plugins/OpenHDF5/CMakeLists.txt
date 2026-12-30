# the HDF5 code is in nPhysImage (nPhysHdf5, linked with HDF5 if found): the plugin is the browser of the files
find_package(HDF5 COMPONENTS C QUIET)
if (HDF5_FOUND)
    ADD_NEUTRINO_PLUGIN()
else()
    message (STATUS "Cannot find HDF5: plugin discarded")
endif()
