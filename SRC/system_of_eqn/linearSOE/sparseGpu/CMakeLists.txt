#==============================================================================
#
#        OpenSees -- Open System For Earthquake Engineering Simulation
#                Pacific Earthquake Engineering Research Center
#
#==============================================================================

target_sources(OPS_SysOfEqn
  PRIVATE
    SparseGenGpuLinSOE.cpp
    SparseGenGpuLinSolver.cpp
    SparseGenGpuAccelerator.cpp
  PUBLIC
    SparseGenGpuLinSOE.h
    SparseGenGpuLinSolver.h
    SparseGenGpuAccelerator.h
)

target_include_directories(OPS_SysOfEqn PUBLIC ${CMAKE_CURRENT_LIST_DIR})
