target_sources(OPS_SysOfEqn
  PRIVATE
    EBELinSOE.cpp
    EBEPCGSolver.cpp
  PUBLIC
    EBELinSOE.h
    EBEPCGSolver.h
)

target_include_directories(OPS_SysOfEqn PUBLIC ${CMAKE_CURRENT_LIST_DIR})
