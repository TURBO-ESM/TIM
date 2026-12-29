# Runs one case of an abort-test program under MPI and then prints what its ranks
# wrote, for ctest to match:
#   cmake -DLOG=<prefix> -P run_abort_test.cmake -- <mpiexec command...>
# Each rank writes its output to <prefix>.rank<r> instead of passing it through
# the MPI launcher, because the launcher may drop output that is still on its
# way when MPI_Abort ends the job.

set(command)
set(after_dashes FALSE)
math(EXPR last "${CMAKE_ARGC} - 1")
foreach(n RANGE ${last})
  if(after_dashes)
    list(APPEND command "${CMAKE_ARGV${n}}")
  elseif(CMAKE_ARGV${n} STREQUAL "--")
    set(after_dashes TRUE)
  endif()
endforeach()

get_filename_component(log_dir "${LOG}" DIRECTORY)
file(MAKE_DIRECTORY "${log_dir}")
file(GLOB old_logs "${LOG}.rank*")
if(old_logs)
  file(REMOVE ${old_logs})
endif()

set(ENV{TIM_ABORT_TEST_LOG} "${LOG}")
execute_process(COMMAND ${command})

file(GLOB logs "${LOG}.rank*")
if(logs)
  list(SORT logs)
  execute_process(COMMAND ${CMAKE_COMMAND} -E cat ${logs})
endif()
