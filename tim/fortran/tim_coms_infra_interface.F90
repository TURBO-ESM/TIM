module tim_coms_infra_interface

use iso_fortran_env,         only : int32, int64
use iso_c_binding,           only : c_int64_t, c_size_t, c_ptr, c_null_ptr, c_loc, c_int
use iso_c_binding,           only : c_double
use turbotmp_bridge_c_types, only : RealArray_c
implicit none
private

public :: tim_chksum
public :: tim_sum, tim_max

interface tim_chksum_c
  function tim_chksum_c(field, mask_ptr) bind(c, name="tim_chksum_c")
    import c_ptr, c_int64_t, c_size_t, RealArray_C
    integer(c_int64_t)                        :: tim_chksum_c
    type(RealArray_C),             intent(in) :: field
    type(c_ptr),            value, intent(in) :: mask_ptr
  end function tim_chksum_c
end interface tim_chksum_c

interface
  !> C entry point for TIM::sum over one integer.
  subroutine tim_sum_int_c(value) bind(c, name="tim_sum_int_c")
    import c_int
    integer(c_int), intent(inout) :: value !< The value, the sum across PEs upon return
  end subroutine tim_sum_int_c

  !> C entry point for TIM::sum over a list of 64-bit integers.
  subroutine tim_sum_int64_c(values, count) bind(c, name="tim_sum_int64_c")
    import c_int64_t
    integer(c_int64_t), intent(inout) :: values(*) !< The values, the sums across PEs upon return
    integer(c_int64_t), value, intent(in) :: count !< The number of values
  end subroutine tim_sum_int64_c

  !> C entry point for TIM::max over a list of reals.
  subroutine tim_max_double_c(values, count) bind(c, name="tim_max_double_c")
    import c_double, c_int64_t
    real(c_double),     intent(inout) :: values(*) !< The values, the maxima across PEs upon return
    integer(c_int64_t), value, intent(in) :: count !< The number of values
  end subroutine tim_max_double_c
end interface

!> Sum across all PEs, in place (FMS mpp_sum without a pelist). Collective.
interface tim_sum
  module procedure tim_sum_int32_0d
  module procedure tim_sum_int64_1d
  module procedure tim_sum_int64_2d
end interface tim_sum

!> Maximum across all PEs, in place (FMS mpp_max without a pelist). Collective.
interface tim_max
  module procedure tim_max_real_1d
end interface tim_max

interface tim_chksum
  module procedure tim_chksum_real_0d
  module procedure tim_chksum_real_nd
end interface tim_chksum

contains

function tim_chksum_real_0d(field, mask_val) result(chksum)
  real,              target, intent(in) :: field               !< Input scalar
  real,    optional, target, intent(in) :: mask_val            !< FMS mask value
  type(RealArray_C)                     :: field_in
  type(c_ptr)                           :: mask_loc !< c pointers to field and mask
  integer(kind=int64)                   :: chksum              !< checksum of array
  integer(c_int), target :: shp(1), lb(1), ub(1)

  shp=1; lb=1; ub=1
  field_in%data  = c_loc(field)
  field_in%shape = c_loc(shp)
  field_in%lb    = c_loc(lb)
  field_in%ub    = c_loc(ub)
  field_in%rank  = 1

  mask_loc = c_null_ptr
  if(present(mask_val)) mask_loc = c_loc(mask_val)

  chksum = tim_chksum_c(field_in, mask_loc)
end function tim_chksum_real_0d

function tim_chksum_real_nd(field, mask_val) result(chksum)
  type(RealArray_C),          intent(in) :: field               !< Input array
  real,     optional, target, intent(in) :: mask_val            !< FMS mask value
  type(c_ptr)                            :: mask_loc !< c pointers to field and mask
  integer(kind=int64)                    :: chksum              !< checksum of array

  mask_loc = c_null_ptr
  if(present(mask_val)) mask_loc = c_loc(mask_val)

  chksum = tim_chksum_c(field, mask_loc)
end function tim_chksum_real_nd

!> Sum an integer across all PEs, in place.
subroutine tim_sum_int32_0d(field)
  integer(kind=int32), intent(inout) :: field !< Value on this PE, and the sum across PEs upon return
  integer(c_int) :: value

  value = int(field, c_int)
  call tim_sum_int_c(value)
  field = int(value, int32)
end subroutine tim_sum_int32_0d

!> Sum each of the first length elements of field across all PEs, in place.
subroutine tim_sum_int64_1d(field, length)
  integer(kind=int64), dimension(:), intent(inout) :: field  !< The values to add, the sums upon return
  integer,                           intent(in)    :: length !< Number of elements in field to add

  if (length == 0) return  ! A negative length is passed on, so the C side aborts.
  call tim_sum_int64_c(field(1:length), int(length, c_int64_t))
end subroutine tim_sum_int64_1d

!> Sum each of the first length elements of field, in array element order,
!! across all PEs, in place. A section that is not contiguous is copied in
!! and out by the compiler.
subroutine tim_sum_int64_2d(field, length)
  integer(kind=int64), dimension(:,:), intent(inout) :: field  !< The values to add, the sums upon return
  integer,                             intent(in)    :: length !< Number of elements in field to add,
                                                               !! usually the product of the array sizes

  if (length == 0) return  ! A negative length is passed on, so the C side aborts.
  call tim_sum_int64_c(field, int(length, c_int64_t))
end subroutine tim_sum_int64_2d

!> Take the maximum of each of the first length elements of field across all
!! PEs, in place. The values pass through a c_double buffer, so default reals
!! of either kind (r4 or r8 builds) can be reduced.
subroutine tim_max_real_1d(field, length)
  real, dimension(:), intent(inout) :: field  !< The values to compare, the maxima upon return
  integer,            intent(in)    :: length !< Number of elements in field to compare
  real(c_double) :: buffer(max(length, 0))

  if (length == 0) return  ! A negative length is passed on, so the C side aborts.
  buffer(:) = real(field(1:length), c_double)
  call tim_max_double_c(buffer, int(length, c_int64_t))
  field(1:length) = real(buffer(:), kind(field))
end subroutine tim_max_real_1d

end module tim_coms_infra_interface

