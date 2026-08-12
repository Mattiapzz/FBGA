#pragma once

#include <utils/types.hh>

#include <algorithm>
#include <vector>
#include <string>

namespace fb::utils
{

  // Enum to understand if a segment is of type forward (1) or backward (2) or transitions (3) or unknown (0)
  enum class SegmentType
  {
    FORWARD = 1,
    BACKWARD = 2,
    TRANSITION = 3,
    FORWARD_NAN = 4,
    BACKWARD_NAN = 5,
    TRANSITION_NAN = 6,
    YELLOWFLAG = 7,
    YELLOWFLAG_NAN = 8,
    UNKNOWN = 0
  };

  // Templated on T (not just `real`) so these can also run with an AD scalar type
  // (e.g. autodiff::var) when FBGA_ENABLE_AUTODIFF is ON -- see fbga/fb2d.hh.
  template <class T>
  T clip(const T &x, const T &a, const T &b)
  {
    return std::min(std::max(x, a), b);
  }

  template <class T>
  T piramid(const T &x, const T &y)
  {
    // Name each term (collapse to T) before the std::max({...}) comparison -- comparing
    // raw, un-collapsed expression-template results directly (as the four terms would be
    // if left inline) resolves to pointer-identity comparison for an AD scalar type whose
    // arithmetic operators return a lazy expression-node handle (e.g. autodiff::var's
    // ExprPtr, itself a std::shared_ptr) instead of the value comparison. See BrentDekker.
    const T x_hi = x - T(1.0);
    const T x_lo = T(-1.0) - x;
    const T y_hi = y - T(1.0);
    const T y_lo = T(-1.0) - y;
    return std::max({x_hi, x_lo, y_hi, y_lo});
  }

  template <class T>
  T square_conversion(const T &a, const T &amin, const T &amax)
  {
    const T eps = T(1e-6);
    const T max_output = T(10.0);
    const T norm = T(2.0) * (a - amin) / std::max(T(amax - amin), eps) - T(1.0);
    return std::clamp(norm, T(-max_output), max_output);
  }

  template <class T>
  T signed_distance(const T &ax, const T &axmin, const T &axmax, const T &ay, const T &aymin, const T &aymax)
  {
    return piramid(square_conversion(ax, axmin, axmax), square_conversion(ay, aymin, aymax));
  }

class LinearInterpolator {
public:
  LinearInterpolator() = default;
  LinearInterpolator(const std::vector<real>& X, const std::vector<real>& Y);
  void setup( const std::vector<real>& X, const std::vector<real>& Y);

  [[nodiscard]] real eval(real xi) const ;

private:
  std::vector<real> m_x, m_y;
  integer m_nx{0};

};

class LinearInterpolatorSet {
public:
  LinearInterpolatorSet() = default;
  LinearInterpolatorSet(const std::vector<real>& X, const std::vector<std::vector<real>>& Y, const std::vector<std::string> &headers);
  void setup( const std::vector<real>& X, const std::vector<std::vector<real>>& Y, const std::vector<std::string> &headers);

  [[nodiscard]] real eval(const std::string & name, real xi) const ;

private:
  std::vector<real> m_x;
  std::vector<std::vector<real>> m_y;
  std::vector<std::string> m_headers;
  integer m_nx{0};
  integer m_ny{0};

};

size_type find_interval(const std::vector<real>& vec, real value) ;

size_type find_interval_with_guess(const std::vector<real>& vec, real value, size_type guess) ;

size_type find_interval_binary_search(const std::vector<real>& vec, real value) ;

size_type find_interval_by_equispaced(const std::vector<real>& vec, real value) ;

class BilinearInterpolator {
public:
  BilinearInterpolator() = default;
  BilinearInterpolator(const std::vector<real>& X,
                        const std::vector<real>& Y,
                        const std::vector<real>& Z);
  void setup( const std::vector<real>& X,
              const std::vector<real>& Y,
              const std::vector<real>& Z,
              bool transpose = false);

  [[nodiscard]] real eval(real xi, real yi) const ;

private:
  std::vector<real> m_x, m_y, m_z;
  integer m_nx{0}, m_ny{0};

};

void compute_finite_difference(const std::vector<double>& X, const std::vector<double>& Y, std::vector<real> & dY_dx);
std::vector<real> compute_finite_difference(const std::vector<double>& X, const std::vector<double>& Y);

void linspace(std::vector<real> & vec, real x1, real x2, integer N);

} // namespace fb::utils
