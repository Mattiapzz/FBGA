#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <cmath>

#include <autodiff/reverse/var.hpp>

#include <fbga/fb2d.hh>

using namespace fb::utils;
using namespace fb::fbga;
using Catch::Approx;
using autodiff::var;

namespace
{
  // Same friction-circle envelope as test_fb2d.cc, but templated on the scalar type
  // so it can run with both `real` (finite-difference reference) and `var` (AD).
  template <class T>
  T gg_upper(T ay, T /*v*/)
  {
    using std::sqrt;
    const T mu_x = T(1.0), mu_y = T(1.2), g = T(9.81);
    const T ay_norm = ay / g;
    return g * sqrt(mu_y * mu_y - ay_norm * ay_norm) * mu_x / mu_y;
  }

  template <class T>
  T gg_lower(T ay, T v)
  {
    return -gg_upper(ay, v);
  }

  template <class T>
  T gg_range_min(T /*v*/) { return T(-1.2 * 9.81); }

  template <class T>
  T gg_range_max(T /*v*/) { return T(1.2 * 9.81); }

  template <class T>
  Fb2d<T> make_solver()
  {
    std::function<T(T, T)> upper = [](T ay, T v) { return gg_upper<T>(ay, v); };
    std::function<T(T, T)> lower = [](T ay, T v) { return gg_lower<T>(ay, v); };
    std::function<T(T)> range_min = [](T v) { return gg_range_min<T>(v); };
    std::function<T(T)> range_max = [](T v) { return gg_range_max<T>(v); };
    return Fb2d<T>(upper, lower, GgRangeMaxMinT<T>{range_min, range_max});
  }

  // A short track with non-trivial curvature (exercises FW/BW root-finding, not just
  // the straight-line/constant-acceleration degenerate case).
  const std::vector<real> kSS = {0.0, 10.0, 20.0, 30.0, 40.0};
  const std::vector<real> kKK = {0.01, 0.02, -0.015, 0.005, 0.0};
  constexpr real kV0 = 15.0;

  real lap_time_real(std::vector<real> SS, std::vector<real> KK)
  {
    auto solver = make_solver<real>();
    return solver.compute(SS, KK, kV0);
  }
}

TEST_CASE("Fb2d<var> reverse-mode gradients match central finite differences", "[fbga][Fb2d][autodiff]")
{
  auto solver = make_solver<var>();

  std::vector<var> SS(kSS.begin(), kSS.end());
  std::vector<var> KK(kKK.begin(), kKK.end());
  var v0 = kV0;

  var total_time = solver.compute(SS, KK, v0);

  constexpr real eps = 1e-5;
  constexpr real margin = 1e-4;

  for (size_t i = 0; i < SS.size(); ++i)
  {
    auto [dT_dSi] = autodiff::derivatives(total_time, autodiff::wrt(SS[i]));

    std::vector<real> SS_plus = kSS, SS_minus = kSS;
    SS_plus[i] += eps;
    SS_minus[i] -= eps;
    const real fd = (lap_time_real(SS_plus, kKK) - lap_time_real(SS_minus, kKK)) / (2.0 * eps);

    CHECK(dT_dSi == Approx(fd).margin(margin));
  }

  for (size_t i = 0; i < KK.size(); ++i)
  {
    auto [dT_dKi] = autodiff::derivatives(total_time, autodiff::wrt(KK[i]));

    std::vector<real> KK_plus = kKK, KK_minus = kKK;
    KK_plus[i] += eps;
    KK_minus[i] -= eps;
    const real fd = (lap_time_real(kSS, KK_plus) - lap_time_real(kSS, KK_minus)) / (2.0 * eps);

    CHECK(dT_dKi == Approx(fd).margin(margin));
  }
}
