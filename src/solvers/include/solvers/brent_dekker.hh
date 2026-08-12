/*
(***********************************************************************************)
(*                                                                                 *)
(* The FBGA project                                                               *)
(*                                                                                 *)
(* Copyright (c) 2025, Mattia Piazza                                               *)
(*                                                                                 *)
(*    Mattia Piazza                                                                *)
(*    Department of Industrial Engineering                                         *)
(*    University of Trento                                                         *)
(*    e-mail: mattia.piazza@unitn.it                                               *)
(*                                                                                 *)
(***********************************************************************************)
*/

#pragma once

#include <utils/types.hh>
#include <vector>
#include <string>
#include <cmath>
#include <limits>
#define STD_TOL 1.0e-10
#define STD_MAX_ITER 200
#define STD_VERBOSE "zero"

namespace fb::solvers
{

  using fb::utils::real;
  using fb::utils::integer;
  using fb::utils::val;

  // BrentDekker<T> is templated on the scalar type T so it can return an AD scalar
  // type (e.g. autodiff::var) when FBGA_ENABLE_AUTODIFF is ON -- see fbga/fb2d.hh.
  //
  // The bisection/inverse-quadratic-interpolation iteration itself always runs in
  // plain `real` (via solve_real below), never in T: naively taping an AD scalar
  // through ~200 branchy iterations is wasteful, and with a reverse-mode expression-
  // graph type (autodiff::var) it's worse than wasteful -- each comparison eagerly
  // re-walks its whole (non-memoized) upstream expression graph, and since every
  // iteration's variables reference the previous iteration's, that cost compounds
  // across iterations and blows up in practice.
  //
  // Instead, for T != real, the converged root is differentiated implicitly: given
  // f(x*, p) = 0, dx*/dp = -(df/dp)/(df/dx). One extra evaluation of f at the frozen
  // root x* (with x* itself as a fresh independent T so df/dx can be read off, and
  // p left as whatever live T's `f` closes over) gives both pieces in a single small
  // reverse sweep -- correct to the solver's own convergence tolerance, and touching
  // T only once instead of ~200 times.
  template <class T>
  class BrentDekker
  {
  private:
    real tol = STD_TOL;
    integer max_iter = STD_MAX_ITER;
    std::string verbose = "iter";
    integer iter = 0;
    bool flag = false;
    T x_last{std::numeric_limits<real>::quiet_NaN()};

  public:
    BrentDekker() = default;
    explicit BrentDekker(const real tol_) : tol(tol_) {}
    BrentDekker(const real tol_, const integer max_iter_) : tol(tol_), max_iter(max_iter_) {}
    BrentDekker(const real tol_, const integer max_iter_, const std::string &verbose_)
    : tol(tol_), max_iter(max_iter_), verbose(verbose_) {}

    void set_tolerance(const real new_tol){ tol = new_tol; }
    void set_max_iter(const integer new_max_iter) { max_iter = new_max_iter; }
    void set_verbose(const std::string &new_verbose) { verbose = new_verbose; }
    void setup(const real tol_, const integer max_iter_, const std::string &verbose_)
    {
      this->tol = tol_;
      this->max_iter = max_iter_;
      this->verbose = verbose_;
    }

    // Templated on the callable so lambdas fully inline at the call site instead of paying
    // std::function's type-erasure overhead -- this is called per Brent-Dekker iteration on
    // every root-find in the FBGA/FBGA3D hot path. See FBGA3D_INTEGRATION_PLAN.md.
    template <class F>
    bool solve(F const &f, T a, T b, T &x0)
    {
      this->flag = false;
      real x0_val = std::numeric_limits<real>::quiet_NaN();
      const bool ok = this->solve_real(
        [&f](real x) -> real { return val(f(T(x))); }, val(a), val(b), x0_val
      );
      if (!ok)
      {
        x0 = T(std::numeric_limits<real>::quiet_NaN());
        this->x_last = x0;
        return false;
      }

      if constexpr (std::is_same_v<T, real>)
      {
        x0 = x0_val;
      }
      else
      {
        T x_indep = T(x0_val);
        T residual = f(x_indep);
        auto [f_x] = derivatives(residual, wrt(x_indep));
        x0 = T(x0_val) - residual / T(f_x);
      }
      this->flag = true;
      this->x_last = x0;
      return true;
    }

  private:
    // The actual Brent-Dekker algorithm, always run in plain `real` -- see the class
    // comment above for why.
    template <class FReal>
    bool solve_real(FReal const &f, real a, real b, real &x0)
    {
      real x1 = a;
      real f1 = f(x1);
      if (f1 == 0)
      {
        x0 = x1;
        return true;
      }
      real x2 = b;
      real f2 = f(x2);
      if (f2 == 0)
      {
        x0 = x2;
        return true;
      }
      if (f1 * f2 > 0.0)
      {
        x0 = std::numeric_limits<real>::quiet_NaN();
        return false;
      }
      real x3 = (x1 + x2) / static_cast<real>(2);
      bool converged = false;
      for (integer ith = 0; ith <= this->max_iter; ith++)
      {
        const real f3 = f(x3);
        if (std::abs(f3) < this->tol)
        {
          x0 = x3;
          converged = true;
          break;
        }
        if (f1 * f3 < 0.0)
        {
          b = x3;
        }
        else
        {
          a = x3;
        }
        if (b - a < this->tol * std::max(std::abs(b), 1.0))
        {
          x0 = (x1 + x2) / static_cast<real>(2);
          converged = true;
          break;
        }
        const real denom = (f2 - f1) * (f3 - f1) * (f2 - f3);
        const real numer = x3 * (f1 - f2) * (f2 - f3 + f1) + f2 * x1 * (f2 - f3) + f1 * x2 * (f3 - f1);
        real dx = denom != 0.0 ? f3 * numer / denom : b - a;
        real x = x3 + dx;
        if ((b - x) * (x - a) < 0.0)
        {
          dx = (b - a) / static_cast<real>(2);
          x = a + dx;
        }
        if (x1 < x3)
        {
          x2 = x3;
          f2 = f3;
        }
        else
        {
          x1 = x3;
          f1 = f3;
        }
        if (std::abs(x - x3) < this->tol)
        {
          x0 = x;
          converged = true;
          break;
        }
        x3 = x;
      }
      this->iter = this->max_iter;
      return converged;
    }
 };

}

