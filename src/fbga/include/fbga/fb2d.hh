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
#include <utils/segment.hh>
#include <utils/gg_utils.hh>
#include <solvers/brent_dekker.hh>
#include <functional>
#include <algorithm>
#include <chrono>
#include <iostream>

namespace fb::fbga
{

using fb::utils::real;
using fb::utils::integer;
using fb::utils::Segment;
using fb::utils::SegmentType;
using fb::utils::QUIET_NAN;
using fb::solvers::BrentDekker;

template <class T>
struct GgRangeMaxMinT
{
  std::function<T(T)> min = nullptr;
  std::function<T(T)> max = nullptr;
};

using GgRangeMaxMin = GgRangeMaxMinT<real>;

using SolverParams = struct SolverParams
{
  real tolerance        = STD_TOL;
  int max_iter          = STD_MAX_ITER;
  std::string verbosity = STD_VERBOSE;
};

#define VMAX_SPEED 130.0

// Fb2d<T> is templated on the scalar type T so the whole Forward-Backward solve --
// and therefore its derivative -- can be traced by an AD scalar type (e.g.
// autodiff::var) when FBGA_ENABLE_AUTODIFF is ON: instantiate with T = autodiff::var,
// feed S/K as `var`s that participate in the reverse-mode tape, and pull dT/dS_i,
// dT/dK_i out of the whole track in one adjoint sweep instead of one finite-difference
// rerun per segment. Method bodies live here (not in a .cc) so they fully inline, same
// convention as Fbga3dSolver<GggvModel> -- see FBGA3D_INTEGRATION_PLAN.md.
template <class T>
class Fb2d
{
private:
  /* data */
  std::function<T(T, T)> gg_Upper = nullptr; // Upper bound function
  std::function<T(T, T)> gg_Lower = nullptr; // Lower bound function
  GgRangeMaxMinT<T> gg_range;    // Range of the curvature (struct with min and max functions)
  BrentDekker<T> BD;              // Solver
  SolverParams solver_p;          // Solver parameters
  std::vector<Segment<T>> Segments; // Vector of segments
  std::vector<T> Vmax_vec;       // Vector of maximum reachable velocities
  std::vector<T> S_vec;          // Vector of abscissas
  std::vector<T> K_vec;          // Vector of curvatures
  T v_I{0.0};                    // Initial velocity
  T v_F{0.0};                    // Final velocity
  std::vector<int> dump_seg_id;  // Vector of segments with problems for debug
  real max_velocity{VMAX_SPEED}; // maximum velocity allowed
protected:
  Fb2d() : gg_Upper(nullptr), gg_Lower(nullptr), gg_range({nullptr, nullptr})
  {
    this->Segments.reserve(100);
    this->Vmax_vec.reserve(100);
    this->dump_seg_id.reserve(100);
  }
  void set_max_velocity(real velocity) {
    max_velocity = velocity;
  }
public:
  // constructors
  Fb2d(
    const std::function<T(T, T)> &gg_Upper_,
    const std::function<T(T, T)> &gg_Lower_,
    const GgRangeMaxMinT<T> &gg_range_
  )
      : gg_Upper(gg_Upper_), gg_Lower(gg_Lower_), gg_range(gg_range_)
  {
    this->Segments.reserve(100);
    this->Vmax_vec.reserve(100);
    this->dump_seg_id.reserve(100);
  }

  void setup_functions(
    const std::function<T(T, T)> &gg_Upper_,
    const std::function<T(T, T)> &gg_Lower_,
    const GgRangeMaxMinT<T> &gg_range_
  )
  {
    this->gg_Upper = gg_Upper_;
    this->gg_Lower = gg_Lower_;
    this->gg_range = gg_range_;
  }

  // main methods
  // core Forward-Backward method
  T compute(std::vector<T> const &SS, std::vector<T> const &KK, T v0, T vfmax = T(VMAX_SPEED))
  {
    this->S_vec = SS;
    this->K_vec = KK;
    this->v_I   = v0;
    this->v_F   = vfmax;
    this->dump_seg_id.clear();
    this->compute_Vmax();
    this->FW();
    this->BW();
    return this->compute_time();
  }

  T compute_cyclic(std::vector<T> const &SS, std::vector<T> const &KK)
  {
    this->S_vec = SS;
    this->K_vec = KK;
    this->v_I   = T(this->max_velocity);
    this->v_F   = T(this->max_velocity);
    this->dump_seg_id.clear();
    this->compute_Vmax();
    this->FW();
    this->BW();
    // extract the final and initial velocities
    T v_start = this->Segments.front().v0();
    T v_end   = this->Segments.back().VF();
    // adjust the initial and final velocities to be the minimum between the two
    T v_cyclic = std::min(v_start, v_end);
    this->v_I = v_cyclic;
    this->v_F = v_cyclic;
    this->Vmax_vec.back() = std::min(this->v_F, this->Vmax_vec.back());
    // rerun FW and BW
    this->FW();
    this->BW();

    return this->compute_time();
  }

  T compute_timing(std::vector<T> const &SS, std::vector<T> const &KK, T v0, T vfmax = T(VMAX_SPEED))
  {
    using clock = std::chrono::high_resolution_clock;

    auto t_start = clock::now();

    this->S_vec = SS;
    this->K_vec = KK;
    this->v_I   = v0;
    this->v_F   = vfmax;
    this->dump_seg_id.clear();

    auto t_vmax_start = clock::now();
    this->compute_Vmax();
    auto t_vmax_end = clock::now();

    auto t_fw_start = clock::now();
    this->FW();
    auto t_fw_end = clock::now();

    auto t_bw_start = clock::now();
    this->BW();
    auto t_bw_end = clock::now();

    auto t_end = clock::now();

    auto us_total = std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count();
    auto us_vmax  = std::chrono::duration_cast<std::chrono::microseconds>(t_vmax_end - t_vmax_start).count();
    auto us_fw    = std::chrono::duration_cast<std::chrono::microseconds>(t_fw_end - t_fw_start).count();
    auto us_bw    = std::chrono::duration_cast<std::chrono::microseconds>(t_bw_end - t_bw_start).count();

    auto pct = [](auto part, auto total) {
      return total > 0 ? 100.0 * double(part) / double(total) : 0.0;
    };

    std::cout << "Timing statistics (microseconds):\n";
    std::cout << "  compute_Vmax: " << us_vmax << " (" << pct(us_vmax, us_total) << "%)\n";
    std::cout << "  FW:           " << us_fw   << " (" << pct(us_fw, us_total)   << "%)\n";
    std::cout << "  BW:           " << us_bw   << " (" << pct(us_bw, us_total)   << "%)\n";
    std::cout << "  TOTAL:        " << us_total << " (100%)\n";

    return this->compute_time();
  }

private:
  // compute Vmax vector
  void compute_Vmax()
  {
    using std::abs;
    // extimate a small value of curvature.
    const T k_small = T(1e-4);
    const T v_top_speed = std::min(T(VMAX_SPEED), T(this->max_velocity));
    T vmax = T(QUIET_NAN);
    // chose bracketing interval
    const T v_b = v_top_speed;
    // instantiate vector same size of SS
    this->Vmax_vec.clear();
    this->Vmax_vec.resize(this->S_vec.size());
    // fill the vector
    for (int i = 0; i < (integer) this->S_vec.size(); i++)
    {
      const T v_a = T(0.0);
      T k = this->K_vec[i];
      if (abs(k) < k_small)
      {
        vmax = v_top_speed;
      }
      else if (k >= k_small)
      {
        auto F2solve = [this, k](const T v) -> T { return k * v * v - this->gg_range.max(v) + T(this->solver_p.tolerance); };
        this->BD.solve(F2solve, v_a, v_b, vmax);
      }
      else
      {
        auto F2solve = [this, k](const T v) -> T { return k * v * v - this->gg_range.min(v) - T(this->solver_p.tolerance); };
        this->BD.solve(F2solve, v_a, v_b, vmax);
      }
      vmax              = (vmax != vmax) ? v_top_speed : vmax; // NaN check (generic across T)
      this->Vmax_vec[i] = std::min(vmax, v_top_speed);
    }
    // set the last element
    this->Vmax_vec.back() = std::min(this->v_F, this->Vmax_vec.back());
  }

  // Forward step
  void FW()
  {
    T v0 = std::min(this->v_I, this->Vmax_vec[0]);
    this->Vmax_vec[0] = v0;
    this->Segments.clear();
    this->Segments.resize(this->S_vec.size() - 1);
    for (int i = 0; i < (integer) this->S_vec.size() - 1; i++)
    {
      // extract data for convenience of notation
      const T k0 = this->K_vec[i];
      const T k1 = this->K_vec[i + 1];
      const T S0 = this->S_vec[i];
      const T S1 = this->S_vec[i + 1];
      const T L0 = S1 - S0;
      this->Segments[i] = Segment<T>(S0, L0, v0, k0, k1);
      const T ay0     = this->Segments[i].AY0();
      const T v1tmp = this->Vmax_vec[i + 1];
      const T ay0clip = fb::utils::clip(ay0, this->gg_range.min(v0), this->gg_range.max(v0));
      T axmax0  = this->gg_Upper(ay0clip, v0);
      const T axmin0  = this->gg_Lower(ay0clip, v0);

      // compute acceleration to reach nex v_max
      T ax_reach_vmax = (v1tmp * v1tmp - v0 * v0) / (T(2) * this->Segments[i].L());

      if (ax_reach_vmax >= axmin0 && ax_reach_vmax <= axmax0)
      {
        axmax0 = ax_reach_vmax;
      }

      const T distance_amax  = this->signed_distance(axmax0, this->Segments[i].AYA(axmax0), this->Segments[i].VA(axmax0));
      bool ok = false;
      T ax0 = T(0.0);
      if (distance_amax <= this->solver_p.tolerance)
      {
        ax0 = axmax0;
        ok  = true;
      }
      else
      {
        T a_solver = T(0.0);
        if (k0 >= 0)
        {
          a_solver = (this->gg_Lower(this->gg_range.max(v0), v0) + this->gg_Upper(this->gg_range.max(v0), v0)) / T(2.0);
        }
        else if (k0 < 0)
        {
          a_solver = (this->gg_Lower(this->gg_range.min(v0), v0) + this->gg_Upper(this->gg_range.min(v0), v0)) / T(2.0);
        }

        ok = this->BD.solve(
          [this, &i](const T ax) -> T
          { return this->signed_distance(ax, this->Segments[i].AYA(ax), this->Segments[i].VA(ax)) + T(this->solver_p.tolerance); },
          a_solver,
          axmax0,
          ax0
        );
      }

      ok = ok && ((this->Segments[i].VA(ax0)) <= this->Vmax_vec[i + 1]);

      if (ok)
      {
        this->Segments[i].set_a(ax0);
        this->Segments[i].set_type(SegmentType::FORWARD);
        v0 = std::max(T(0.0), std::min(this->Vmax_vec[i + 1], this->Segments[i].VF()));
        this->Vmax_vec[i + 1] = v0;
      }
      else
      {
        this->Segments[i].set_a(T(QUIET_NAN));
        this->Segments[i].set_type(SegmentType::FORWARD_NAN);
        v0 = std::max(T(0.0), std::min(this->Vmax_vec[i + 1], v0));
        this->Vmax_vec[i + 1] = v0;
      }
    }
  }

  // Backward step
  void BW()
  {
    using std::abs;
    T v1 = this->Vmax_vec.back();
    if (this->Segments.back().type() == SegmentType::FORWARD)
    {
      v1 = this->Segments.back().VF();
    }
    // explore in reverse order
    for (auto i = static_cast<integer>(this->Segments.size() - 1); i >= 0; i--)
    {
      const T v0  = this->Segments[i].v0();
      const T k1  = this->Segments[i].k1();
      const T ayf = k1 * v1 * v1;
      const T ayfclip = fb::utils::clip(ayf, this->gg_range.min(v1), this->gg_range.max(v1));
      const T axmaxf  = this->gg_Upper(ayfclip, v1);
      const T axminf  = this->gg_Lower(ayfclip, v1);
      const T amean = (v1 * v1 - v0 * v0) / (T(2) * this->Segments[i].L());
      const T v0_reach_max = std::min(this->Vmax_vec[i], this->Segments[i].VB(axminf, v1));
      const T v0_reach_min = std::max(T(0.0), this->Segments[i].VB(axmaxf, v1));
      const bool is_v0_reachable = (v0 >= v0_reach_min && v0 <= v0_reach_max);
      const bool is_amean_candidate = (amean >= axminf && amean <= axmaxf);
      const bool is_amean_valid = (this->signed_distance(amean, this->Segments[i].AYB(amean, v1), this->Segments[i].VB(amean, v1)) <= this->solver_p.tolerance);
      const bool is_valid_forward = ((this->Segments[i].type() == SegmentType::FORWARD) && (abs(this->Segments[i].VF() - v1) <= this->solver_p.tolerance));
      if (is_valid_forward)
      {
        v1 = v0;
        continue;
      }
      if (is_amean_candidate && is_v0_reachable && is_amean_valid)
      {
        this->Segments[i].set_a(amean);
        this->Segments[i].set_type(SegmentType::TRANSITION);
        v1 = this->Segments[i].VB(amean, v1);
      }
      else
      {
        T distance_amin = this->signed_distance(axminf, this->Segments[i].AYB(axminf, v1), this->Segments[i].VB(axminf, v1));

        T ax0 = T(0.0);
        bool ok = false;
        if (distance_amin <= this->solver_p.tolerance)
        {
          ax0 = axminf;
          ok = true;
        }
        else
        {
          T a_solver = T(0.0);
          if (k1 >= 0)
          {
            a_solver = (this->gg_Lower(this->gg_range.max(v1), v1) + this->gg_Upper(this->gg_range.max(v1), v1)) / T(2.0);
          }
          else if (k1 < 0)
          {
            a_solver = (this->gg_Lower(this->gg_range.min(v1), v1) + this->gg_Upper(this->gg_range.min(v1), v1)) / T(2.0);
          }
          auto fun2solve = [this, &i, &v1](const T ax) -> T {
            return this->signed_distance(ax, this->Segments[i].AYB(ax, v1), this->Segments[i].VB(ax, v1)) + T(this->solver_p.tolerance);
          };

          if (fun2solve(a_solver) > 0)
          {
            T deltaA = axmaxf - axminf;
            integer numpts = 100;
            for (integer ith = 0; ith < numpts; ith++)
            {
              T ax_tmp = axminf + T(static_cast<real>(ith) / static_cast<real>(numpts)) * deltaA;
              T dist_tmp = fun2solve(ax_tmp);
              if (dist_tmp < 0.0)
              {
                a_solver = ax_tmp;
                break;
              }
            }
          }

          ok = this->BD.solve(
            fun2solve,
            axminf,
            a_solver,
            ax0
          );
        }
        if (ok)
        {
          this->Segments[i].set_a(ax0);
          this->Segments[i].set_v0(this->Segments[i].VB(ax0, v1));
          this->Segments[i].set_type(SegmentType::BACKWARD);
          v1 = this->Segments[i].VB(ax0, v1);
        }
        else
        {
          std::cout << "Fb2d::BW() >> No solution found for segment " << i << "\n";
          this->dump_seg_id.push_back(i);
          T v_tmp = std::max(T(0.0), std::min({this->Vmax_vec[i], this->Vmax_vec[i + 1], v1, v0}));
          this->Segments[i].set_a((v1 * v1 - v_tmp * v_tmp) / (T(2) * this->Segments[i].L()));
          this->Segments[i].set_v0(v_tmp);
          v1 = v_tmp;
        }
      }
    }
  }

  // compute time
  [[nodiscard]] T compute_time()
  {
    T total = T(0.0);
    for (auto &seg : this->Segments)
    {
      seg.set_times(total);
      total += seg.getT();
    }
    return total;
  }

public:
  // compute the distance with sign.
  [[nodiscard]] T signed_distance(const T ax, const T ay, const T v) const
  {
    T ayclip = fb::utils::clip(ay, this->gg_range.min(v), this->gg_range.max(v));
    return fb::utils::signed_distance(
      ax,
      this->gg_Lower(ayclip, v),
      this->gg_Upper(ayclip, v),
      ay,
      this->gg_range.min(v),
      this->gg_range.max(v)
    );
  }

  // check if a point is in the range
  [[nodiscard]] bool is_in_range(const T ax, const T ay, const T v) const
  {
    return ax <= this->gg_Upper(ay, v) && ax >= this->gg_Lower(ay, v) && ay >= this->gg_range.min(v)
           && ay <= this->gg_range.max(v);
  }

  // evaluation
  void evaluate(
    std::vector<T> const &SS, std::vector<T> &AX, std::vector<T> &AY, std::vector<T> &V
  )
  {
    for (integer i = 0; i < (integer) SS.size(); i++)
    {
      T s = SS[i];
      // Find the segment that contains s
      auto segment_it = std::find_if(
        this->Segments.begin(),
        this->Segments.end(),
        [s](const Segment<T> &seg) { return s >= seg.s0() && s <= seg.s1(); }
      );
      if (segment_it != this->Segments.end())
      {
        // Populate AX, AY, and V using the found segment (s relative to segment start)
        const T s_rel = s - segment_it->s0();
        AX[i] = segment_it->AX(s_rel);
        AY[i] = segment_it->AY(s_rel);
        V[i]  = segment_it->V(s_rel);
      }
      else
      {
        // Handle the case where no segment is found
        std::cerr << "Error: No segment found for s = " << s << "\n";
        AX[i] = AY[i] = V[i] = T(0.0);
      }
    }
  }

  [[nodiscard]] integer get_seg_idx(const T s) const
  {
    integer seg_idx = -1;
    for (integer i = 0; i < (integer) this->Segments.size(); i++)
    {
      if (s >= this->Segments[i].s0() && s <= this->Segments[i].s1())
      {
        seg_idx = i;
        break;
      }
    }
    if (seg_idx == -1)
    {
      std::cerr << "Error: No segment found for s = " << s << "\n";
      return -1;
    }
    return seg_idx;
  }

  [[nodiscard]] integer get_seg_idx_t(const T t) const
  {
    integer seg_idx = -1;
    // if t is less that the start time of the first segment
    for (integer i = 0; i < (integer) this->Segments.size(); i++)
    {
      if (t >= this->Segments[i].getT0() && t <= this->Segments[i].getT1())
      {
        seg_idx = i;
        break;
      }
    }
    if (seg_idx == -1)
    {
      std::cerr << "Error: No segment found for t = " << t << "\n";
      if (t < this->Segments[0].getT0())
      {
        return 0;
      }
      // if t is greater than the end time of the last segment
      if (t > this->Segments.back().getT1())
      {
        return this->Segments.size() - 1;
      }
    }
    return seg_idx;
  }

  [[nodiscard]] T evalS(const T t) const
  {
    const integer seg_idx = this->get_seg_idx_t(t);
    return this->Segments[seg_idx].S(t);
  }

  [[nodiscard]] T evalV(const T s) const
  {
    const integer seg_idx = this->get_seg_idx(s);
    return this->Segments[seg_idx].V(s - this->Segments[seg_idx].s0());
  }

  [[nodiscard]] T evalT(const T s) const
  {
    const integer seg_idx = this->get_seg_idx(s);
    const T T0 = this->Segments[seg_idx].getT0();
    return T0 + this->Segments[seg_idx].t(s - this->Segments[seg_idx].s0());
  }

  [[nodiscard]] T evalV_t(const T t) const
  {
    const integer seg_idx = this->get_seg_idx_t(t);
    auto const s = this->Segments[seg_idx].S(t);
    return this->Segments[seg_idx].V(s - this->Segments[seg_idx].s0());
  }

  [[nodiscard]] T evalAx(const T s) const
  {
    const integer seg_idx = this->get_seg_idx(s);
    return this->Segments[seg_idx].AX(s - this->Segments[seg_idx].s0());
  }

  [[nodiscard]] T evalAx_t(const T t) const
  {
    const integer seg_idx = this->get_seg_idx_t(t);
    auto const s = this->Segments[seg_idx].S(t);
    return this->Segments[seg_idx].AX(s - this->Segments[seg_idx].s0());
  }

  [[nodiscard]] T evalAy(const T s) const
  {
    const integer seg_idx = this->get_seg_idx(s);
    return this->Segments[seg_idx].AY(s - this->Segments[seg_idx].s0());
  }

  [[nodiscard]] T evalAy_t(const T t) const
  {
    const integer seg_idx = this->get_seg_idx_t(t);
    auto const s = this->Segments[seg_idx].S(t);
    return this->Segments[seg_idx].AY(s - this->Segments[seg_idx].s0());
  }

  [[nodiscard]] T evalVmax(const T s) const
  {
    const integer seg_idx = this->get_seg_idx(s);
    const T s_norm = (s - this->Segments[seg_idx].s0()) / this->Segments[seg_idx].L();
    return this->Vmax_vec[seg_idx] * (T(1) - s_norm) + this->Vmax_vec[seg_idx + 1] * s_norm;
  }

  [[nodiscard]] T evalSegmentType(const T t) const
  {
    const integer seg_idx = this->get_seg_idx_t(t);
    return static_cast<T>(static_cast<real>(this->Segments[seg_idx].type()));
  }

  // get dump
  [[nodiscard]] std::vector<int> get_dump() const { return this->dump_seg_id; }
};

} // namespace fb::fbga
